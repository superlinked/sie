from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from sie_server.config.equivalence import remote_profile_contract_digest
from sie_server.config.model import ModelConfig, RoutingPolicy, is_remote_adapter_path
from sie_server.config.upstreams import installed_upstreams
from sie_server.core.model_suggestions import model_not_found_message
from sie_server.core.profile_identity import local_profile_identity, runtime_instance_id, serving_code_digest
from sie_server.types.responses import ErrorCode

if TYPE_CHECKING:
    from sie_server.core.registry import ModelRegistry

router = APIRouter(prefix="/v1", tags=["models"])

# Wire-level state strings exposed in ``ModelInfo.state``. Mirrors the
# server-side ``ModelRegistry`` state machine plus the terminal ``failed``
# branch added for non-retryable load failures.
ModelStateStr = Literal["available", "loading", "loaded", "unloading", "failed"]


class ProfileInfo(BaseModel):
    """Information about a profile."""

    is_default: bool = False
    identity: str | None = None
    """Versioned immutable local-profile digest, or None when it cannot be identified."""
    remote_contract_sha256: str | None = None
    """Digest binding the model/profile to this server's operator-defined upstream."""
    remote_execution_sha256: str | None = None
    """Digest of the serving code that runs this remote profile in this process."""
    runtime_instance_id: str | None = None
    """Opaque identity of the serving process, for probe provenance."""


class ModelLoadError(BaseModel):
    """Diagnostic detail for a recorded load failure.

    Surfaced in :class:`ModelInfo` when the registry has a sticky
    failure for the model. Attributes mirror the server-side
    :class:`sie_server.core.load_errors.LoadFailure`.
    """

    code: str
    """Stable enum value (``GATED``, ``OOM``, ...) for client routing."""

    message: str
    """Human-readable error summary, including the underlying exception."""

    attempts: int
    """How many load attempts have failed so far."""

    permanent: bool
    """True when the failure will not auto-retry; operator must intervene."""


class ModelReasoning(BaseModel):
    """How a model's reasoning can be steered with the chat ``reasoning_effort`` field."""

    effort: list[str] = []
    """Accepted ``reasoning_effort`` values in OpenAI's order. Empty means the field is refused."""

    default_effort: str | None = None
    """The value the model runs at when a request names none, ``None`` when it is not a declared value."""

    grammar_effort: str | None = None
    """The value a grammar-constrained request runs at when it names none. ``None`` when it follows ``default_effort``.

    A request is grammar-constrained when its ``response_format`` is not ``text``, or when it carries a ``grammar``.
    """

    budget_tokens: dict[str, int] = {}
    """The hard reasoning-token ceiling of each value that has one. Other values only instruct the model."""


class ModelCapabilities(BaseModel):
    """Advertised generation capabilities for a model.

    Mirrors the gateway ``capabilities`` wire shape
    (``ModelCapabilitiesWire``) for the keys derivable from the loaded
    model config's :class:`~sie_server.config.model.GenerateCapabilities`.
    ``code``/``sql``/``guard`` are informational flags advertising
    validated generation jobs that back the ``model="code"`` /
    ``model="sql"`` / ``model="guard"`` aliases. Populated only for
    models that declare ``tasks.generate``; ``None`` otherwise.

    These flags mean the model *supports* a task — they are NOT a
    precision-independent quality SLA. A flag is true at the model level even
    when quality is profile/precision-dependent (e.g. ``sql`` quality regresses
    under FP8; route SQL-critical traffic to a BF16 bundle via the ``sql``
    alias).
    """

    streaming: bool = True
    chat: bool = True
    grammar: list[str] = []
    tools: bool = False
    code: bool = False
    sql: bool = False
    guard: bool = False
    reasoning: ModelReasoning | None = None
    """``None`` when nothing in the model's config lets it reason."""


class ModelRouting(BaseModel):
    """How the bare model name is served."""

    policy: Literal["remote_only", "fallback", "threshold"] | None = None
    """``None`` means local capacity only."""

    upstream_kind: Literal["sie", "openai"] | None = None
    """Kind of the upstream a remote profile calls, ``None`` without one."""


class ModelInfo(BaseModel):
    """Information about a model."""

    name: str
    inputs: list[str]
    outputs: list[str]
    dims: dict[str, int]
    loaded: bool = Field(
        description=(
            "Whether the model is currently loaded on this worker. Backwards-compatible boolean; "
            "``state`` carries the full lifecycle. On the gateway, ``loaded`` means resident on "
            "at least one healthy worker."
        )
    )

    state: ModelStateStr = Field(
        default="available",
        description=(
            "Lifecycle state on this server: ``available`` (catalogued but not loaded — a first "
            "request served locally can start the load and answer 503 ``MODEL_LOADING`` with "
            "``Retry-After``, or serve once the load completes (502 if it fails); with fallback "
            "routing and remote serving enabled, ``model_loading`` among its triggers, no "
            "``X-SIE-Remote: forbid`` header and no explicit profile selection, the load still "
            "starts but the request may be served through the remote profile instead (a failed "
            "remote attempt before stream output re-surfaces this 503; a failure after the first "
            "stream event returns HTTP 200 with an in-band error instead); a remote model may "
            "wait for the load), "
            "``loading`` / ``unloading`` (transition "
            "in progress), ``loaded`` (resident), or ``failed`` (the last load failed; "
            "see ``last_error``). The gateway collapses these to ``loaded`` / ``available``."
        ),
    )

    last_error: ModelLoadError | None = None
    """Recorded load failure (when ``state == 'failed'``), else ``None``."""

    max_sequence_length: int | None = None
    context_length: int | None = None
    """Prompt plus completion tokens the route admits, ``None`` for a model without a generate task."""

    max_output_tokens: int | None = None
    """The largest output-token request the route admits, ``None`` for a model without a generate task."""

    profiles: dict[str, ProfileInfo] = {}
    lora_adapters: list[str] = Field(default_factory=list)
    """LoRA served names currently ready on this worker, excluding loading/evicting adapters."""

    revision: str | None = None
    """Pinned HF commit SHA for the model's weights (design §6.6).

    Additive field so customers can pin/verify the exact weights behind an id:
    a served ``sie_id`` maps to identical weights forever, and a weights change
    is published as a NEW versioned id. ``None`` for ``weights_path`` /
    ``package_backed`` models (no Hub revision) or an unpinned dev config.
    """

    description: str = ""
    """One line about the model (System One model-list compatibility); ``""`` when unset."""

    release_date: str = ""
    """Release date of the served weights, ``YYYY-MM-DD`` (System One model-list compatibility); ``""`` when unset."""

    capabilities: ModelCapabilities | None = None
    """Advertised generation capabilities, ``None`` for non-generate models."""

    routing: ModelRouting = Field(default_factory=ModelRouting)
    """Routing policy and upstream kind. Always present."""


def _config_text(config: Any, field: str) -> str:
    """A string field of a model config, or ``""`` when it is unset."""
    value = getattr(config, field, None)
    return value if isinstance(value, str) else ""


def _generate_limit(config: ModelConfig, field: str) -> int | None:
    """A generation limit of the route ``config`` describes, as admission reads it."""
    generate = config.tasks.generate
    return getattr(generate, field) if generate is not None else None


def _resolve_routing(config: ModelConfig) -> ModelRouting:
    default = config.resolve_profile("default")
    policy: RoutingPolicy
    if is_remote_adapter_path(default.adapter_path):
        policy, remote = "remote_only", default
    elif config.routing is not None and config.routing.fallback_profile is not None:
        policy, remote = config.routing.policy, config.resolve_profile(config.routing.fallback_profile)
    else:
        return ModelRouting()
    upstream = installed_upstreams().get(remote.loadtime.get("upstream", ""))
    return ModelRouting(policy=policy, upstream_kind=upstream.kind.value if upstream is not None else None)


def _resolve_state_and_error(
    registry: "ModelRegistry | Any",
    name: str,
) -> tuple[ModelStateStr, ModelLoadError | None]:
    """Compute ``(state, last_error)`` for a model from the registry.

    Mirrors the ws.py state precedence (loading > unloading > loaded >
    failed > available) and produces the diagnostic payload for
    ``last_error`` when a sticky failure exists. The ``Any`` union in
    the signature accommodates the ``MagicMock(spec=ModelRegistry)``
    fixtures used in API tests.
    """
    is_loading = registry.is_loading(name)
    is_unloading = registry.is_unloading(name)
    is_loaded = registry.is_loaded(name)
    is_failed = registry.is_failed(name)
    failure = registry.get_failure(name)

    state: ModelStateStr
    if is_loading:
        state = "loading"
    elif is_unloading:
        state = "unloading"
    elif is_loaded:
        state = "loaded"
    elif is_failed:
        state = "failed"
    else:
        state = "available"

    last_error: ModelLoadError | None = None
    if failure is not None:
        last_error = ModelLoadError(
            code=failure.error_class.value,
            message=failure.message,
            attempts=failure.attempts,
            permanent=failure.is_permanent,
        )
    return state, last_error


def _resolve_capabilities(config: Any) -> ModelCapabilities | None:
    """Build :class:`ModelCapabilities` from a loaded model config.

    Reads ``config.tasks.generate.capabilities`` (a
    :class:`~sie_server.config.model.GenerateCapabilities`) when the
    model declares a generate task; returns ``None`` for
    embedding/score/extract-only models that have no generate
    capabilities to advertise.
    """
    generate = config.tasks.generate
    if generate is None:
        return None
    caps = generate.capabilities
    return ModelCapabilities(
        streaming=caps.streaming,
        chat=caps.chat,
        grammar=list(caps.grammar),
        tools=caps.tools,
        code=caps.code,
        sql=caps.sql,
        guard=caps.guard,
        reasoning=_resolve_reasoning(config),
    )


def _resolve_reasoning(config: ModelConfig) -> ModelReasoning | None:
    if config.declares_no_reasoning:
        return None
    declaration = config.reasoning_effort_for("default")
    if declaration is None:
        return ModelReasoning()
    return ModelReasoning(
        effort=list(declaration.accepted), default_effort=declaration.default, grammar_effort=declaration.grammar
    )


def _profile_info(registry: "ModelRegistry | Any", name: str, config: ModelConfig, profile: str) -> ProfileInfo:
    remote = is_remote_adapter_path(config.resolve_profile(profile).adapter_path)
    return ProfileInfo(
        is_default=(profile == "default"),
        identity=local_profile_identity(
            config,
            profile,
            device=registry.profile_execution_device(name if profile == "default" else f"{name}:{profile}") or "",
            engine_config=registry.engine_config,
        ),
        remote_contract_sha256=remote_profile_contract_digest(config, profile, installed_upstreams()),
        remote_execution_sha256=serving_code_digest() if remote else None,
        runtime_instance_id=None if remote else runtime_instance_id(),
    )


class ModelsListResponse(BaseModel):
    """Response for listing models."""

    models: list[ModelInfo]


@router.get("/models")
async def list_models(http_request: Request) -> ModelsListResponse:
    """List all available models.

    Args:
        http_request: FastAPI request object (for accessing app state).

    Returns:
        List of all models with their info.
    """
    registry = http_request.app.state.registry

    models = []
    for name in registry.model_names:
        config = registry.get_config(name)
        profiles = {pname: _profile_info(registry, name, config, pname) for pname in config.profiles}
        state, last_error = _resolve_state_and_error(registry, name)
        models.append(
            ModelInfo(
                name=config.sie_id,
                inputs=config.inputs.to_list(),
                outputs=config.outputs,
                dims=config.dims,
                loaded=registry.is_loaded(name),
                lora_adapters=registry.loaded_lora_names(name),
                state=state,
                last_error=last_error,
                max_sequence_length=config.max_sequence_length,
                context_length=_generate_limit(config, "context_length"),
                max_output_tokens=_generate_limit(config, "max_output_tokens"),
                profiles=profiles,
                revision=getattr(config, "hf_revision", None),
                description=_config_text(config, "description"),
                release_date=_config_text(config, "release_date"),
                capabilities=_resolve_capabilities(config),
                routing=_resolve_routing(config),
            )
        )

    return ModelsListResponse(models=models)


@router.get(
    "/models/{model:path}",
    responses={404: {"description": "Model not found"}},
)
async def get_model(model: str, http_request: Request) -> ModelInfo:
    """Get details for a specific model.

    Args:
        model: Model name.
        http_request: FastAPI request object (for accessing app state).

    Returns:
        Model info.

    Raises:
        HTTPException: 404 if model not found.
    """
    registry = http_request.app.state.registry

    if not registry.has_model(model):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": ErrorCode.MODEL_NOT_FOUND.value,
                "message": model_not_found_message(model, registry.model_names),
            },
        )

    config = registry.get_config(model)
    profiles = {pname: _profile_info(registry, model, config, pname) for pname in config.profiles}
    state, last_error = _resolve_state_and_error(registry, model)
    return ModelInfo(
        name=config.sie_id,
        inputs=config.inputs.to_list(),
        outputs=config.outputs,
        dims=config.dims,
        loaded=registry.is_loaded(model),
        lora_adapters=registry.loaded_lora_names(model),
        state=state,
        last_error=last_error,
        max_sequence_length=config.max_sequence_length,
        context_length=_generate_limit(config, "context_length"),
        max_output_tokens=_generate_limit(config, "max_output_tokens"),
        profiles=profiles,
        revision=getattr(config, "hf_revision", None),
        description=_config_text(config, "description"),
        release_date=_config_text(config, "release_date"),
        capabilities=_resolve_capabilities(config),
        routing=_resolve_routing(config),
    )
