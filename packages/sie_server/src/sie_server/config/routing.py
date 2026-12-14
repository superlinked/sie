"""Configuration-load gates for a model's routing block.

``ModelConfig`` checks the shape of the block. These gates refuse a valid
block that this server does not serve, at the same points that load a model
config: the models directory, a config added at runtime, and a config snapshot.
"""

from __future__ import annotations

import os
from pathlib import Path

from sie_server.adapters._generation_base import GenerationAdapter
from sie_server.config.engine import EngineConfig
from sie_server.config.hybrid_admission import openai_equivalence_refusal
from sie_server.config.model import ModelConfig
from sie_server.config.sie_identity import sie_identity_refusal
from sie_server.config.upstreams import UpstreamKind, installed_upstreams
from sie_server.core.loader import expand_profile_variants, resolve_adapter_class

_HYBRID_POLICIES = frozenset({"fallback", "threshold"})
_EQUIVALENCE_TASKS = ("encode", "score")
_MAX_THRESHOLD_WINDOW_S = 86400


def hybrid_equivalence_refusal(config: ModelConfig) -> str | None:
    """Why ``config`` may not serve a primitive from both its local and its remote profile, or ``None``.

    Under ``fallback`` and ``threshold`` one model name is served by two
    backends. For ``encode`` a difference between them is permanent, because
    the vectors are stored; for ``score`` it changes the score scale. Both are
    refused until the remote profile is shown to be equivalent to the local one.
    """
    routing = config.routing
    if routing is None or routing.policy not in _HYBRID_POLICIES:
        return None
    tasks = [name for name in _EQUIVALENCE_TASKS if getattr(config.tasks, name) is not None]
    if not tasks:
        return None
    return (
        f"Model '{config.sie_id}' would serve {' and '.join(tasks)} from both its local profile and remote "
        f"profile '{routing.fallback_profile}' under routing policy '{routing.policy}'; that is refused until "
        "the remote profile is shown to be equivalent to the local one"
    )


def remote_output_refusal(config: ModelConfig) -> str | None:
    """Why the remote profile cannot serve every output the model declares, or ``None``.

    Under ``fallback`` and ``threshold`` a caller cannot know which profile
    serves a request, so the outputs a request may ask for cannot depend on
    it. The remote profile's adapter class must declare every output the
    model does.
    """
    routing = config.routing
    if routing is None or routing.policy not in _HYBRID_POLICIES or routing.fallback_profile is None:
        return None
    variant = expand_profile_variants([config])[f"{config.sie_id}:{routing.fallback_profile}"]
    try:
        adapter_class = resolve_adapter_class(variant, Path())
    except (ImportError, ValueError):
        return f"Model '{config.sie_id}': the adapter of remote profile '{routing.fallback_profile}' cannot be imported"
    if config.tasks.generate is not None and not issubclass(adapter_class, GenerationAdapter):
        return f"Model '{config.sie_id}': remote profile '{routing.fallback_profile}' requires a GenerationAdapter"
    spec = getattr(adapter_class, "spec", None)
    uncovered = sorted(set(config.outputs) - set(getattr(spec, "outputs", ())))
    if not uncovered:
        return None
    return (
        f"Model '{config.sie_id}' declares {', '.join(uncovered)}, which remote profile "
        f"'{routing.fallback_profile}' does not produce; under routing policy '{routing.policy}' either profile "
        "may serve a request, so the remote profile must produce every output the model declares"
    )


def numerical_evidence_refusal(
    config: ModelConfig, *, device: str | None, engine_config: EngineConfig | None = None
) -> str | None:
    """Why current evidence does not admit this process's numerical bridge, or ``None``."""
    if hybrid_equivalence_refusal(config) is None:
        return None
    if device is None:
        return "hybrid execution device is ambiguous"
    routing = config.routing
    profile = config.resolve_profile((routing.fallback_profile if routing is not None else None) or "default")
    upstream_name = profile.loadtime.get("upstream")
    upstream = installed_upstreams().get(upstream_name) if isinstance(upstream_name, str) else None
    check = (
        sie_identity_refusal
        if upstream is not None and upstream.kind is UpstreamKind.SIE
        else openai_equivalence_refusal
    )
    return check(config, device=device, engine_config=engine_config)


# The adapter classes whose questions are fixed by their weights (sie_server.api.systemone.FIXED_QUESTION_ADAPTERS).
_FIXED_QUESTION_ADAPTERS = frozenset(
    {
        "sie_server.adapters.sglang.label_token:SGLangLabelTokenAdapter",
        "sie_server.adapters.decision.qwen_label_token:QwenLabelTokenAdapter",
        "sie_server.adapters.sequence_classification.adapter:SequenceClassificationAdapter",
    }
)


def fixed_question_fallback_refusal(config: ModelConfig) -> str | None:
    """Why a fixed-question model may not fall back to its routing profile, or ``None``.

    Its requests carry the ``default`` profile's labels as their questions, and a remote
    fallback profile cannot declare labels, so nothing shows it answers the same questions.
    A profile without ``labels`` asks no fixed questions: a sequence classifier without them
    serves ``extract`` only, and may fall back.
    """
    routing = config.routing
    if routing is None or routing.fallback_profile is None:
        return None
    default = config._resolve_profile_uncached("default")
    if default.adapter_path not in _FIXED_QUESTION_ADAPTERS or default.loadtime.get("labels") is None:
        return None
    return (
        f"Model '{config.sie_id}': a fixed-question model cannot fall back to '{routing.fallback_profile}', "
        "whose labels cannot be checked against the default profile's"
    )


def validate_model_routing(
    config: ModelConfig, *, device: str | None = None, engine_config: EngineConfig | None = None
) -> None:
    """Refuse a routing block this server cannot honour. Raises ``ValueError``.

    A queue worker accepts hybrid ``encode`` and ``score`` without evidence:
    it never decides a bridge itself, and each bridged request is admitted
    and verified per request instead.
    """
    routing = config.routing
    if routing is None:
        return
    queued = bool(os.environ.get("SIE_IPC_SOCKET_PATH"))
    if routing.policy == "threshold":
        if os.environ.get("SIE_THRESHOLD_ROUTING_ENABLED") != "true":
            msg = f"Model '{config.sie_id}': routing policy 'threshold' is not available yet"
            raise ValueError(msg)
        if not queued:
            raise ValueError("threshold routing requires a queue worker behind a threshold-enabled gateway")
        if (routing.window_s or 0) > _MAX_THRESHOLD_WINDOW_S or (routing.cooldown_s or 0) > _MAX_THRESHOLD_WINDOW_S:
            raise ValueError("threshold windows must not exceed 86400 seconds")
    refusal = hybrid_equivalence_refusal(config)
    if refusal is not None and routing.fallback_profile is not None:
        # Dispatch expands live fields. A reused mutable Python config must
        # not authorize those fields with an older resolved-profile cache.
        for name in ("default", routing.fallback_profile):
            if config.resolve_profile(name) != config._resolve_profile_uncached(name):
                raise ValueError("hybrid profile settings changed after resolution; reconstruct the model config")
    if refusal is not None and queued:
        refusal = None
    elif refusal is not None and device is not None:
        reason = numerical_evidence_refusal(config, device=device, engine_config=engine_config)
        refusal = f"{refusal}: {reason}" if reason is not None else None
    refusal = refusal or remote_output_refusal(config) or fixed_question_fallback_refusal(config)
    if refusal is not None:
        raise ValueError(refusal)
