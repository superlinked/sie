from __future__ import annotations

# IMPORTANT: HF timeout defaults must be installed BEFORE ``huggingface_hub``
# is imported anywhere in the process (the library reads HF_HUB_*_TIMEOUT
# at module import time). Inlined here — rather than imported from
# ``sie_server.core.hf_env`` — because importing ``sie_server.core.*``
# triggers ``core/__init__.py`` which transitively pulls in adapters and
# could one day import ``huggingface_hub`` itself, latching the stock 10 s
# defaults before our overrides land. Keep these two ``setdefault`` lines
# as the very first executable statements after ``__future__``.
import os
import sys

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

# hf-xet (HuggingFace's Xet download protocol) can hang indefinitely on Apple
# Silicon — it does NOT honour HF_HUB_DOWNLOAD_TIMEOUT, so a stuck ``xet_get``
# wedges model loads with no recovery (verified: bge-m3 load blocked forever in
# ``huggingface_hub.file_download.xet_get`` on macOS). Disable Xet on macOS so
# downloads use reliable HTTPS. CUDA/Linux keep Xet (faster, works there).
# Override by exporting HF_HUB_DISABLE_XET=0.
if sys.platform == "darwin":
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# Transformers 5.27 downloads compiled kernels from the Hugging Face Hub during
# a model load and prefers them to the packages of the bundle, which changes the
# model's answers. Serve with the locked packages only.
# Override by exporting USE_HUB_KERNELS=YES.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

# For a model that ships only ``pytorch_model.bin``, transformers downloads a
# safetensors conversion of the same weights in a background thread and never
# loads it. Override by exporting DISABLE_SAFETENSORS_CONVERSION=false.
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")

import hashlib
import logging
import shlex
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import click
import typer
from click.core import ParameterSource
from sie_sdk.bundle_utils import (
    ModelAdapterInventory,
    find_bundle_for_model_adapters,
    find_bundle_for_models,
    match_bundle_model_adapters,
    match_bundle_models,
)
from sie_sdk.cache import get_cache_config

import sie_server
from sie_server.api.decisions import router as decisions_router
from sie_server.api.generate import router as generate_router
from sie_server.api.openai_audio import router as openai_audio_router
from sie_server.api.openai_speech import router as openai_speech_router
from sie_server.app.app_state_config import (
    ENV_DEVICE,
    ENV_DEVICES,
    ENV_MODEL_FILTER,
    ENV_MODELS_DIR,
    ENV_PINNED_MODELS,
    ENV_POOL,
    ENV_PRELOAD_MODELS,
    AppStateConfig,
)
from sie_server.config.model import ModelConfig
from sie_server.config.upstreams import (
    REMOTE_SERVING_ENV,
    UPSTREAMS_FILE_ENV,
    UpstreamConfigError,
    load_upstreams,
    remote_serving_from_env,
)
from sie_server.core import gc_heap
from sie_server.core.data_dir import DATA_DIR_ENV, resolve_data_dir
from sie_server.core.deps import bundle_requirements_covered
from sie_server.core.loader import load_model_configs
from sie_server.core.logging import configure_logging, is_valid_log_level, valid_log_levels
from sie_server.core.model_suggestions import suggest_models
from sie_server.core.server_auth import (
    AUTH_MODE_ENV,
    AUTH_TOKEN_ENV,
    AuthConfigError,
    AuthMode,
    StoredToken,
    TokenFileError,
    allowed_hosts,
    configured_tokens,
    declares_tokens,
    is_loopback_host,
    load_or_create_token,
    requested_mode,
    resolve_auth_mode,
)
from sie_server.main import run_server

logger = logging.getLogger(__name__)


# Prefer the package-internal location so a fresh `pip install sie-server`
# followed by `sie-server serve` works out of the box (issue #820).
def _resolve_default_dir(name: str) -> Path:
    pkg_dir = Path(sie_server.__file__).parent
    bundled = pkg_dir / name
    if bundled.is_dir():
        return bundled
    # Fallback: source/dev layout (packages/sie_server/<name>)
    return pkg_dir.parent.parent / name


_DEFAULT_BUNDLES_DIR = _resolve_default_dir("bundles")
DEFAULT_MODELS_DIR = str(_resolve_default_dir("models"))


def _model_adapter_inventory(configs: dict[str, ModelConfig]) -> ModelAdapterInventory:
    """Build bundle-matching inputs from local or cloud-loaded model configs."""
    inventory: ModelAdapterInventory = {}
    for name, config in configs.items():
        adapter_path = config.resolve_profile("default").adapter_path
        adapter_module = adapter_path.split(":", maxsplit=1)[0]
        inventory[name] = ({adapter_module}, config.pool)
    return inventory


def detect_device() -> str:
    """Auto-detect the best available device: cuda > mps > cpu."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_device(device: str) -> str:
    """Resolve 'auto' to actual device, or return as-is."""
    if device == "auto":
        return detect_device()
    return device


def _is_listed_device(device: str, devices: Iterable[str]) -> bool:
    """Whether ``devices`` names ``device``. A name without an index, such as ``cuda``, stands for its whole kind."""
    kind, _, index = device.partition(":")
    for listed in devices:
        listed_kind, _, listed_index = listed.lower().partition(":")
        if kind == listed_kind and (index == listed_index or not index or not listed_index):
            return True
    return False


def parse_devices(value: str | None) -> list[str] | None:
    """Parse comma-separated concrete devices from an env var."""
    if value is None:
        return None
    devices = [item.strip() for item in value.split(",") if item.strip()]
    return devices or None


def _echo_suggestions(unknown: Iterable[str], known: Iterable[str]) -> None:
    """Print a ``did you mean`` line per unresolved id, when one is confident.

    Silent when nothing is close enough — a wrong guess is worse than none.
    """
    known = list(known)
    for name in unknown:
        suggestions = suggest_models(name, known)
        if suggestions:
            typer.echo(f"  '{name}': did you mean {', '.join(suggestions)}?", err=True)


SERVER_HOST_ENV = "SIE_SERVER_HOST"
_ENV_INSTRUMENTATION = "SIE_INSTRUMENTATION"
DEFAULT_SERVER_HOST = "127.0.0.1"


class RequiredAuthMode(StrEnum):
    NONE = "none"
    TOKEN = "token"  # noqa: S105 - an authentication mode, not a credential


def _stderr_is_terminal() -> bool:
    return sys.stderr.isatty()


def _echo_generated_token(stored: StoredToken, port: int) -> None:
    rule = "=" * 72
    read_token = f"cat {shlex.quote(str(stored.path))}"
    if _stderr_is_terminal():
        lines = [
            f"sie-server generated an API token and saved it to {stored.path}.",
            "It is shown only this once. Clients send it as 'Authorization: Bearer <token>'",
            "or 'x-api-key: <token>':",
            "",
            f"  export SIE_BASE_URL=http://localhost:{port}",
            f"  export SIE_API_KEY={stored.token}",
        ]
    else:
        lines = [
            f"sie-server generated an API token and saved it to {stored.path}.",
            "It is not printed because this output is not a terminal and may be kept in logs. Read it with:",
            "",
            f"  export SIE_BASE_URL=http://localhost:{port}",
            f"  export SIE_API_KEY=$({read_token})",
            "",
            "In a container, read it from the host instead:",
            "",
            f"  export SIE_API_KEY=$(docker exec <container> {read_token})",
            "",
            f"Or set {AUTH_TOKEN_ENV} yourself. Clients send the token as 'Authorization: Bearer <token>'",
            "or 'x-api-key: <token>':",
            "",
        ]
    lines += [
        '  curl -H "Authorization: Bearer $SIE_API_KEY" $SIE_BASE_URL/v1/models',
        "",
        f"The server listens on port {port}. When a container publishes it on another host port,",
        "use the host port in SIE_BASE_URL.",
        "",
        f"A new container generates a new token, unless a volume keeps {stored.path.parent}",
        f"or {AUTH_TOKEN_ENV} is set.",
        "",
        f"To serve without a token, set {AUTH_MODE_ENV}=none.",
    ]
    typer.echo("\n".join([rule, *lines, rule]), err=True)


def _prepare_auth(
    *, host: str, port: int, host_is_default: bool, require_auth_mode: RequiredAuthMode | None = None
) -> AuthMode:
    """Resolve the server's auth mode, provision its token, and warn about exposure."""
    exposed = not is_loopback_host(host)
    requested = requested_mode(os.environ)
    tokens = configured_tokens(os.environ)
    try:
        mode = resolve_auth_mode(
            requested, has_tokens=bool(tokens), exposed=exposed, declares_tokens=declares_tokens(os.environ)
        )
        allowed_hosts(os.environ)
    except AuthConfigError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from None

    if require_auth_mode is not None and mode != require_auth_mode.value:
        typer.echo("Error: resolved authentication mode does not match --require-auth-mode", err=True)
        raise typer.Exit(1)

    if mode == "token" and tokens:
        typer.echo(f"Auth: every route except /healthz, /livez and /readyz requires one of {len(tokens)} token(s)")
    elif mode == "token":
        open_hint = f"To serve without a token, set {AUTH_MODE_ENV}=none."
        directory = resolve_data_dir()
        if directory is None:
            typer.echo(
                f"Error: this server requires a token, but there is no home directory to keep a generated "
                f"one in. Set {AUTH_TOKEN_ENV}, or set {DATA_DIR_ENV} to a private directory. {open_hint}",
                err=True,
            )
            raise typer.Exit(1)
        try:
            stored = load_or_create_token(directory)
        except TokenFileError as exc:
            typer.echo(
                f"Error: {exc}\nThis server requires a token and keeps a generated one in {directory}. "
                f"To use your own instead, set {AUTH_TOKEN_ENV}. {open_hint}",
                err=True,
            )
            raise typer.Exit(1) from None
        if stored.created:
            _echo_generated_token(stored, port)
        else:
            typer.echo(f"Auth: every route except /healthz, /livez and /readyz requires the token in {stored.path}")

    if exposed and mode == "none":
        typer.echo(
            f"Warning: authentication is off ({AUTH_MODE_ENV}=none) and sie-server listens on "
            f"{host}:{port}. Anyone who can reach that address can use this server.",
            err=True,
        )
    if host_is_default:
        typer.echo(
            f"Notice: sie-server listens on {host}, so only this machine can reach it. "
            f"Pass --host 0.0.0.0 or set {SERVER_HOST_ENV}=0.0.0.0 to serve other machines.",
            err=True,
        )
    return mode


def _came_from_command_line(param: str) -> bool:
    """Whether ``param`` was typed on the command line rather than defaulted.

    Options carrying ``envvar=`` reach the handler populated from the
    environment, indistinguishable from a typed flag by value alone. Click
    records where each value came from, so ask it.

    Returns ``False`` when there is no active Click context (direct calls in
    tests), which keeps the lenient path — the strict one is opt-in.
    """
    return _parameter_source(param) == ParameterSource.COMMANDLINE


def _parameter_source(param: str) -> ParameterSource | None:
    ctx = click.get_current_context(silent=True)
    if ctx is None:
        return None
    return ctx.get_parameter_source(param)


def _canonical_model_id(value: str) -> str:
    """Normalize model IDs consistently with registry pin matching."""
    base, separator, profile = value.strip().lower().partition(":")
    base = base.strip()
    profile = profile.strip()
    if not separator or not profile or profile == "default":
        return base
    return f"{base}:{profile}"


app = typer.Typer(
    name="sie-server",
    help="Search Inference Engine - GPU inference server for search workloads",
    no_args_is_help=True,
    add_completion=False,
)


# Use callback to prevent serve from being the default command
@app.callback()
def callback() -> None:
    """Search Inference Engine - GPU inference server for search workloads."""
    # Compose files and Helm charts pass a blank value for a setting that nobody filled in.
    for name in (ENV_DEVICE, ENV_MODELS_DIR, ENV_MODEL_FILTER, _ENV_INSTRUMENTATION):
        if not os.environ.get(name, "").strip():
            os.environ.pop(name, None)


def load_bundle(
    bundle_name: str,
    bundles_dir: Path,
    models_dir: str | None = None,
    *,
    pool_name: str | None = None,
) -> list[str]:
    """Load model names from a bundle file using adapter-based matching.

    Args:
        bundle_name: Name of the bundle (without .yaml extension).
        bundles_dir: Path to the bundles directory.
        models_dir: Path to the models directory for adapter matching.
            Defaults to DEFAULT_MODELS_DIR.

    Returns:
        List of model names whose adapters match the bundle's adapter list.

    Raises:
        FileNotFoundError: If bundle file doesn't exist.
    """
    bundle_path = bundles_dir / f"{bundle_name}.yaml"
    if not bundle_path.exists():
        msg = f"Bundle file not found: {bundle_path}"
        raise FileNotFoundError(msg)

    resolved_models_dir = Path(models_dir) if models_dir else Path(DEFAULT_MODELS_DIR)
    return match_bundle_models(bundle_path, resolved_models_dir, pool_name=pool_name)


@app.command("resolve-deps")
def resolve_deps(
    bundle: str | None = typer.Option(None, "--bundle", "-b", help="Bundle name to resolve deps for"),
    models: str | None = typer.Option(None, "--models", "-m", help="Comma-separated model names"),
    models_dir: str = typer.Option(DEFAULT_MODELS_DIR, "--models-dir", help="Models directory"),
    output_json: bool = typer.Option(False, "--json", help="Output as JSON"),
    cpu: bool = typer.Option(False, "--cpu", help="Exclude CUDA-only dependencies (flash-attn)"),
    lock: Path | None = typer.Option(None, "--lock", help="uv.lock used to pin ranged bundle dependencies"),  # noqa: B008
    constraints_output: Path | None = typer.Option(  # noqa: B008
        None,
        "--constraints-output",
        help="Write uv.lock constraints for the bundle's locked transitive closure",
    ),
) -> None:
    """Resolve and print dependencies for a bundle or model list.

    Outputs requirements to stdout (one per line).
    Used by serve.bash to sync deps before starting the server.

    Use --cpu flag when building CPU-only images to exclude flash-attn
    and other CUDA-only dependencies.

    ``--lock`` and ``--constraints-output`` together write a constraints file
    that pins ranged dependencies and their locked transitive closure to
    ``uv.lock``. Lines are ``name==version`` only (pip rejects extras). Exact
    pins, URL/VCS specs, and ranges that do not contain the locked version are
    not tightened. The file starts with a comment that the pins can install an
    older release than an unconstrained build of the same commit. Stdout stays
    the bundle requirements.
    """
    from sie_server.bundle_requirements import (
        incompatible_wheels,
        interpreter_python,
        lock_constraint_lines,
        parse_uv_lock,
    )
    from sie_server.core.deps import collect_bundle_deps

    if (lock is None) != (constraints_output is None):
        typer.echo("Error: --lock and --constraints-output must be used together", err=True)
        raise typer.Exit(1)
    if output_json and constraints_output is not None:
        typer.echo("Error: --constraints-output cannot be combined with --json", err=True)
        raise typer.Exit(1)

    models_path = Path(models_dir).resolve()
    bundles_dir = _DEFAULT_BUNDLES_DIR
    pool_name = os.environ.get(ENV_POOL) or None

    if bundle and models:
        typer.echo("Error: Cannot specify both --bundle and --models", err=True)
        raise typer.Exit(1)

    if not bundle and not models:
        typer.echo("Error: Either --bundle or --models must be specified", err=True)
        raise typer.Exit(1)

    # Resolve bundle name: explicit --bundle, or find best bundle for --models
    if bundle:
        resolved_bundle = bundle
    else:
        model_list = [m.strip() for m in models.split(",") if m.strip()]  # type: ignore
        matched = find_bundle_for_models(model_list, bundles_dir, models_path, pool_name=pool_name)
        if not matched:
            typer.echo(f"Error: No bundle found covering models: {', '.join(model_list)}", err=True)
            raise typer.Exit(1)
        resolved_bundle = matched

    result = collect_bundle_deps(resolved_bundle, bundles_dir, models_path, exclude_cuda=cpu, pool_name=pool_name)

    if result.conflicts:
        if output_json:
            import json

            typer.echo(json.dumps({"error": "conflicts", "conflicts": result.conflicts}), err=True)
        else:
            typer.echo("Dependency conflicts detected:", err=True)
            for conflict in result.conflicts:
                typer.echo(f"  - {conflict}", err=True)
        raise typer.Exit(1)

    incompatible = incompatible_wheels(result.requirements)
    if incompatible:
        running = f"Python {interpreter_python()}"
        for wheel in incompatible:
            needs = " or ".join(f"Python {version}" for version in wheel.pythons)
            way_out = (
                f"rerun with --cpu to leave out CUDA-only packages, or use {needs}"
                if wheel.cuda_only
                else f"use {needs}"
            )
            typer.echo(
                f"Error: {wheel.name} wheel {wheel.filename} is built for {', '.join(wheel.wheel_tags)} ({needs}) "
                f"and cannot be installed on {running}: {way_out}",
                err=True,
            )
        raise typer.Exit(1)

    if constraints_output is not None and lock is not None:
        try:
            parsed_lock = parse_uv_lock(lock)
        except (OSError, ValueError) as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
        body = "\n".join(lock_constraint_lines(result.requirements, parsed_lock))
        constraints_output.write_text(f"{body}\n" if body else "", encoding="utf-8")

    if output_json:
        import json

        typer.echo(json.dumps(result.to_dict()))
    else:
        # Print requirements to stdout for shell scripts to consume
        for req in result.requirements:
            typer.echo(req)


@app.command("openapi")
def openapi_export(
    output: Path | None = typer.Option(None, "--output", "-o", help="Output file path (default: stdout)"),  # noqa: B008
    indent: int = typer.Option(2, "--indent", help="JSON indentation level"),
) -> None:
    """Export the OpenAPI spec as a static JSON file."""
    import json
    from importlib.metadata import version as pkg_version

    from fastapi import FastAPI

    from sie_server.api.encode import router as encode_router
    from sie_server.api.extract import router as extract_router
    from sie_server.api.health import router as health_router
    from sie_server.api.models import router as models_router
    from sie_server.api.openai_compat import router as openai_router
    from sie_server.api.openai_completions import router as openai_completions_router
    from sie_server.api.openapi import setup_custom_openapi_schema
    from sie_server.api.root import router as root_router
    from sie_server.api.score import router as score_router
    from sie_server.api.systemone import router as systemone_router
    from sie_server.api.ws import router as ws_router

    # Build a lightweight FastAPI app for the PUBLISHED API surface — no lifespan (no GPU
    # init, model registry, telemetry, or NATS). NOTE: the direct-container convenience routes
    # are intentionally excluded from the committed openapi.json — the ``openai_local`` router
    # (/v1/chat/completions + /v1/rerank) proxies managed MLX/SGLang children for single-node
    # serving, and /v1/messages and /v1/responses are translated onto it, while the Rust
    # gateway owns the published production chat, Messages and Responses contracts. The
    # SIE-native ``generate`` route is part of the worker contract and is published here.
    app_ = FastAPI(
        title="SIE Server",
        description="Search Inference Engine - GPU inference server for search workloads",
        version="0.1.0",
    )
    app_.include_router(root_router)
    app_.include_router(health_router)
    app_.include_router(encode_router)
    app_.include_router(extract_router)
    app_.include_router(generate_router)
    app_.include_router(score_router)
    app_.include_router(models_router)
    app_.include_router(ws_router)
    app_.include_router(openai_audio_router)
    app_.include_router(openai_speech_router)
    app_.include_router(openai_router)
    app_.include_router(openai_completions_router)
    app_.include_router(systemone_router)
    app_.include_router(decisions_router)
    setup_custom_openapi_schema(app_)

    spec = app_.openapi()
    spec["info"]["version"] = pkg_version("sie-server")

    json_str = json.dumps(spec, indent=indent) + "\n"
    if output:
        output.write_text(json_str)
        typer.echo(f"OpenAPI spec written to {output}")
    else:
        typer.echo(json_str, nl=False)


def select_bundle_or_models(bundle: str | None, models: str | None) -> tuple[str | None, str | None, str | None]:
    """Return the bundle or the models that ``serve`` selects, and the baked bundle of the image.

    ``mise run serve`` calls it too, to install the dependencies of the same selection.
    """
    if bundle and models and _parameter_source("models") == ParameterSource.ENVIRONMENT:
        typer.echo(f"Notice: --bundle {bundle} was given, so {ENV_MODEL_FILTER} is ignored.", err=True)
        models = None
    if bundle and models:
        typer.echo("Error: Cannot specify both --bundle and --models", err=True)
        raise typer.Exit(1)

    runtime_bundle = os.environ.get("SIE_BUNDLE")
    baked_bundle = (
        runtime_bundle if runtime_bundle and (_DEFAULT_BUNDLES_DIR / f"{runtime_bundle}.yaml").exists() else None
    )
    if bundle and baked_bundle and bundle != baked_bundle:
        typer.echo(
            f"Error: Bundle '{bundle}' is incompatible with baked bundle '{baked_bundle}'; "
            f"use an image built for bundle '{bundle}'",
            err=True,
        )
        raise typer.Exit(1)

    # Release images declare their baked dependency bundle through SIE_BUNDLE,
    # while the local ``mise run serve`` path resolves the default bundle when
    # neither selector is provided. Honour both here so the advertised catalog
    # never includes models whose adapter dependencies are absent.
    if not bundle and not models:
        bundle = baked_bundle or "default"
    return bundle, models, baked_bundle


@app.command()
def serve(
    port: int = typer.Option(8080, "--port", "-p", help="Port to listen on"),
    host: str = typer.Option(
        DEFAULT_SERVER_HOST,
        "--host",
        envvar=SERVER_HOST_ENV,
        help="Address to bind to. The default accepts connections from this machine only; "
        "use 0.0.0.0 to listen on every interface.",
    ),
    device: str = typer.Option(
        "auto", "--device", "-d", envvar=ENV_DEVICE, help="Device to use (auto, cuda, mps, cpu)"
    ),
    models_dir: str = typer.Option(
        DEFAULT_MODELS_DIR,
        "--models-dir",
        envvar=ENV_MODELS_DIR,
        help="Models directory (local path, s3://, gs://, abfs(s)://, or oss://)",
    ),
    bundle: str | None = typer.Option(None, "--bundle", "-b", help="Bundle name to load (from bundles/ dir)"),
    models: str | None = typer.Option(
        None, "--models", "-m", envvar=ENV_MODEL_FILTER, help="Comma-separated model names to load"
    ),
    local_cache: str | None = typer.Option(None, "--local-cache", help="Local cache directory (default: HF_HOME)"),
    cluster_cache: str | None = typer.Option(
        None,
        "--cluster-cache",
        help="Cluster cache URL (s3://, gs://, abfs(s)://, or oss://)",
    ),
    hf_fallback: bool | None = typer.Option(
        None,
        "--hf-fallback/--no-hf-fallback",
        help="Override HuggingFace Hub fallback (default: SIE_HF_FALLBACK or enabled)",
    ),
    reload: bool = typer.Option(default=False, help="Enable auto-reload for development"),
    tracing: bool = typer.Option(default=False, help="Enable OpenTelemetry tracing (exports to localhost:4317)"),
    instrumentation: bool = typer.Option(
        False, "--instrumentation", "-i", envvar=_ENV_INSTRUMENTATION, help="Enable batch instrumentation logging"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose logging"),
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            "-l",
            envvar="SIE_LOG_LEVEL",
            help="Log level (DEBUG, INFO, WARNING, ERROR). Helm sets SIE_LOG_LEVEL for workers.",
        ),
    ] = "info",
    preload: str | None = typer.Option(None, "--preload", help="Comma-separated model names to preload at startup"),
    json_logs: bool = typer.Option(False, "--json-logs", help="Enable structured JSON logging (for Loki)"),
    upstreams_file: Annotated[
        str | None,
        typer.Option(
            "--upstreams-file",
            envvar=UPSTREAMS_FILE_ENV,
            help="YAML file of upstreams for remote profiles. Credentials are named environment variables.",
        ),
    ] = None,
    remote_serving: Annotated[
        bool | None,
        typer.Option(
            "--remote-serving/--no-remote-serving",
            help=(
                "Global switch for remote profiles. Off refuses every remote profile and sends nothing upstream. "
                f"Without the flag, {REMOTE_SERVING_ENV} decides: unset means on, anything unrecognised means off."
            ),
        ),
    ] = None,
    require_auth_mode: Annotated[
        RequiredAuthMode | None,
        typer.Option(
            "--require-auth-mode",
            help="Require the resolved authentication mode without changing its configuration.",
        ),
    ] = None,
) -> None:
    """Start the SIE inference server."""
    from sie_sdk.storage import is_cloud_path

    # An explicit --log-level typo is an immediate, cheap-to-fix mistake at the
    # command line, so reject it rather than starting a server that quietly
    # ignores the flag. A bad SIE_LOG_LEVEL takes the softer path inside
    # configure_logging (a loud warning, no crash) because it comes from a Helm
    # value and must not crash-loop a pod.
    #
    # The parameter is bound to both, so the source has to be asked for
    # explicitly: `envvar="SIE_LOG_LEVEL"` means an unset flag still arrives
    # here carrying the environment's value.
    if _came_from_command_line("log_level") and not is_valid_log_level(log_level):
        typer.echo(
            f"Error: Invalid --log-level {log_level!r}. Valid levels: {', '.join(valid_log_levels())}",
            err=True,
        )
        raise typer.Exit(1)

    # Configure logging (supports JSON format for Loki compatibility)
    configure_logging(verbose=verbose, json_format=json_logs or None, level_name=log_level)

    # Handle models directory - cloud URLs pass through, local paths resolve
    if is_cloud_path(models_dir):
        models_dir_resolved = models_dir
    else:
        models_path = Path(models_dir).resolve()
        if not models_path.exists():
            typer.echo(f"Warning: Models directory '{models_path}' does not exist", err=True)
        models_dir_resolved = str(models_path)

    # Resolve device (auto-detect if needed)
    device = device.strip().lower()
    resolved_device = resolve_device(device)
    resolved_devices = parse_devices(os.environ.get(ENV_DEVICES))
    # AppStateConfig raises "cpu" to the kind of SIE_DEVICES, because a detected
    # "cpu" and a chosen one look the same there.
    if device != "auto" and resolved_devices and not _is_listed_device(device, resolved_devices):
        typer.echo(f"Error: The device '{device}' is not in {ENV_DEVICES} ({','.join(resolved_devices)})", err=True)
        raise typer.Exit(1)
    pool_name = os.environ.get(ENV_POOL) or None

    # Handle bundle/models filter
    model_filter: list[str] | None = None
    bundle, models, baked_bundle = select_bundle_or_models(bundle, models)

    all_configs: dict[str, ModelConfig] | None = None
    model_adapters: ModelAdapterInventory | None = None
    if is_cloud_path(models_dir_resolved):
        all_configs = load_model_configs(models_dir_resolved)
        model_adapters = _model_adapter_inventory(all_configs)

    if bundle:
        bundles_dir = _DEFAULT_BUNDLES_DIR
        if not bundles_dir.exists():
            typer.echo(f"Error: Bundles directory not found: {bundles_dir}", err=True)
            raise typer.Exit(1)
        try:
            if model_adapters is not None:
                model_filter = match_bundle_model_adapters(
                    bundles_dir / f"{bundle}.yaml",
                    model_adapters,
                    pool_name=pool_name,
                )
            else:
                model_filter = load_bundle(bundle, bundles_dir, models_dir_resolved, pool_name=pool_name)
            typer.echo(f"Bundle '{bundle}': {len(model_filter)} models")
        except FileNotFoundError as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1) from e

    if models:
        model_filter = [m.strip() for m in models.split(",") if m.strip()]
        typer.echo(f"Model filter: {len(model_filter)} models")
        # Validate model names exist by loading configs and checking
        if all_configs is None:
            all_configs = load_model_configs(models_dir_resolved)
        unknown = [m for m in model_filter if m not in all_configs]
        if unknown:
            typer.echo(f"Error: Unknown model(s): {', '.join(unknown)}", err=True)
            # The old fallback printed the first ten ids alphabetically, which
            # for this catalog is always the same Alibaba-NLP/BAAI block — no
            # help at all for a mistyped Qwen id. Suggest per unknown id instead.
            _echo_suggestions(unknown, all_configs)
            # Deliberately does not echo --models-dir: it accepts cloud URLs
            # (s3://, abfss://, ...) which can carry a SAS token or embedded
            # credentials, and stderr is collected by CI and container log
            # shippers. The caller just supplied the value, so naming the count
            # is enough.
            typer.echo(f"The configured models directory has {len(all_configs)} model configs.", err=True)
            raise typer.Exit(1)

    # Augment the filter with explicitly-allowed extra model ids (opt-in via
    # ``SIE_EXTRA_MODELS``). A bundle's filter is built by scanning model YAML
    # files, so it only contains *base* ids — it can't see profile-variant ids
    # like ``Qwen/Qwen3.6-27B:rtx-pro-6000`` that the loader expands at runtime.
    # A worker that serves a base model's adapter can also serve that model's
    # profile variants (same adapter, same weights, different launch flags), so
    # allow naming them here. Validated against the variant-expanded config set.
    # The advertised bundle (``SIE_BUNDLE`` below) is unchanged, so gateway
    # routing by adapter→bundle still resolves these variants to this worker.
    extra_models_env = os.environ.get("SIE_EXTRA_MODELS")
    if extra_models_env and model_filter is not None:
        extras = [m.strip() for m in extra_models_env.split(",") if m.strip()]
        if all_configs is None:
            all_configs = load_model_configs(models_dir_resolved)
        unknown_extra = [m for m in extras if m not in all_configs]
        if unknown_extra:
            typer.echo(f"Error: SIE_EXTRA_MODELS unknown model(s): {', '.join(unknown_extra)}", err=True)
            _echo_suggestions(unknown_extra, all_configs)
            raise typer.Exit(1)
        model_filter = sorted(set(model_filter) | set(extras))
        typer.echo(f"Extra models added to filter: {', '.join(extras)}")

    # Explicit selectors must not escape a release image's dependency boundary.
    # Local ``mise run serve -- -m ...`` has no initial known bundle and keeps the
    # ad-hoc dependency-resolution path in tools/mise_tasks/serve.bash.
    if baked_bundle and model_filter is not None:
        if model_adapters is not None:
            baked_models = set(
                match_bundle_model_adapters(
                    _DEFAULT_BUNDLES_DIR / f"{baked_bundle}.yaml",
                    model_adapters,
                    pool_name=pool_name,
                )
            )
        else:
            baked_models = set(
                load_bundle(baked_bundle, _DEFAULT_BUNDLES_DIR, models_dir_resolved, pool_name=pool_name)
            )
        incompatible: list[str] = []
        for selected_model in sorted(set(model_filter) - baked_models):
            if model_adapters is not None:
                selected_bundle = find_bundle_for_model_adapters(
                    [selected_model],
                    _DEFAULT_BUNDLES_DIR,
                    model_adapters,
                    pool_name=pool_name,
                )
            else:
                selected_bundle = find_bundle_for_models(
                    [selected_model],
                    _DEFAULT_BUNDLES_DIR,
                    Path(models_dir_resolved),
                    pool_name=pool_name,
                )
            # Adapter code ships in every server image; only bundle
            # dependencies differ. A bundle whose requirements the baked bundle
            # already declares (none, as for the Fake Engine, or the same
            # SGLang stack) cannot escape the image's baked environment.
            if selected_bundle and bundle_requirements_covered(selected_bundle, baked_bundle, _DEFAULT_BUNDLES_DIR):
                continue
            incompatible.append(selected_model)
        if incompatible:
            if model_adapters is not None:
                recommended = find_bundle_for_model_adapters(
                    model_filter,
                    _DEFAULT_BUNDLES_DIR,
                    model_adapters,
                    pool_name=pool_name,
                )
            else:
                recommended = find_bundle_for_models(
                    model_filter,
                    _DEFAULT_BUNDLES_DIR,
                    Path(models_dir_resolved),
                    pool_name=pool_name,
                )
            recommendation = (
                f"; use an image built for bundle '{recommended}'"
                if recommended
                else "; use an image whose bundle contains all selected models"
            )
            typer.echo(
                f"Error: Model(s) {', '.join(incompatible)} are incompatible with baked bundle "
                f"'{baked_bundle}'{recommendation}",
                err=True,
            )
            raise typer.Exit(1)

    os.environ[_ENV_INSTRUMENTATION] = "true" if instrumentation else "false"
    os.environ.setdefault(gc_heap.ENV, "1")
    if baked_bundle:
        os.environ["SIE_BUNDLE"] = baked_bundle
    elif bundle:
        os.environ["SIE_BUNDLE"] = bundle
    elif model_filter:
        digest = hashlib.sha256(",".join(sorted(model_filter)).encode("utf-8")).hexdigest()[:12]
        os.environ["SIE_BUNDLE"] = f"adhoc-{digest}"
    else:
        os.environ["SIE_BUNDLE"] = "default"
    # Pass cache config via environment variables
    if local_cache:
        os.environ["SIE_LOCAL_CACHE"] = str(Path(local_cache).resolve())
    elif local_cache is not None and "SIE_LOCAL_CACHE" in os.environ:
        del os.environ["SIE_LOCAL_CACHE"]

    if cluster_cache:
        os.environ["SIE_CLUSTER_CACHE"] = cluster_cache
    elif cluster_cache is not None and "SIE_CLUSTER_CACHE" in os.environ:
        del os.environ["SIE_CLUSTER_CACHE"]

    if hf_fallback is not None:
        os.environ["SIE_HF_FALLBACK"] = "true" if hf_fallback else "false"

    # Configure tracing via environment variables
    if tracing:
        os.environ["SIE_TRACING_ENABLED"] = "true"
        # Set standard OTel env vars for local Jaeger
        os.environ.setdefault("OTEL_SERVICE_NAME", "sie-server")
        os.environ.setdefault("OTEL_TRACES_EXPORTER", "otlp")
        os.environ.setdefault("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
        typer.echo("Tracing enabled - exporting to localhost:4317")
        typer.echo("Start Jaeger with: mise run jaeger")

    auth_mode = _prepare_auth(
        host=host,
        port=port,
        host_is_default=_parameter_source("host") in (None, ParameterSource.DEFAULT),
        require_auth_mode=require_auth_mode,
    )

    typer.echo(f"Starting SIE server on {host}:{port}")

    typer.echo(f"Models directory: {models_dir_resolved}")
    typer.echo(f"Device: {resolved_device}")
    if resolved_devices:
        typer.echo(f"Devices: {', '.join(resolved_devices)}")
    if resolved_device == "mps":
        # Apple-Silicon banner: surface the one-command local OpenAI endpoint so the
        # first-run experience points at the docs / OpenAI base URL.
        typer.echo("")
        typer.echo("  Apple Silicon (Metal) — one local OpenAI-compatible endpoint:")
        typer.echo(f"    →  API docs     http://localhost:{port}/docs")
        typer.echo(
            f"    →  OpenAI base  http://localhost:{port}/v1   (embeddings · rerank; chat/completions with -b sglang)"
        )
        typer.echo("")
    cache_config = get_cache_config()
    if cache_config.cluster_cache:
        typer.echo("Cluster cache: configured")
    if not cache_config.hf_fallback:
        typer.echo("HuggingFace Hub fallback: disabled")

    # Handle preload models (CLI flag takes precedence, then env var from Helm configmap)
    preload_models: list[str] | None = None
    # A bundle may match no model yet: its worker can receive models later, so
    # only a model filter that the operator wrote refuses a preload when empty.
    preload_filter = model_filter if model_filter or models else None
    if preload:
        preload_models = [m.strip() for m in preload.split(",") if m.strip()]
        if preload_filter is not None:
            invalid = [m for m in preload_models if m not in preload_filter]
            if invalid:
                typer.echo(f"Error: Preload model(s) not in model filter: {', '.join(invalid)}", err=True)
                _echo_suggestions(invalid, preload_filter)
                raise typer.Exit(1)
        typer.echo(f"Preload: {len(preload_models)} models will be loaded at startup")
    else:
        preload_env = os.environ.get(ENV_PRELOAD_MODELS)
        if preload_env:
            preload_models = [m.strip() for m in preload_env.split(",") if m.strip()]
            if preload_models:
                if preload_filter is not None:
                    invalid = [m for m in preload_models if m not in preload_filter]
                    if invalid:
                        typer.echo(f"Error: Preload model(s) not in model filter: {', '.join(invalid)}", err=True)
                        _echo_suggestions(invalid, preload_filter)
                        raise typer.Exit(1)
                typer.echo(f"Preload (from env): {len(preload_models)} models will be loaded at startup")

    pinned_env = os.environ.get(ENV_PINNED_MODELS)
    pinned_models = [m.strip() for m in pinned_env.split(",") if m.strip()] if pinned_env else None
    if pinned_models:
        if model_filter is not None:
            selected_model_ids = {_canonical_model_id(model_id) for model_id in model_filter}
            invalid = [
                model_id for model_id in pinned_models if _canonical_model_id(model_id) not in selected_model_ids
            ]
            if invalid:
                typer.echo(f"Error: Pinned model(s) not in model filter: {', '.join(invalid)}", err=True)
                _echo_suggestions(invalid, model_filter)
                raise typer.Exit(1)
        typer.echo(f"Pinned (from env): {len(pinned_models)} models will be kept resident")

    if remote_serving is None:
        remote_serving = remote_serving_from_env(os.environ.get(REMOTE_SERVING_ENV))
    if upstreams_file:
        # Same split as --log-level: a typed flag fails fast, a value from the
        # environment (Helm) warns and loads no upstream rather than crash-loop.
        # With no upstream loaded, nothing is sent outside this deployment.
        try:
            upstreams = load_upstreams(upstreams_file)
        except UpstreamConfigError as exc:
            if _came_from_command_line("upstreams_file"):
                typer.echo(f"Error: {exc}", err=True)
                raise typer.Exit(1) from None
            typer.echo(f"Warning: {exc}. No upstream is loaded and remote serving is off.", err=True)
            upstreams_file = None
            remote_serving = False
        else:
            typer.echo(f"Upstreams: {', '.join(sorted(upstreams)) or 'none defined'}")

    config = AppStateConfig(
        models_dir=models_dir_resolved,
        device=resolved_device,
        devices=resolved_devices,
        model_filter=model_filter,
        preload_models=preload_models,
        pinned_models=pinned_models,
        pool_name=pool_name,
        upstreams_file=upstreams_file,
        remote_serving=remote_serving,
        auth_mode=auth_mode,
        bind_host=host,
    )
    if upstreams_file and not remote_serving:
        typer.echo("Remote serving: off. Every remote profile is refused.")

    uvicorn_log = "debug" if verbose else log_level.strip().lower()
    if uvicorn_log not in ("critical", "error", "warning", "info", "debug", "trace"):
        uvicorn_log = "info"

    run_server(host=host, port=port, reload=reload, config=config, uvicorn_log_level=uvicorn_log)


if __name__ == "__main__":
    app()
