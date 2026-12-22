import logging
import math
import os
import time
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from typing import TYPE_CHECKING, Any, TypeVar

import msgspec
from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse

from sie_server.adapters.errors import InputTooLongError, UpstreamUnavailableError
from sie_server.api.openai_errors import openai_type_for_status
from sie_server.api.serialization import MsgPackResponse, _convert_for_json
from sie_server.core.model_suggestions import model_not_found_message
from sie_server.core.oom import is_oom_error
from sie_server.core.timing import RequestTiming
from sie_server.core.worker import QueueFullError
from sie_server.core.worker.types import LoraLoadFailedError, LoraNotReadyError, WorkerDrainedError, lora_subject
from sie_server.observability.tracing import get_current_trace_id
from sie_server.observability.worker_telemetry import worker_telemetry, worker_telemetry_enabled
from sie_server.types.responses import ErrorCode

if TYPE_CHECKING:
    from opentelemetry.trace import Span

    from sie_server.core.registry import ModelRegistry

# Default Retry-After (seconds) returned alongside RESOURCE_EXHAUSTED when no
# engine-config override is supplied. Kept small enough that an SDK using the
# default backoff (5 → 10 → 20 s) will typically land within the LRU-eviction
# + recovery window. Operators can override per-cluster via
# ``engine_config.oom_recovery.retry_after_s`` (env: SIE_OOM_RECOVERY__RETRY_AFTER_S).
_OOM_DEFAULT_RETRY_AFTER_S = 5

# Retry-After (seconds) for transient 503 QUEUE_FULL responses. The queue
# drains at inference speed, so pressure typically clears within a second
# or two — much faster than a model load, hence smaller than the
# MODEL_LOADING/OOM values.
_QUEUE_FULL_RETRY_AFTER_S = 1

# Ceiling on a native encode/score/extract request body. Defaults to the
# largest native ingress ceiling the OSS gateway enforces (34 MiB, its extract
# body bound), so a server behind that gateway never refuses a body the
# gateway already admitted, while a server exposed directly cannot be made
# to buffer an unbounded body before admission runs.
_DEFAULT_MAX_REQUEST_BODY_BYTES = 34 * 1024 * 1024


def _request_body_limit_from_env() -> int:
    raw = os.environ.get("SIE_MAX_REQUEST_BODY_BYTES")
    if raw is None:
        return _DEFAULT_MAX_REQUEST_BODY_BYTES
    limit = int(raw)
    if limit < 0:
        msg = "SIE_MAX_REQUEST_BODY_BYTES must be non-negative"
        raise ValueError(msg)
    return limit


MAX_REQUEST_BODY_BYTES = _request_body_limit_from_env()

# Retry-After (seconds) for a request that was still queued when its model
# was evicted (``WorkerDrainedError``). Matches the ``MODEL_LOADING``
# Retry-After the state checks above already emit: the client's next attempt
# will re-trigger the load, so the wait it should expect is a model load.
WORKER_DRAINED_RETRY_AFTER_S = 5


def oom_retry_after_from_registry(registry: "ModelRegistry | None") -> int:
    """Resolve the OOM ``Retry-After`` value from a registry's engine config.

    Falls back to ``_OOM_DEFAULT_RETRY_AFTER_S`` when:

    - The registry is ``None`` (early app startup, edge tests).
    - The registry has no engine config attached (legacy embed-only test
      harnesses).
    - The chained attribute access does not yield an ``int`` — protects
      tests that use ``MagicMock(spec=ModelRegistry)`` without explicitly
      stubbing ``engine_config``. Without this fallback the ``Retry-After``
      header would receive ``str(<Mock>)``, breaking the SDK's parsing.

    Centralised so the three API route handlers stay one-liners.
    """
    if registry is None or registry.engine_config is None:
        return _OOM_DEFAULT_RETRY_AFTER_S
    value = registry.engine_config.oom_recovery.retry_after_s
    if not isinstance(value, int):
        # Defensive: a misconfigured test fixture / future schema change
        # would otherwise silently emit a garbage Retry-After header.
        return _OOM_DEFAULT_RETRY_AFTER_S
    return value


logger = logging.getLogger(__name__)

T = TypeVar("T")


# Content types
MSGPACK_CONTENT_TYPE = "application/msgpack"
JSON_CONTENT_TYPE = "application/json"

# Version negotiation headers
SERVER_VERSION_HEADER = "X-SIE-Server-Version"
SDK_VERSION_HEADER = "X-SIE-SDK-Version"

# Remote-serving disclosure
SERVED_BY_HEADER = "X-SIE-Served-By"
UPSTREAM_HEADER = "X-SIE-Upstream"
# Set to ``true`` on an OpenAI-compatible embeddings response when at least one
# input was longer than the model's input window and was cut to fit. The
# OpenAI body has no place for it; the native encode route reports the same
# fact per item as ``truncated: true``.
INPUT_TRUNCATED_HEADER = "X-SIE-Input-Truncated"


def queue_full_exception(error: QueueFullError) -> HTTPException:
    """503 ``QUEUE_FULL`` with ``Retry-After`` for a queue that other work fills right now."""
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={"code": ErrorCode.QUEUE_FULL.value, "message": str(error)},
        headers={"Retry-After": str(_QUEUE_FULL_RETRY_AFTER_S)},
    )


def upstream_unavailable_exception(error: UpstreamUnavailableError, model: str) -> HTTPException:
    """503 for a request its upstream did not serve, with the upstream's clamped ``Retry-After``.

    A model that is not ready upstream answers ``MODEL_LOADING``; a busy or
    unreachable upstream answers ``QUEUE_FULL``. The SDKs retry both. The
    message is fixed text: nothing the upstream sent reaches the caller.
    """
    if error.kind == "not_ready":
        code = ErrorCode.MODEL_LOADING
        message = f"Model '{model}' is loading on its upstream, please retry"
    else:
        code = ErrorCode.QUEUE_FULL
        message = f"The upstream serving model '{model}' is {error.kind}, please retry"
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={"code": code.value, "message": message},
        headers={
            "Retry-After": str(error.retry_after_s),
            SERVED_BY_HEADER: "remote",
            UPSTREAM_HEADER: error.upstream,
        },
    )


def _get_server_version() -> str:
    try:
        return pkg_version("sie-server")
    except PackageNotFoundError:
        return "unknown"


_SERVER_VERSION = _get_server_version()

_sdk_version_warned: set[str] = set()

_MIN_VERSION_PARTS = 2  # major.minor required for skew check


def check_sdk_version(http_request: Request) -> None:
    sdk_version = http_request.headers.get(SDK_VERSION_HEADER)
    if not sdk_version:
        return
    try:
        sdk_parts = sdk_version.split(".")
        server_parts = _SERVER_VERSION.split(".")
        if len(sdk_parts) < _MIN_VERSION_PARTS or len(server_parts) < _MIN_VERSION_PARTS:
            return
        sdk_major, sdk_minor = int(sdk_parts[0]), int(sdk_parts[1])
        server_major, server_minor = int(server_parts[0]), int(server_parts[1])
        key = f"{sdk_major}.{sdk_minor}"
        if key in _sdk_version_warned:
            return
        if sdk_major != server_major or abs(sdk_minor - server_minor) > 1:
            logger.warning(
                "SDK version skew: client sent %s, server is %s",
                sdk_version,
                _SERVER_VERSION,
            )
            _sdk_version_warned.add(key)
    except (ValueError, IndexError):
        pass


class ContentNegotiator:
    """Handles HTTP content negotiation for msgpack/JSON."""

    @staticmethod
    def wants_msgpack(accept: str | None) -> bool:
        """Check if client prefers msgpack based on Accept header.

        Default to msgpack if no preference is specified.
        """
        if not accept:
            return True  # Default to msgpack

        # Parse Accept header and check preferences
        accept_lower = accept.lower()
        if MSGPACK_CONTENT_TYPE in accept_lower:
            return True
        if "application/x-msgpack" in accept_lower:
            return True
        return JSON_CONTENT_TYPE not in accept_lower

    @staticmethod
    def is_msgpack_request(content_type: str | None) -> bool:
        """Check if request body is msgpack based on Content-Type header."""
        if not content_type:
            return False
        content_type_lower = content_type.lower()
        return MSGPACK_CONTENT_TYPE in content_type_lower or "application/x-msgpack" in content_type_lower


def payload_too_large(message: str) -> HTTPException:
    """413 with the server's standard error detail."""
    return HTTPException(
        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
        detail={"code": ErrorCode.INPUT_TOO_LONG.value, "message": message},
    )


async def read_bounded_request_body(request: Request, limit: int) -> bytes:
    """Read an ASGI request without aggregating more than ``limit`` bytes.

    A declared ``Content-Length`` above the limit is refused before the first
    byte is read; a chunked or misdeclared body is refused the moment the
    aggregate would cross it.
    """
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_length = int(content_length)
        except ValueError:
            declared_length = -1
        if declared_length > limit:
            raise payload_too_large(f"request body exceeds the limit of {limit} bytes")

    body = bytearray()
    async for chunk in request.stream():
        if len(chunk) > limit - len(body):
            raise payload_too_large(f"request body exceeds the limit of {limit} bytes")
        body.extend(chunk)
    return bytes(body)


class RequestParser:
    """Parses and validates HTTP request bodies via msgspec."""

    @staticmethod
    async def parse(http_request: Request, type: type[T]) -> T:
        """Parse the request body into a typed msgspec Struct.

        Supports both msgpack (default) and JSON (fallback) based on
        Content-Type header.

        Args:
            http_request: FastAPI Request object.
            type: The msgspec.Struct type to parse into.

        Returns:
            Parsed and validated request as a typed Struct instance.

        Raises:
            HTTPException: 400 if parsing or validation fails.
        """
        check_sdk_version(http_request)
        content_type = http_request.headers.get("content-type")
        body = await read_bounded_request_body(http_request, MAX_REQUEST_BODY_BYTES)

        try:
            if ContentNegotiator.is_msgpack_request(content_type):
                return msgspec.msgpack.decode(body, type=type)
            return msgspec.json.decode(body, type=type)
        except (msgspec.ValidationError, msgspec.DecodeError) as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": ErrorCode.INVALID_INPUT.value,
                    "message": str(e),
                },
            ) from e
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": ErrorCode.INVALID_INPUT.value,
                    "message": f"Failed to parse request body: {e}",
                },
            ) from e


def openai_error_response(exc: HTTPException) -> JSONResponse:
    """Re-emit an ``HTTPException`` as a top-level OpenAI error envelope.

    FastAPI serializes ``HTTPException.detail`` under a ``{"detail": ...}``
    wrapper, which OpenAI clients cannot parse. The direct OpenAI-compat
    surfaces catch the exception and return a top-level
    ``{"error": {"message", "type", "param", "code"}}`` object instead — the
    shape ``/v1/completions`` and ``/v1/audio/transcriptions`` already emit.

    Status code, headers, error codes, and messages are preserved verbatim;
    auxiliary detail fields (e.g. ``error_class``/``permanent``/``attempts``
    on ``MODEL_LOAD_FAILED``) are carried inside the error
    object so SDK short-circuits keep working.
    """
    detail = exc.detail
    param: str | None = None
    error_type: Any = None
    extras: dict[str, Any] = {}
    if isinstance(detail, dict):
        nested = detail.get("error")
        source: dict[str, Any] = nested if isinstance(nested, dict) else detail
        message = str(source.get("message", "request failed"))
        code = str(source.get("code", "invalid_request"))
        raw_param = source.get("param")
        param = raw_param if isinstance(raw_param, str) else None
        error_type = source.get("type")
        extras = {key: value for key, value in source.items() if key not in {"message", "type", "param", "code"}}
    else:
        message = str(detail)
        code = "invalid_request"
    if not isinstance(error_type, str):
        error_type = openai_type_for_status(exc.status_code)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"message": message, "type": error_type, "param": param, "code": code, **extras}},
        headers=dict(exc.headers) if exc.headers is not None else None,
    )


class ModelStateChecker:
    """Validates model state before inference."""

    def __init__(self, registry: "ModelRegistry", model: str, span: "Span") -> None:
        """Initialize checker.

        Args:
            registry: ModelRegistry instance.
            model: Model name to check.
            span: OpenTelemetry span for error attributes.
        """
        self.registry = registry
        self.model = model
        self.span = span

    def check_exists(self) -> None:
        """Check if model exists in registry.

        Raises:
            HTTPException: 404 if model not found.
        """
        if not self.registry.has_model(self.model):
            self.span.set_attribute("error", "model_not_found")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "code": ErrorCode.MODEL_NOT_FOUND.value,
                    "message": model_not_found_message(self.model, self.registry.model_names),
                },
            )

    def check_not_unloading(self) -> None:
        """Check if model is being unloaded.

        Raises:
            HTTPException: 503 if model is unloading.
        """
        if self.registry.is_unloading(self.model):
            self.span.set_attribute("error", "model_unloading")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": ErrorCode.MODEL_NOT_LOADED.value,
                    "message": f"Model '{self.model}' is unloading",
                },
            )

    def check_not_loading(self) -> None:
        """Check if model is currently loading.

        Raises:
            HTTPException: 503 with Retry-After if model is loading.
        """
        if self.registry.is_loading(self.model):
            self.span.set_attribute("error", "model_loading")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": ErrorCode.MODEL_LOADING.value,
                    "message": f"Model '{self.model}' is loading, please retry",
                },
                headers={"Retry-After": "5"},
            )

    def check_not_failed(self) -> None:
        """Check whether the model has a recorded terminal load failure.

        When the registry has a sticky :class:`LoadFailure` still in
        cooldown, return ``502 MODEL_LOAD_FAILED`` with **no**
        ``Retry-After`` header. The SDK uses the absence of
        ``Retry-After`` (combined with the dedicated error code) to
        bypass its 5-minute ``MODEL_LOADING`` retry budget and surface
        a :class:`ModelLoadFailedError` to the caller immediately.

        This is the symptom-side fix for terminal model-load failures: previously a
        gated/dep-missing model would loop the SDK for 5 minutes; now
        the server tells the SDK "don't bother" the first time it asks.

        Raises:
            HTTPException: 502 ``MODEL_LOAD_FAILED`` if registry holds a
                non-expired failure record.
        """
        if not self.registry.is_failed(self.model):
            return
        failure = self.registry.get_failure(self.model)
        # Defensive: ``is_failed`` is True implies a record exists, but a
        # concurrent ``clear_failure`` could have raced us to the dict.
        if failure is None:  # pragma: no cover — narrow race window
            return
        self.span.set_attribute("error", "model_load_failed")
        self.span.set_attribute("model_load_error_class", failure.error_class.value)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "code": ErrorCode.MODEL_LOAD_FAILED.value,
                "message": (
                    f"Model '{self.model}' failed to load "
                    f"({failure.error_class.value}, attempts={failure.attempts}): {failure.message}"
                ),
                "error_class": failure.error_class.value,
                "attempts": failure.attempts,
                "permanent": failure.is_permanent,
            },
            # Intentionally no Retry-After header — the SDK uses its
            # absence to short-circuit the MODEL_LOADING retry budget.
        )

    async def ensure_loaded(self, device: str) -> None:
        """Start loading model if not loaded, raise 503 to retry.

        Args:
            device: Device to load model on (cpu, cuda, mps).

        Raises:
            HTTPException: 502 ``MODEL_LOAD_FAILED`` (non-retryable) if a
                terminal failure is already recorded; otherwise 503
                ``MODEL_LOADING`` with ``Retry-After`` so the SDK retries.
        """
        if self.registry.is_loaded(self.model):
            return

        # Short-circuit recorded terminal failures BEFORE kicking off
        # another doomed background load. Without this guard, every
        # request would retrigger ``start_load_async`` and the SDK
        # would burn its 5-minute MODEL_LOADING budget on a known-bad
        # configuration.
        self.check_not_failed()

        logger.info("Starting background load for model %s on device %s", self.model, device)
        await self.registry.start_load_async(self.model, device=device)

        # ``start_load_async`` is a no-op when a failure was recorded
        # mid-flight (race between ``check_not_failed`` and this call).
        # Re-check and surface the terminal error rather than telling
        # the SDK to retry.
        self.check_not_failed()

        # Race window: a *concurrent* request could have driven the load
        # to completion between the initial ``is_loaded`` check above
        # and this point. In that case we should return success to the
        # caller (no need to make them retry on a 503) — the model is
        # already serving.
        if self.registry.is_loaded(self.model):
            return

        self.span.set_attribute("error", "model_loading")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": ErrorCode.MODEL_LOADING.value,
                "message": f"Model '{self.model}' is loading, please retry",
            },
            headers={"Retry-After": "5"},
        )

    async def ensure_lora_loaded(self, lora: str, request_options: dict[str, Any] | None) -> None:
        """Start loading a LoRA adapter if needed, raise 503 to retry.

        The error text names ``lora`` only when the caller's own options carry
        that value. Otherwise ``lora`` is the selected profile's declared
        source, and the text names the profile instead.

        Args:
            lora: LoRA id selected by the resolved profile or request options.
            request_options: The caller's own request options, before the profile's are merged in.

        Raises:
            HTTPException: 503 ``LORA_LOADING`` with ``Retry-After`` while the
                adapter loads or while a failed load waits for its backoff,
                500 if it failed to load, 400 if the model cannot load a LoRA
                at runtime, does not declare ``lora``, or its load failed for a
                reason a retry does not fix.
        """
        subject = lora_subject(lora, request_options)
        try:
            is_ready, is_loading = await self.registry.ensure_lora_loaded_async(self.model, lora)
            if is_loading:
                failed = self.registry.lora_load_failed(self.model, lora)
                self.span.set_attribute("error", "lora_load_failed" if failed else "lora_loading")
                state = "failed to load and will be retried" if failed else "is loading"
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={
                        "code": ErrorCode.LORA_LOADING.value,
                        "message": f"{subject} {state} for model '{self.model}', please retry",
                    },
                    headers={"Retry-After": str(self.registry.lora_retry_after_s(self.model, lora))},
                )
            if not is_ready:
                self.span.set_attribute("error", "lora_load_failed")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail={
                        "code": ErrorCode.INFERENCE_ERROR.value,
                        "message": f"{subject} failed to load for model '{self.model}'",
                    },
                )
        except ValueError as e:
            broken = isinstance(e, LoraLoadFailedError)
            self.span.set_attribute("error", "lora_load_failed" if broken else "lora_not_supported")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": ErrorCode.INVALID_INPUT.value,
                    "message": e.describe(request_options) if isinstance(e, LoraLoadFailedError) else str(e),
                },
            ) from e

    async def validate_ready(self, device: str) -> None:
        """Run all state checks to ensure model is ready for inference.

        Checks in order: exists, not unloading, not failed, not loading,
        ensure loaded. ``check_not_failed`` runs before ``check_not_loading``
        so a recorded terminal failure short-circuits the SDK's retry
        loop even if a stale ``_loading`` flag races with it.

        Args:
            device: Device to load model on if needed.

        Raises:
            HTTPException: Various status codes based on model state.
        """
        self.check_exists()
        self.check_not_unloading()
        self.check_not_failed()
        self.check_not_loading()
        await self.ensure_loaded(device)


class InferenceErrorHandler:
    """Handles common inference errors and converts to HTTP responses."""

    def __init__(
        self,
        model: str,
        endpoint: str,
        span: "Span",
        oom_retry_after_s: int = _OOM_DEFAULT_RETRY_AFTER_S,
        profile: str = "default",
        item_count: int = 1,
    ) -> None:
        """Initialize handler.

        Args:
            model: Model name for metrics.
            endpoint: Endpoint name for metrics (encode, score, extract).
            span: OpenTelemetry span for error attributes.
            oom_retry_after_s: Value for the ``Retry-After`` header on
                ``RESOURCE_EXHAUSTED`` (503) responses. Defaults to the
                module constant; route handlers pass
                ``registry.engine_config.oom_recovery.retry_after_s`` so
                operators can tune it per cluster.
        """
        self.model = model
        self.endpoint = endpoint
        self.span = span
        self.oom_retry_after_s = oom_retry_after_s
        self.profile = profile
        self.item_count = item_count
        self._started_at = time.perf_counter() if worker_telemetry_enabled() else None

    def _record_completion(self, outcome: str) -> None:
        """Emit the one semantic engine-completion event for an error path."""
        started_at = self._started_at
        if started_at is None:
            return
        worker_telemetry().item_completed(
            operation=self.endpoint,
            outcome=outcome,
            model=self.model,
            profile=self.profile,
            duration_s=time.perf_counter() - started_at,
            item_count=self.item_count,
        )

    def handle_queue_full(self, error: QueueFullError) -> HTTPException:
        """Handle queue full backpressure error.

        Two distinct situations arrive here (usability sweep — the old
        mapping returned ``503 MODEL_NOT_LOADED`` for both, which was
        wrong on every axis: the model *is* loaded, and a request larger
        than the queue's total capacity can never succeed no matter how
        often it is retried):

        - The request's own item count exceeds the queue capacity limit
          (``error.requested > error.limit``): a permanent client error →
          ``400 INVALID_INPUT`` naming the per-request limit.
        - Genuine transient pressure (queue occupied by other work) →
          ``503 QUEUE_FULL`` with a ``Retry-After`` header so clients
          back off briefly and retry.

        Args:
            error: QueueFullError from worker.

        Returns:
            HTTPException with 400 (oversized request) or 503 (transient).
        """
        if error.requested is not None and error.limit is not None and error.requested > error.limit:
            self.span.set_attribute("error", "invalid_input")
            self._record_completion("error")
            return HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": ErrorCode.INVALID_INPUT.value,
                    "message": (
                        f"Request has {error.requested} items but the queue accepts at most "
                        f"{error.limit} items per request for model '{self.model}'; "
                        f"split the request into batches of {error.limit} or fewer"
                    ),
                },
            )
        self.span.set_attribute("error", "queue_full")
        self._record_completion("retry")
        return queue_full_exception(error)

    def handle_value_error(self, error: ValueError, request_options: dict[str, Any] | None = None) -> HTTPException:
        """Handle invalid input errors.

        Args:
            error: ValueError from adapter/worker.
            request_options: The caller's own options, which decide whether a
                failed LoRA is named.

        Returns:
            HTTPException with 400 status.
        """
        self.span.set_attribute("error", "invalid_input")
        self._record_completion("error")
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": ErrorCode.INVALID_INPUT.value,
                "message": error.describe(request_options) if isinstance(error, LoraLoadFailedError) else str(error),
            },
        )

    def handle_input_too_long(self, error: InputTooLongError) -> HTTPException:
        self.span.set_attribute("error", "input_too_long")
        self._record_completion("error")
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": ErrorCode.INPUT_TOO_LONG.value,
                "message": str(error),
            },
        )

    def handle_inference_error(self, error: Exception, operation: str = "Inference") -> HTTPException:
        """Handle generic inference errors.

        OOM errors are mapped to 503 ``RESOURCE_EXHAUSTED`` with a
        ``Retry-After`` header so the SDK can auto-retry. A request the
        worker drained on eviction never ran at all, so it maps to the
        existing retryable 503 ``MODEL_LOADING`` shape. A request a remote
        profile's upstream did not serve maps to a retryable 503 through
        :func:`upstream_unavailable_exception`. Everything else keeps the
        legacy 500 ``INFERENCE_ERROR`` mapping.

        Args:
            error: Exception from inference.
            operation: Operation name for error message (Inference, Extraction, Scoring).

        Returns:
            HTTPException with 503 (OOM, drained) or 500 (other).
        """
        # A drained request was evicted out of the queue before inference
        # started. Reuse ``MODEL_LOADING`` rather than minting a new code:
        # the SDK and the gateway already treat it as retryable, and the
        # client's retry will re-trigger exactly the load that code names.
        if isinstance(error, WorkerDrainedError):
            logger.info(
                "%s request drained on eviction for model %s, returning 503 MODEL_LOADING: %s",
                operation,
                self.model,
                error,
            )
            self.span.set_attribute("error", "model_loading")
            self._record_completion("retry")
            return HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": ErrorCode.MODEL_LOADING.value,
                    "message": f"Model '{self.model}' was evicted before this request ran, please retry",
                },
                headers={"Retry-After": str(WORKER_DRAINED_RETRY_AFTER_S)},
            )

        if isinstance(error, LoraNotReadyError):
            logger.info("%s for model %s found its LoRA not loaded: %s", operation, self.model, error)
            self.span.set_attribute("error", "lora_loading")
            self._record_completion("retry")
            return HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"code": ErrorCode.LORA_LOADING.value, "message": str(error)},
                headers={"Retry-After": str(error.retry_after_s)},
            )

        if isinstance(error, UpstreamUnavailableError):
            logger.warning("%s for model %s was not served by its upstream: %s", operation, self.model, error)
            self.span.set_attribute("error", f"upstream_{error.kind}")
            self._record_completion("retry")
            return upstream_unavailable_exception(error, self.model)

        # Recognise both the worker's ``ResourceExhaustedError`` (recovery
        # exhausted) and any OOM that escaped without recovery (recovery
        # disabled or a code path the executor doesn't wrap). Both deserve
        # the same 503 treatment.
        if is_oom_error(error):
            logger.warning(
                "%s OOM for model %s, returning 503 RESOURCE_EXHAUSTED: %s",
                operation,
                self.model,
                error,
            )
            self.span.set_attribute("error", "resource_exhausted")
            self._record_completion("retry")
            return HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": ErrorCode.RESOURCE_EXHAUSTED.value,
                    "message": f"{operation} temporarily unavailable due to resource pressure: {error}",
                },
                headers={"Retry-After": str(self.oom_retry_after_s)},
            )

        logger.exception("%s error for model %s", operation, self.model)
        self.span.set_attribute("error", "inference_error")
        self._record_completion("error")
        return HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": ErrorCode.INFERENCE_ERROR.value,
                "message": f"internal error during {operation.lower()}",
            },
        )


def ensure_finite_scores(scores: list[float], model: str) -> None:
    """Fail closed when a model produces non-finite (NaN/inf) scores.

    A cross-encoder that emits ``NaN``/``inf`` scores (observed on
    ``cross-encoder/ms-marco-MiniLM-L-6-v2`` on CPU) corrupts the response on
    BOTH content types: the JSON path crashes ``json.dumps`` ("Out of range
    float values are not JSON compliant: nan") into a bare 500 with no error
    envelope, while the msgpack path returns HTTP 200 with the ``NaN`` ranked
    as if it were a real score — silent corruption for any msgpack client.

    Detect the non-finite output before serialization and raise a typed,
    enveloped ``500 INFERENCE_ERROR`` that names the model, so ``/v1/score``
    and ``/v1/rerank`` fail closed identically on JSON and msgpack. The 500 /
    ``INFERENCE_ERROR`` mapping matches the repo precedent for a model that
    produces invalid output (the generation terminal-error path). Applied at
    the shared ``list[float]`` seam both score paths pass through, so it covers
    every float-output reranker uniformly. (pass-2 audit A2)

    Raises:
        HTTPException: 500 ``INFERENCE_ERROR`` if any score is not finite.
    """
    if all(math.isfinite(score) for score in scores):
        return
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail={
            "code": ErrorCode.INFERENCE_ERROR.value,
            "message": f"Model '{model}' produced non-finite scores",
        },
    )


def validated_total(counts: list[int] | None, item_count: int) -> int | None:
    """Sum authoritative per-item counts, or ``None`` when they are unusable.

    A partition that is misaligned with the batch or holds non-``int`` entries
    is not a measurement, so it is dropped rather than mis-attributed — the same
    rule ``encode_pipeline._validated_counts`` applies upstream. ``0`` is a
    legitimate total and is returned as such; only ``None`` means "unknown".
    """
    if counts is None or len(counts) != item_count:
        return None
    if not all(isinstance(count, int) and not isinstance(count, bool) for count in counts):
        return None
    return sum(counts)


class ResponseBuilder:
    """Builds HTTP responses with common headers."""

    @staticmethod
    def build_headers(timing: RequestTiming | None = None) -> dict[str, str]:
        """Build response headers with trace ID and timing.

        Args:
            timing: Optional RequestTiming to include timing headers.

        Returns:
            Headers dict with X-Trace-ID and timing headers.
        """
        headers: dict[str, str] = {SERVER_VERSION_HEADER: _SERVER_VERSION}

        # Add trace ID
        trace_id = get_current_trace_id()
        if trace_id:
            headers["X-Trace-ID"] = trace_id

        # Add timing headers
        if timing is not None:
            timing.finish()
            timing_headers = timing.to_headers()
            headers.update(timing_headers)

        return headers

    @staticmethod
    def build_response(
        content: Any,
        accept: str | None,
        headers: dict[str, str],
        *,
        convert_for_json: bool = False,
    ) -> MsgPackResponse | JSONResponse:
        """Build response with content negotiation.

        Args:
            content: Response content (TypedDict or dict).
            accept: Accept header value.
            headers: Response headers.
            convert_for_json: If True, convert numpy arrays for JSON response.

        Returns:
            MsgPackResponse or JSONResponse based on Accept header.
        """
        if ContentNegotiator.wants_msgpack(accept):
            return MsgPackResponse(content=content, headers=headers)

        # JSON fallback
        if convert_for_json:
            content = _convert_for_json(dict(content))

        return JSONResponse(content=content, headers=headers)
