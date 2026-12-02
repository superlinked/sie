"""Asynchronous SIE Engine Client.

Provides an async Python client for the Search Inference Engine server.

Async variants for all client methods.

Example:
    >>> async with SIEAsyncClient("http://localhost:8080") as client:
    ...     result = await client.encode("BAAI/bge-m3", {"text": "Hello world"})
    ...     print(result["dense"].shape)
    (1024,)

    >>> # With defaults for all requests
    >>> async with SIEAsyncClient(
    ...     "http://gateway:8080",
    ...     gpu="l4",
    ...     options={"normalize": True},
    ... ) as client:
    ...     result = await client.encode("BAAI/bge-m3", {"text": "Hello"})  # uses l4

    >>> # With resource pool for isolated capacity
    >>> async with SIEAsyncClient(
    ...     "http://gateway:8080",
    ...     pool={"name": "eval-bench", "gpus": {"l4": 2}},
    ... ) as client:
    ...     result = await client.encode("BAAI/bge-m3", {"text": "Hello"}, gpu="eval-bench/l4")
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import time
import warnings
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from inspect import signature
from pathlib import Path
from typing import IO, Any, Literal, Self, cast, overload
from urllib.parse import quote, urlencode

import aiohttp
from aiohttp.http_exceptions import LineTooLong

from sie_sdk._msgpack import packb as pack_msgpack
from sie_sdk.audio import convert_item_audio
from sie_sdk.client._lora import (
    LORA_UNSET,
    UnsetLora,
    lora_selection,
    merge_lora_extra_body,
    merge_runtime_lora_options,
)
from sie_sdk.documents import convert_item_document
from sie_sdk.files import resolve_upload
from sie_sdk.images import ImageLike, convert_images_for_json, convert_item_images
from sie_sdk.jobs import (
    TERMINAL_JOB_STATES,
    MalformedChunkError,
    build_job_body,
    decode_chunk_bytes,
    job_chunks,
    require_connection_name,
    require_connection_schema_policy,
    require_connector_idempotency_key,
)
from sie_sdk.systemone import SYSTEM_ONE_OPTIONS, system_one_request, system_one_result
from sie_sdk.types import (
    Batch,
    BatchList,
    CapacityInfo,
    ChatCompletion,
    ChatCompletionChunk,
    ChatMessage,
    Connection,
    ConnectionCreated,
    ConnectionRevoked,
    CostEstimate,
    EncodeResult,
    ExtractResult,
    File,
    FileDeleted,
    FileList,
    GenerateChunk,
    GenerateGrammar,
    GenerateImage,
    GenerateResult,
    GenerationUsage,
    Item,
    JobResults,
    JobStatus,
    JobSubmitResult,
    ModelInfo,
    OutputType,
    PoolInfo,
    PoolSpec,
    Recommendation,
    RequestMetadata,
    ResponseInputItem,
    ResponseReasoning,
    ResponseResult,
    ResponseStreamEvent,
    ResponseTextConfig,
    ResponseTool,
    ResponseToolChoice,
    ScoreResult,
    StatusMessage,
    SystemOneResult,
    WorkerInfo,
    parse_credits_decimal,
)

from ._shared import (
    DEFAULT_LEASE_RENEWAL_INTERVAL_S,
    DEFAULT_PROVISION_TIMEOUT_S,
    ESTIMATE_PATH,
    HTTP_CLIENT_ERROR,
    HTTP_GATEWAY_TIMEOUT,
    HTTP_SERVICE_UNAVAILABLE,
    JOB_NOT_TERMINAL_ERROR_CODE,
    JOB_RESULT_NOT_FOUND_ERROR_CODE,
    JOB_RESULT_REF_MAX_REFRESHES,
    JSON_CONTENT_TYPE,
    LORA_LOADING_DEFAULT_DELAY_S,
    LORA_LOADING_ERROR_CODE,
    LORA_LOADING_MAX_RETRIES,
    MODAL_CONTINUATION_MAX_HOPS,
    MODEL_LOADING_DEFAULT_DELAY_S,
    MODEL_LOADING_ERROR_CODE,
    MSGPACK_CONTENT_TYPE,
    PROVISIONING_ERROR_CODE,
    RECOMMEND_PATH,
    REMOTE_HEADER,
    REQUEST_ID_HEADER,
    RESOURCE_EXHAUSTED_ERROR_CODE,
    RESOURCE_EXHAUSTED_MAX_RETRIES,
    SDK_VERSION_HEADER,
    SERVER_VERSION_HEADER,
    _coerce_token_count,
    admission_retry_delay,
    attach_gateway_timing,
    attach_request_metadata,
    attempt_timeout_cap,
    base_url_accepts_origin_credentials,
    build_chat_body,
    build_estimate_envelope,
    build_recommend_body,
    build_responses_body,
    cached_prompt_tokens_from_usage,
    check_version_skew,
    compute_oom_backoff,
    compute_retry_delay,
    convert_score_images_for_wire,
    copy_base_url_headers,
    get_error_code,
    get_error_param,
    get_retry_after,
    get_sdk_version,
    handle_error,
    is_transient_connect_error,
    modal_continuation_path,
    next_stream_retry_delay,
    parse_cost_estimate,
    parse_encode_results,
    parse_extract_results,
    parse_gpu_param,
    parse_request_metadata,
    parse_score_result,
    parse_terminal_json_object,
    parse_terminal_msgpack_object,
    provisioning_retry_delay,
    raise_if_estimate_unroutable,
    raise_if_input_too_long,
    raise_if_model_load_failed,
    read_timeout_message,
    reasoning_tokens_from_usage,
    request_matches_base_url_origin,
    resolve_api_key,
    resolve_base_url,
    resolve_timeouts,
    retry_after_or_default,
    settled_charge_from_usage,
    sse_chunk_error,
    sse_headers,
    valid_stream_request_id,
    validate_base_url,
    validate_batch_result_count,
    validate_encode_traceparent,
    validate_generate_grammar,
    validate_generate_request_body,
    websocket_matches_base_url_origin,
)
from ._sse import SSE_MAX_LINE_BYTES, SSECompletion, aiter_sse_payloads
from .errors import (
    JobFailedError,
    LoraLoadingError,
    ModelLoadingError,
    PoolError,
    ProvisioningError,
    RequestError,
    ResourceExhaustedError,
    ServerError,
    SIEConnectionError,
)

logger = logging.getLogger(__name__)


class _PoolCreationInFlight:
    def __init__(self, future: asyncio.Future[None]) -> None:
        self.future = future


_PoolTaskEntry = asyncio.Task[None] | _PoolCreationInFlight


def _complete_pool_creation(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


def _fail_pool_creation(future: asyncio.Future[None], exc: BaseException) -> None:
    if future.done():
        return
    if isinstance(exc, asyncio.CancelledError):
        future.cancel()
        return
    future.set_exception(exc)
    # The creating caller raises the same exception directly. If no concurrent
    # caller awaits the shared future, consume it here to avoid loop warnings.
    with contextlib.suppress(asyncio.CancelledError):
        future.exception()


# Failures before the request reached the server; retried under
# `wait_for_capacity=True` on every path. aiohttp raises
# `ConnectionTimeoutError` (3.10+) for connect-phase timeouts; older releases
# report them as the ambiguous `ServerTimeoutError`, which stays terminal.
_CONNECT_PHASE_ERRORS: tuple[type[BaseException], ...] = (
    aiohttp.ClientConnectorError,
    *(error for error in (getattr(aiohttp, "ConnectionTimeoutError", None),) if isinstance(error, type)),
)

# Mid-flight transport errors retried under `wait_for_capacity=True` on the
# idempotent encode/score/extract paths: the peer severed the connection
# before a complete response arrived (proxy idle timeout, rolling restart,
# ECONNRESET).
_RETRYABLE_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    aiohttp.ServerDisconnectedError,
    aiohttp.ClientPayloadError,
)

# Timeouts after the request may have reached the server: never retried.
# Call-site `except` order: `_CONNECT_PHASE_ERRORS` →
# `_RETRYABLE_TRANSPORT_ERRORS` → `_SENT_REQUEST_TIMEOUT_ERRORS` →
# `(ClientError, OSError)` (first-match routing requires most-specific first).
_SENT_REQUEST_TIMEOUT_ERRORS: tuple[type[BaseException], ...] = (
    TimeoutError,
    aiohttp.ServerTimeoutError,
)

_LEASE_RENEWAL_MAX_RETRIES = 5

# Per-task retry counts keyed by client id. Each update stores a new dict, so
# a task spawned from this context never shares counts with its parent.
_LAST_RETRY_COUNTS: contextvars.ContextVar[dict[int, int] | None] = contextvars.ContextVar(
    "sie_sdk_async_last_retry_counts", default=None
)


def _parse_generate_result_async(
    data: dict[str, Any],
    *,
    request: RequestMetadata | None = None,
) -> GenerateResult:
    """Build a :class:`GenerateResult` from the gateway's JSON envelope.

    ``model`` and ``text`` are required strings; missing or null values are
    surfaced as :class:`RequestError` so silent data loss does not look
    like an empty completion.
    """
    model = data.get("model")
    if not isinstance(model, str):
        msg = f"Generate response missing string 'model' field: got {type(model).__name__}"
        raise RequestError(msg, request=request)
    text = data.get("text")
    if not isinstance(text, str):
        msg = f"Generate response missing string 'text' field: got {type(text).__name__}"
        raise RequestError(msg, request=request)
    result: GenerateResult = {
        "model": model,
        "text": text,
    }
    finish = data.get("finish_reason")
    if isinstance(finish, str):
        result["finish_reason"] = finish  # type: ignore[typeddict-item]
    usage = data.get("usage")
    if isinstance(usage, dict):
        parsed_usage: GenerationUsage = {
            "prompt_tokens": _coerce_token_count(usage.get("prompt_tokens")),
            "completion_tokens": _coerce_token_count(usage.get("completion_tokens")),
            "total_tokens": _coerce_token_count(usage.get("total_tokens")),
        }
        images = usage.get("images")
        if isinstance(images, int) and not isinstance(images, bool) and 0 < images <= 2**32 - 1:
            parsed_usage["images"] = images
        cached = cached_prompt_tokens_from_usage(usage)
        if cached is not None:
            parsed_usage["prompt_tokens_details"] = {"cached_tokens": cached}
        reasoning = reasoning_tokens_from_usage(usage)
        if reasoning is not None:
            parsed_usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
        settled = settled_charge_from_usage(usage)
        if settled is not None:
            parsed_usage["credits_charged"], parsed_usage["rate_book_version"] = settled
            credits_decimal = parse_credits_decimal(usage.get("credits_charged_decimal"))
            if credits_decimal is not None:
                parsed_usage["credits_charged_decimal"] = credits_decimal
        result["usage"] = parsed_usage
    attempt_id = data.get("attempt_id")
    if isinstance(attempt_id, str):
        result["attempt_id"] = attempt_id
    ttft = data.get("ttft_ms")
    if isinstance(ttft, (int, float)):
        result["ttft_ms"] = float(ttft)
    tpot = data.get("tpot_ms")
    if isinstance(tpot, (int, float)):
        result["tpot_ms"] = float(tpot)
    return result


async def _handle_oom_retry(
    response: _AioResponse,
    *,
    start_time: float,
    oom_retries: int,
    max_oom_retries: int,
    timeout: float,  # noqa: ASYNC109 — provision_timeout_s budget, not a per-call timeout
    model: str,
) -> int:
    """Async sibling of sync ``_handle_oom_retry``.

    Sleeps through one ``RESOURCE_EXHAUSTED`` retry and returns the next
    ``oom_retries`` counter, or raises ``ResourceExhaustedError`` when the
    retry budget / ``provision_timeout_s`` budget is exhausted, *or* when
    the next backoff would consume the rest of the budget without
    leaving room for the retried request to run. The latter guard
    surfaces sustained OOM as ``ResourceExhaustedError`` rather than
    letting the outer loop's ``remaining <= 0`` branch raise
    ``ProvisioningError`` and mask the root cause.

    See ``sync._handle_oom_retry`` for full rationale.
    """
    elapsed = time.monotonic() - start_time
    if oom_retries >= max_oom_retries or elapsed >= timeout:
        msg = f"Server resource exhausted after {oom_retries} retry attempt(s) for model '{model}'"
        raise ResourceExhaustedError(
            msg,
            model=model,
            retries=oom_retries,
            param=get_error_param(response),
            request=parse_request_metadata(response.headers),
            retry_after=get_retry_after(response),
        )
    retry_after = get_retry_after(response)
    raw_delay = compute_oom_backoff(retry_after, oom_retries)
    remaining = timeout - elapsed
    if raw_delay >= remaining:
        logger.warning(
            "Server resource exhausted; remaining budget %.1fs < next backoff %.1fs (attempt %d/%d, elapsed: %.1fs, timeout: %.1fs)",
            remaining,
            raw_delay,
            oom_retries + 1,
            max_oom_retries,
            elapsed,
            timeout,
        )
        msg = f"Server resource exhausted after {oom_retries} retry attempt(s) for model '{model}'"
        raise ResourceExhaustedError(
            msg,
            model=model,
            retries=oom_retries,
            param=get_error_param(response),
            request=parse_request_metadata(response.headers),
            retry_after=get_retry_after(response),
        )
    delay = raw_delay
    # First retry surfaces at WARNING so a user with default log level
    # can see "the SDK is retrying you" — without this they may spend
    # hours debugging "slow inference" not realising auto-retry is in
    # flight. Subsequent retries stay at INFO to avoid log spam at scale.
    log_fn = logger.warning if oom_retries == 0 else logger.info
    log_fn(
        "Server resource exhausted, retrying in %.1fs (attempt %d/%d, elapsed: %.1fs, timeout: %.1fs)",
        delay,
        oom_retries + 1,
        max_oom_retries,
        elapsed,
        timeout,
    )
    await asyncio.sleep(delay)
    return oom_retries + 1


async def _aiter_text_lines(content: aiohttp.StreamReader) -> AsyncIterator[str]:
    """Decode an aiohttp byte ``StreamReader`` into newline-stripped text lines.

    aiohttp async-iterates ``content`` as byte chunks split on newline
    boundaries (each includes the trailing newline). We decode UTF-8 and strip
    the line ending so the SSE parser sees the same per-line shape as httpx's
    ``iter_lines``. A line longer than aiohttp accepts raises
    :class:`RequestError` instead of aiohttp's own error.
    """
    lines = aiter(content)
    while True:
        try:
            raw = await anext(lines)
        except StopAsyncIteration:
            return
        except (LineTooLong, ValueError) as e:
            msg = f"SSE event line exceeds the {SSE_MAX_LINE_BYTES}-byte limit"
            raise RequestError(msg) from e
        yield raw.decode("utf-8").rstrip("\r\n")


class _AioResponse:
    """Adapts an aiohttp response to the interface ``_shared.py`` helpers expect.

    The shared helpers (``handle_error``, ``get_retry_after``, ``get_error_code``)
    access ``.status_code``, ``.content``, ``.headers``, ``.text``, and ``.json()``
    which are synchronous on ``httpx.Response``.  This wrapper eagerly reads the
    body once and exposes the same synchronous API so the helpers work unchanged
    for both the sync (httpx) and async (aiohttp) clients.
    """

    __slots__ = ("_json_cache", "_text", "content", "headers", "status_code")

    def __init__(self, status: int, content: bytes, headers: Any) -> None:
        self.status_code = status
        self.content = content
        self.headers = headers
        self._text: str | None = None
        self._json_cache: Any = None

    @property
    def text(self) -> str:
        if self._text is None:
            self._text = self.content.decode("utf-8", errors="replace")
        return self._text

    def json(self) -> Any:
        if self._json_cache is None:
            self._json_cache = json.loads(self.content)
        return self._json_cache


class SIEAsyncClient:
    """Async client for the Search Inference Engine.

    Async variants for all client methods.

    Args:
        base_url: Base URL of the SIE server (e.g., "http://localhost:8080").
            When omitted, the ``SIE_BASE_URL`` environment variable is used;
            without it, SIE Serverless (``https://api.superlinked.com``) is
            used when an API key is available (``api_key`` or ``SIE_API_KEY``).
            With neither a base URL nor a key, construction raises ``ValueError``.
        timeout_s: One per-attempt limit in seconds for both connecting and
            waiting for response data. Sets ``connect_timeout_s`` and
            ``read_timeout_s`` together; either of those overrides it.
        api_key: Optional API key for authentication (sent as Bearer token).
            When omitted, the ``SIE_API_KEY`` environment variable is used only if
            ``base_url`` has the same origin as ``SIE_BASE_URL`` (including when
            ``base_url`` itself comes from ``SIE_BASE_URL``), or the SIE
            Serverless origin while ``SIE_BASE_URL`` is unset; with a
            ``control_plane_url`` on another origin the key must be passed
            explicitly. Pass ``""`` to send no credential.
        gpu: GPU type for requests (e.g., "l4", "a100-80gb"). Can be overridden per-call.
        options: Options dict for requests. Merged with per-call options (per-call wins).
        pool: Resource pool spec for isolated capacity. Created lazily on first request.
            Format: {"name": "pool-name", "gpus": {"l4": 2, "a100-40gb": 1}}.
        base_url_headers: Optional additional headers for the configured gateway
            origin. Values are copied at construction and never forwarded to a
            control-plane URL, external payload-store reference, or redirect
            target. Same-origin capability refs receive only these edge headers.
        connect_timeout_s: Seconds allowed to establish a connection (default:
            10). A connection that cannot be established is retried under
            ``wait_for_capacity``.
        read_timeout_s: Seconds to wait for response data once a request is
            sent (default: 150, longer than the gateway's default 120 s
            request deadline). A read timeout is never retried, because the
            server may still be processing the request.
        remote: ``"forbid"`` sends ``X-SIE-Remote: forbid`` with every request, so
            no request is served through a remote upstream. A model served
            locally answers from local capacity, including ``503 MODEL_LOADING``
            while it loads, and a model served only remotely answers ``400``.
            ``None`` (default) leaves the choice to the model's routing policy.
            The setting applies to every call made with this client.

    Example:
        >>> async with SIEAsyncClient("http://localhost:8080") as client:
        ...     result = await client.encode("BAAI/bge-m3", {"text": "Hello world"})
        ...     print(result["dense"].shape)
        (1024,)

        >>> # With defaults for all requests
        >>> async with SIEAsyncClient(
        ...     "http://gateway:8080",
        ...     gpu="l4",
        ...     options={"normalize": True},
        ... ) as client:
        ...     result = await client.encode("BAAI/bge-m3", {"text": "Hello"})  # uses l4

        >>> # With resource pool for isolated capacity
        >>> async with SIEAsyncClient(
        ...     "http://gateway:8080",
        ...     pool={"name": "eval-bench", "gpus": {"l4": 2}},
        ... ) as client:
        ...     result = await client.encode("BAAI/bge-m3", {"text": "Hello"}, gpu="eval-bench/l4")
    """

    _version_warning_logged = False

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_s: float | None = None,
        api_key: str | None = None,
        gpu: str | None = None,
        options: dict[str, Any] | None = None,
        pool: PoolSpec | None = None,
        max_connections: int | None = None,
        max_concurrency: int | None = None,
        control_plane_url: str | None = None,
        org: str | None = None,
        base_url_headers: Mapping[str, str] | None = None,
        connect_timeout_s: float | None = None,
        read_timeout_s: float | None = None,
        remote: Literal["forbid"] | None = None,
    ) -> None:
        base_url = resolve_base_url(base_url, api_key)
        api_key = resolve_api_key(api_key, base_url, control_plane_url)
        # Normalize base_url (remove trailing slash)
        validate_base_url(base_url)
        self._base_url = base_url.rstrip("/")
        self._base_url_headers = copy_base_url_headers(base_url_headers)
        if self._base_url_headers and not base_url_accepts_origin_credentials(self._base_url):
            msg = "base_url_headers require an absolute https base_url without embedded credentials"
            raise ValueError(msg)
        self._connect_timeout, self._timeout = resolve_timeouts(timeout_s, connect_timeout_s, read_timeout_s)
        self._default_gpu = gpu
        self._default_options = options
        self._api_key = api_key
        # Control-plane base URL + org for the connections namespace (connector
        # auth lives on the control plane, not the keyed gateway).
        self._control_plane_url = control_plane_url.rstrip("/") if control_plane_url else None
        self._org = org

        # Multi-pool state: track in-flight creations and lease renewal tasks
        self._pools: dict[str, _PoolTaskEntry] = {}
        self._pools_lock = asyncio.Lock()

        # Legacy pool state (DEPRECATED - for backward compatibility)
        self._pool_spec = pool
        self._pool_created = False
        self._pool_lock = asyncio.Lock()
        self._lease_renewal_task: asyncio.Task[None] | None = None

        # Validate pool spec (legacy)
        if pool is not None and "name" not in pool:
            msg = "Pool spec must have 'name' key"
            raise ValueError(msg)

        # Build headers
        headers = {
            "Content-Type": MSGPACK_CONTENT_TYPE,
            "Accept": MSGPACK_CONTENT_TYPE,
            SDK_VERSION_HEADER: get_sdk_version(),
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if remote is not None:
            if remote != "forbid":
                msg = "remote must be 'forbid' or None"
                raise ValueError(msg)
            headers[REMOTE_HEADER] = remote

        self._headers = headers.copy()

        self._max_connections = max_connections or 100
        self._semaphore: asyncio.Semaphore | None = (
            asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None
        )
        self._session: aiohttp.ClientSession | None = None
        self._closed = False

        # First-class batch + connector surface.
        self.jobs = _AsyncJobs(self)
        self.connections = _AsyncConnections(self)
        # OpenAI-compatible Files + Batches surface — a
        # `base_url` swap makes an `openai` batch caller work unchanged.
        self.files = _AsyncFiles(self)
        self.batches = _AsyncBatches(self)

    def _ensure_session(self) -> aiohttp.ClientSession:
        """Lazily create the aiohttp session on first use (requires a running loop)."""
        if self._session is None:
            connector = aiohttp.TCPConnector(
                limit=self._max_connections,
                limit_per_host=self._max_connections,
                keepalive_timeout=90,
                enable_cleanup_closed=True,
            )
            self._session = aiohttp.ClientSession(
                base_url=self._base_url,
                connector=connector,
                timeout=aiohttp.ClientTimeout(total=self._timeout, sock_connect=self._connect_timeout),
                headers=self._headers,
            )
        return self._session

    def __del__(self) -> None:
        """Warn if the client was not closed explicitly."""
        if not getattr(self, "_closed", True):
            warnings.warn(
                f"Unclosed {self.__class__.__name__}. Call 'await client.close()' "
                "or use 'async with' to avoid resource leaks.",
                ResourceWarning,
                stacklevel=1,
            )

    @property
    def base_url(self) -> str:
        """Return the base URL of the SIE server."""
        return self._base_url

    @property
    def last_retry_count(self) -> int:
        """Return SDK retries performed by the latest call awaited in this task.

        Tracked per asyncio context, the async counterpart of the sync
        client's per-thread value: a call run as a separate task (for example
        through ``asyncio.gather``) records its count in that task only.
        """
        counts = _LAST_RETRY_COUNTS.get()
        return counts.get(id(self), 0) if counts else 0

    def _set_retry_count(self, value: int) -> None:
        counts = dict(_LAST_RETRY_COUNTS.get() or {})
        counts[id(self)] = value
        _LAST_RETRY_COUNTS.set(counts)

    def _reset_retry_count(self) -> None:
        self._set_retry_count(0)

    def _record_retry(self) -> None:
        self._set_retry_count(self.last_retry_count + 1)

    def _attempt_timeout(self, remaining: float, read_timeout_s: float | None = None) -> aiohttp.ClientTimeout:
        """Timeouts for one attempt, capped by the remaining provision budget.

        An explicit per-call ``read_timeout_s`` is honoured as given. See
        :func:`attempt_timeout_cap` for the final attempt.
        """
        cap = attempt_timeout_cap(remaining)
        read = read_timeout_s if read_timeout_s is not None else min(self._timeout, cap)
        return aiohttp.ClientTimeout(
            total=max(remaining, read),
            connect=read,
            sock_connect=min(self._connect_timeout, cap),
            sock_read=read,
        )

    # ------------------------------------------------------------------
    # Low-level HTTP helpers (thin wrappers around aiohttp)
    # ------------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def _throttle(self) -> AsyncIterator[None]:
        """Acquire the concurrency semaphore if configured, else no-op."""
        if self._semaphore is not None:
            async with self._semaphore:
                yield
        else:
            yield

    async def _post(
        self,
        url: str,
        *,
        data: bytes | None = None,
        json_data: Any = None,
        headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
        include_base_url_headers: bool = True,
        client_timeout: aiohttp.ClientTimeout | None = None,
        traceparent: str | None = None,
    ) -> _AioResponse:
        kw: dict[str, Any] = {}
        if data is not None:
            kw["data"] = data
        if json_data is not None:
            kw["json"] = json_data
        request_headers = self._headers_for_request(
            url, headers, include_base_url_headers=include_base_url_headers, traceparent=traceparent
        )
        if request_headers:
            kw["headers"] = request_headers
        if client_timeout is not None:
            kw["timeout"] = client_timeout
        elif timeout_s is not None:
            kw["timeout"] = aiohttp.ClientTimeout(total=timeout_s)
        kw["allow_redirects"] = False
        async with self._throttle(), self._ensure_session().post(url, **kw) as resp:
            body = await resp.read()
            return _AioResponse(resp.status, body, resp.headers)

    async def _get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        include_base_url_headers: bool = True,
    ) -> _AioResponse:
        kw: dict[str, Any] = {}
        request_headers = self._headers_for_request(url, headers, include_base_url_headers=include_base_url_headers)
        if request_headers:
            kw["headers"] = request_headers
        kw["allow_redirects"] = False
        async with self._throttle(), self._ensure_session().get(url, **kw) as resp:
            body = await resp.read()
            return _AioResponse(resp.status, body, resp.headers)

    async def _delete(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        include_base_url_headers: bool = True,
    ) -> _AioResponse:
        kw: dict[str, Any] = {}
        request_headers = self._headers_for_request(url, headers, include_base_url_headers=include_base_url_headers)
        if request_headers:
            kw["headers"] = request_headers
        kw["allow_redirects"] = False
        async with self._throttle(), self._ensure_session().delete(url, **kw) as resp:
            body = await resp.read()
            return _AioResponse(resp.status, body, resp.headers)

    def _headers_for_request(
        self,
        url: str,
        headers: Mapping[str, str] | None,
        *,
        include_base_url_headers: bool = True,
        traceparent: str | None = None,
    ) -> dict[str, str]:
        """Build detached request headers with exact-origin edge credentials."""
        merged = dict(headers or {})
        if include_base_url_headers and self._base_url_headers and request_matches_base_url_origin(self._base_url, url):
            merged.update(self._base_url_headers)
        if (
            traceparent is not None
            and include_base_url_headers
            and request_matches_base_url_origin(self._base_url, url)
        ):
            merged = {
                name: value for name, value in merged.items() if name.lower() not in {"traceparent", "tracestate"}
            }
            merged["traceparent"] = traceparent
        return merged

    def _check_server_version(self, response: _AioResponse) -> None:
        if SIEAsyncClient._version_warning_logged:
            return
        server_version = response.headers.get(SERVER_VERSION_HEADER)
        if not server_version:
            return
        sdk_version = self._headers.get(SDK_VERSION_HEADER, "unknown")
        warning = check_version_skew(sdk_version, server_version)
        if warning:
            logger.warning(warning)
            SIEAsyncClient._version_warning_logged = True

    async def _follow_modal_continuations(
        self,
        response: _AioResponse,
        *,
        start_time: float,
        budget_s: float,
        accept: str = JSON_CONTENT_TYPE,
        traceparent: str | None = None,
    ) -> _AioResponse:
        """Consume bounded same-origin Modal 303 result URLs without replaying POST."""
        for _ in range(MODAL_CONTINUATION_MAX_HOPS):
            path = modal_continuation_path(self._base_url, response)
            if path is None:
                return response
            remaining = budget_s - (time.monotonic() - start_time)
            if remaining <= 0:
                msg = f"Provision timeout ({budget_s:.1f}s) exceeded while awaiting request result"
                raise ProvisioningError(msg)
            try:
                async with (
                    self._throttle(),
                    self._ensure_session().get(
                        path,
                        headers=self._headers_for_request(path, {"Accept": accept}, traceparent=traceparent),
                        timeout=self._attempt_timeout(remaining),
                        allow_redirects=False,
                    ) as raw,
                ):
                    content = await raw.read()
                    response = _AioResponse(raw.status, content, raw.headers)
            except (aiohttp.ClientError, OSError) as exc:
                msg = f"Failed to retrieve the in-flight generation result: {type(exc).__name__}"
                raise SIEConnectionError(msg) from exc
        if modal_continuation_path(self._base_url, response) is not None:
            msg = f"Provisioning result remained in flight after {MODAL_CONTINUATION_MAX_HOPS} continuation hops"
            raise ProvisioningError(msg)
        return response

    def _resolve_gpu(self, gpu: str | None) -> str | None:
        """Resolve GPU, using default if not specified."""
        return gpu if gpu is not None else self._default_gpu

    def _resolve_options(self, options: dict[str, Any] | None) -> dict[str, Any] | None:
        """Resolve options, merging with defaults (per-call takes precedence)."""
        return merge_runtime_lora_options(self._default_options, options)

    async def _resolve_pool_and_gpu(self, gpu: str | None) -> tuple[str | None, str | None]:
        """Resolve pool name and GPU type from gpu parameter.

        Handles the gpu="pool_name/gpu_type" format and ensures pool is
        created if the pool name matches our configured pool.

        Args:
            gpu: GPU string, either "pool_name/gpu_type" or just "gpu_type".

        Returns:
            Tuple of (pool_name, gpu_type) to use for routing.
        """
        resolved_gpu = self._resolve_gpu(gpu)

        # If no GPU specified but pool is configured, still use pool routing
        if resolved_gpu is None:
            if self._pool_spec:
                await self._ensure_pool_created()
                return self._pool_spec["name"], None
            return None, None

        pool_name, gpu_type = parse_gpu_param(resolved_gpu)

        # If pool name in gpu param matches our pool, ensure it's created
        if pool_name and self._pool_spec and pool_name == self._pool_spec.get("name"):
            await self._ensure_pool_created()

        return pool_name, gpu_type

    async def _ensure_pool_created(self) -> None:
        """Ensure the pool is created (lazy initialization)."""
        if self._pool_spec is None:
            return

        async with self._pool_lock:
            if self._pool_created:
                return

            pool_name = self._pool_spec["name"]
            logger.info("Creating pool '%s'", pool_name)

            # Build pool creation request
            request_body: dict[str, Any] = {"name": pool_name}
            if "gpus" in self._pool_spec:
                request_body["gpus"] = self._pool_spec["gpus"]
            if "gpu_caps" in self._pool_spec:
                request_body["gpu_caps"] = self._pool_spec["gpu_caps"]
            if "queue_pool" in self._pool_spec:
                request_body["queue_pool"] = self._pool_spec["queue_pool"]
            if "bundle" in self._pool_spec:
                request_body["bundle"] = self._pool_spec["bundle"]
            if self._pool_spec.get("minimum_worker_count") is not None:
                request_body["minimum_worker_count"] = self._pool_spec["minimum_worker_count"]
            if self._pool_spec.get("pinned_models") is not None:
                request_body["pinned_models"] = self._pool_spec["pinned_models"]

            try:
                response = await self._post(
                    "/v1/pools",
                    json_data=request_body,
                    headers={"Content-Type": JSON_CONTENT_TYPE, "Accept": JSON_CONTENT_TYPE},
                )
            except (aiohttp.ClientError, OSError) as e:
                msg = f"Failed to create pool '{pool_name}': connection error: {e}"
                raise SIEConnectionError(msg) from e

            if response.status_code >= HTTP_CLIENT_ERROR:
                try:
                    data = response.json()
                    error_msg = data.get("detail", {}).get("message", str(data))
                except (ValueError, KeyError):
                    error_msg = response.text
                msg = f"Failed to create pool '{pool_name}': {error_msg}"
                raise PoolError(msg, pool_name=pool_name)

            # Pool created successfully
            data = response.json()
            state = data.get("status", {}).get("state", "unknown")
            logger.info("Pool '%s' created with state '%s'", pool_name, state)

            self._pool_created = True

            # Start lease renewal task
            await self._start_lease_renewal()

    async def _start_lease_renewal(self) -> None:
        """Start the async lease renewal task."""
        if self._pool_spec is None or self._lease_renewal_task is not None:
            return

        self._lease_renewal_task = asyncio.create_task(
            self._lease_renewal_loop(),
            name=f"pool-lease-{self._pool_spec['name']}",
        )
        logger.debug("Started lease renewal task for pool '%s'", self._pool_spec["name"])

    async def _lease_renewal_loop(self) -> None:
        """Async task loop to renew pool lease."""
        if self._pool_spec is None:
            return

        pool_name = self._pool_spec["name"]

        while True:
            try:
                await asyncio.sleep(DEFAULT_LEASE_RENEWAL_INTERVAL_S)
            except asyncio.CancelledError:
                logger.debug("Lease renewal task cancelled for pool '%s'", pool_name)
                return
            last_error: Exception | None = None
            for attempt in range(_LEASE_RENEWAL_MAX_RETRIES):
                try:
                    response = await self._post(
                        f"/v1/pools/{pool_name}/renew",
                        headers={"Accept": JSON_CONTENT_TYPE},
                    )
                    if response.status_code >= HTTP_CLIENT_ERROR:
                        logger.warning(
                            "Failed to renew lease for pool '%s': HTTP %d (attempt %d/%d)",
                            pool_name,
                            response.status_code,
                            attempt + 1,
                            _LEASE_RENEWAL_MAX_RETRIES,
                        )
                    else:
                        logger.debug("Renewed lease for pool '%s'", pool_name)
                        break
                except asyncio.CancelledError:
                    logger.debug("Lease renewal task cancelled for pool '%s'", pool_name)
                    return
                except (aiohttp.ClientError, OSError) as e:
                    last_error = e
                    logger.warning(
                        "Error renewing lease for pool '%s': %s (attempt %d/%d)",
                        pool_name,
                        e,
                        attempt + 1,
                        _LEASE_RENEWAL_MAX_RETRIES,
                    )
                try:
                    await asyncio.sleep(min(2.0**attempt, 10.0))
                except asyncio.CancelledError:
                    return
            else:
                if last_error:
                    logger.error(
                        "All %d lease renewal attempts failed for pool '%s': %s",
                        _LEASE_RENEWAL_MAX_RETRIES,
                        pool_name,
                        last_error,
                    )

    async def _cleanup_pool(self) -> None:
        """Cleanup legacy pool resources on client close."""
        # Cancel legacy lease renewal task
        if self._lease_renewal_task is not None:
            self._lease_renewal_task.cancel()
            try:
                await self._lease_renewal_task
            except asyncio.CancelledError:
                pass  # Task cancelled, expected
            self._lease_renewal_task = None

    async def _cleanup_all_pools(self) -> None:
        """Cleanup all pool lease renewal tasks."""
        # Cancel all new-style pool tasks
        async with self._pools_lock:
            for _pool_name, entry in list(self._pools.items()):
                if isinstance(entry, _PoolCreationInFlight):
                    entry.future.cancel()
                    continue
                entry.cancel()
                try:
                    await entry
                except asyncio.CancelledError:
                    pass
            self._pools.clear()

        # Also cleanup legacy pool
        await self._cleanup_pool()

    async def create_pool(
        self,
        name: str,
        gpus: dict[str, int] | None = None,
        gpu_caps: dict[str, int] | None = None,
        bundle: str | None = None,
        minimum_worker_count: int | None = None,
        pinned_models: list[str] | None = None,
        *,
        queue_pool: str | None = None,
    ) -> None:
        """Create or update a resource pool for isolated capacity.

        Args:
            name: Pool name (used in gpu="pool_name/machine_profile" routing).
                The gateway stores and routes pool names in lowercase.
            gpus: Optional machine profile requirements for pool readiness, e.g.,
                {"l4": 2, "l4-spot": 1}.
            gpu_caps: Optional maximum assigned workers per machine profile, e.g.,
                {"l4": 4}. If omitted, all matching workers can be assigned.
            bundle: Optional bundle filter. When set, only workers running this
                bundle will be assigned to the pool.
            minimum_worker_count: Per-pool warm floor (minimum machines kept warm).
                The gateway emits canonical ``sie.gateway.pool.warm_floor``
                telemetry; the collector exposes ``sie_gateway_pool_warm_floor``
                to KEDA. Defaults to 0 (scale to zero).
            pinned_models: Optional set of model ids to keep loaded so the first
                request to them pays no cold model-load. Each id must be a model the
                gateway already tracks and may be profile-qualified
                (``model-name:profile_name``); unknown ids are rejected. Defaults to none.
            queue_pool: Optional Helm/NATS queue namespace backing this logical
                pool. Defaults to "default", drawing from base capacity.

        Raises:
            PoolError: If pool creation fails (e.g., invalid machine profile).
            SIEConnectionError: If unable to connect to the server.
        """
        if minimum_worker_count is not None and minimum_worker_count < 0:
            msg = "minimum_worker_count must be >= 0"
            raise ValueError(msg)

        creation: _PoolCreationInFlight | None = None
        wait_for_creation: asyncio.Future[None] | None = None
        reserved_slot = False
        already_tracking = False
        async with self._pools_lock:
            existing_entry = self._pools.get(name)
            if isinstance(existing_entry, _PoolCreationInFlight):
                logger.debug("Pool '%s' creation already in flight", name)
                wait_for_creation = existing_entry.future
            else:
                already_tracking = existing_entry is not None
                if not already_tracking:
                    creation = _PoolCreationInFlight(asyncio.get_running_loop().create_future())
                    self._pools[name] = creation
                    reserved_slot = True

        if wait_for_creation is not None:
            await asyncio.shield(wait_for_creation)
            return

        assert creation is not None or not reserved_slot

        logger.info(
            "Creating/updating pool '%s' with gpus=%s, gpu_caps=%s, bundle=%s",
            name,
            gpus,
            gpu_caps,
            bundle,
        )

        request_body: dict[str, Any] = {"name": name}
        if gpus is not None:
            request_body["gpus"] = gpus
        if gpu_caps is not None:
            request_body["gpu_caps"] = gpu_caps
        if queue_pool:
            request_body["queue_pool"] = queue_pool
        if bundle:
            request_body["bundle"] = bundle
        if minimum_worker_count is not None:
            request_body["minimum_worker_count"] = minimum_worker_count
        if pinned_models is not None:
            request_body["pinned_models"] = pinned_models

        try:
            response = await self._post(
                "/v1/pools",
                json_data=request_body,
                headers={"Content-Type": JSON_CONTENT_TYPE, "Accept": JSON_CONTENT_TYPE},
            )
        except (aiohttp.ClientError, OSError) as e:
            msg = f"Failed to create pool '{name}': connection error: {e}"
            error = SIEConnectionError(msg)
            if reserved_slot and creation is not None:
                async with self._pools_lock:
                    if self._pools.get(name) is creation:
                        self._pools.pop(name, None)
                _fail_pool_creation(creation.future, error)
            raise error from e
        except asyncio.CancelledError as e:
            if reserved_slot and creation is not None:
                async with self._pools_lock:
                    if self._pools.get(name) is creation:
                        self._pools.pop(name, None)
                _fail_pool_creation(creation.future, e)
            raise

        if response.status_code >= HTTP_CLIENT_ERROR:
            try:
                data = response.json()
                error_msg = data.get("detail", {}).get("message", str(data))
            except (ValueError, KeyError):
                error_msg = response.text
            msg = f"Failed to create pool '{name}': {error_msg}"
            error = PoolError(msg, pool_name=name)
            if reserved_slot and creation is not None:
                async with self._pools_lock:
                    if self._pools.get(name) is creation:
                        self._pools.pop(name, None)
                _fail_pool_creation(creation.future, error)
            raise error

        data = response.json()
        state = data.get("status", {}).get("state", "unknown")
        logger.info("Pool '%s' created/updated with state '%s'", name, state)

        # Start lease renewal task for this pool if this client is not
        # already tracking it. Repeated create_pool calls intentionally still
        # POST so callers can update gpus/gpu_caps on the gateway.
        if reserved_slot and creation is not None:
            try:
                await self._start_pool_lease_renewal(name, creation)
            except asyncio.CancelledError as e:
                async with self._pools_lock:
                    if self._pools.get(name) is creation:
                        self._pools.pop(name, None)
                _fail_pool_creation(creation.future, e)
                raise
            _complete_pool_creation(creation.future)

    async def _start_pool_lease_renewal(self, pool_name: str, creation: _PoolCreationInFlight) -> None:
        """Start lease renewal task for a pool."""
        async with self._pools_lock:
            if self._pools.get(pool_name) is creation:
                task = asyncio.create_task(
                    self._pool_lease_renewal_loop(pool_name),
                    name=f"pool-lease-{pool_name}",
                )
                self._pools[pool_name] = task
            else:
                return
        logger.debug("Started lease renewal task for pool '%s'", pool_name)

    async def _pool_lease_renewal_loop(self, pool_name: str) -> None:
        """Async task loop to renew pool lease."""
        while True:
            try:
                await asyncio.sleep(DEFAULT_LEASE_RENEWAL_INTERVAL_S)
            except asyncio.CancelledError:
                logger.debug("Lease renewal task cancelled for pool '%s'", pool_name)
                return
            last_error: Exception | None = None
            for attempt in range(_LEASE_RENEWAL_MAX_RETRIES):
                try:
                    response = await self._post(
                        f"/v1/pools/{pool_name}/renew",
                        headers={"Accept": JSON_CONTENT_TYPE},
                    )
                    if response.status_code >= HTTP_CLIENT_ERROR:
                        logger.warning(
                            "Failed to renew lease for pool '%s': HTTP %d (attempt %d/%d)",
                            pool_name,
                            response.status_code,
                            attempt + 1,
                            _LEASE_RENEWAL_MAX_RETRIES,
                        )
                    else:
                        logger.debug("Renewed lease for pool '%s'", pool_name)
                        break
                except asyncio.CancelledError:
                    logger.debug("Lease renewal task cancelled for pool '%s'", pool_name)
                    return
                except (aiohttp.ClientError, OSError) as e:
                    last_error = e
                    logger.warning(
                        "Error renewing lease for pool '%s': %s (attempt %d/%d)",
                        pool_name,
                        e,
                        attempt + 1,
                        _LEASE_RENEWAL_MAX_RETRIES,
                    )
                try:
                    await asyncio.sleep(min(2.0**attempt, 10.0))
                except asyncio.CancelledError:
                    return
            else:
                if last_error:
                    logger.error(
                        "All %d lease renewal attempts failed for pool '%s': %s",
                        _LEASE_RENEWAL_MAX_RETRIES,
                        pool_name,
                        last_error,
                    )

    async def get_pool(self, name: str | None = None) -> PoolInfo | None:
        """Get information about a pool.

        Args:
            name: Pool name to look up. If None, uses the legacy constructor pool.

        Returns:
            PoolInfo if pool exists, None otherwise.
        """
        # Determine pool name (new API or legacy)
        if name is not None:
            pool_name = name
        elif self._pool_spec is not None:
            pool_name = self._pool_spec["name"]
        else:
            return None

        try:
            response = await self._get(
                f"/v1/pools/{pool_name}",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except (aiohttp.ClientError, OSError) as e:
            msg = f"Failed to get pool '{pool_name}': connection error: {e}"
            raise SIEConnectionError(msg) from e

        if response.status_code == 404:
            return None

        if response.status_code >= HTTP_CLIENT_ERROR:
            try:
                data = response.json()
                detail = data.get("detail", {})
                if isinstance(detail, str):
                    error_msg = detail
                elif isinstance(detail, dict):
                    error_msg = detail.get("message", str(data))
                else:
                    error_msg = str(data)
            except (ValueError, KeyError):
                error_msg = response.text
            msg = f"Failed to get pool '{pool_name}': {error_msg}"
            raise PoolError(msg, pool_name=pool_name)

        data = response.json()
        return PoolInfo(
            name=data.get("name", pool_name),
            spec=data.get("spec", {}),
            status=data.get("status", {}),
        )

    async def delete_pool(self, name: str | None = None) -> bool:
        """Delete a pool.

        Args:
            name: Pool name to delete. If None, uses the legacy constructor pool.

        Returns:
            True if pool was deleted, False if pool didn't exist.
        """
        # Determine pool name (new API or legacy)
        if name is not None:
            pool_name = name
        elif self._pool_spec is not None:
            pool_name = self._pool_spec["name"]
        else:
            return False

        # Stop lease renewal task for this pool. If creation is in flight,
        # wait for that POST to settle before issuing DELETE so it cannot
        # recreate the pool after deletion.
        entry: _PoolTaskEntry | None = None
        async with self._pools_lock:
            current_entry = self._pools.get(pool_name)
            if isinstance(current_entry, _PoolCreationInFlight):
                entry = current_entry
            else:
                entry = self._pools.pop(pool_name, None)

        if isinstance(entry, _PoolCreationInFlight):
            with contextlib.suppress(asyncio.CancelledError, PoolError, SIEConnectionError):
                await asyncio.shield(entry.future)
            async with self._pools_lock:
                entry = self._pools.pop(pool_name, None)

        if isinstance(entry, asyncio.Task):
            entry.cancel()
            try:
                await entry
            except asyncio.CancelledError:
                pass

        # Also handle legacy pool cleanup if this is the legacy pool
        if self._pool_spec is not None and pool_name == self._pool_spec.get("name"):
            await self._cleanup_pool()

        try:
            response = await self._delete(
                f"/v1/pools/{pool_name}",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except (aiohttp.ClientError, OSError) as e:
            msg = f"Failed to delete pool '{pool_name}': connection error: {e}"
            raise SIEConnectionError(msg) from e

        if response.status_code == 404:
            if self._pool_spec is not None and pool_name == self._pool_spec.get("name"):
                self._pool_created = False
            return False

        if response.status_code >= HTTP_CLIENT_ERROR:
            try:
                data = response.json()
                error_msg = data.get("detail", {}).get("message", str(data))
            except (ValueError, KeyError):
                error_msg = response.text
            msg = f"Failed to delete pool '{pool_name}': {error_msg}"
            raise PoolError(msg, pool_name=pool_name)

        if self._pool_spec is not None and pool_name == self._pool_spec.get("name"):
            self._pool_created = False
        logger.info("Deleted pool '%s'", pool_name)
        return True

    async def close(self) -> None:
        """Close the HTTP session and cleanup pool resources."""
        await self._cleanup_all_pools()
        if self._session is not None:
            await self._session.close()
        self._closed = True

    async def __aenter__(self) -> Self:
        """Enter async context manager."""
        return self

    async def __aexit__(self, *args: object) -> None:
        """Exit async context manager."""
        await self.close()

    # Use overload for proper type hints when single item vs list
    @overload
    async def encode(
        self,
        model: str,
        items: Item,
        *,
        output_types: list[OutputType] | None = None,
        instruction: str | None = None,
        output_dtype: str | None = None,
        is_query: bool | None = None,
        options: dict[str, Any] | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
        traceparent: str | None = None,
    ) -> EncodeResult: ...

    @overload
    async def encode(
        self,
        model: str,
        items: list[Item],
        *,
        output_types: list[OutputType] | None = None,
        instruction: str | None = None,
        output_dtype: str | None = None,
        is_query: bool | None = None,
        options: dict[str, Any] | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
        traceparent: str | None = None,
    ) -> list[EncodeResult]: ...

    async def encode(
        self,
        model: str,
        items: Item | list[Item],
        *,
        output_types: list[OutputType] | None = None,
        instruction: str | None = None,
        output_dtype: str | None = None,
        is_query: bool | None = None,
        options: dict[str, Any] | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
        traceparent: str | None = None,
    ) -> EncodeResult | list[EncodeResult]:
        """Async version of encode(). See SIEClient.encode() for details."""
        validate_encode_traceparent(traceparent)
        self._reset_retry_count()
        # Track if single item was passed
        single_item = not isinstance(items, list)
        items_list = [items] if single_item else items

        # Convert images to JPEG bytes for transport.
        # Only copy items that have images — text-only items are passed through directly
        items_for_wire = [
            convert_item_images({**item}) if "images" in item else item  # ty: ignore[invalid-argument-type]
            for item in items_list
        ]

        # Build request body
        request_body: dict[str, Any] = {"items": items_for_wire}

        # Resolve defaults and pool
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)
        resolved_options = self._resolve_options(options)

        # Merge is_query into options if provided
        if is_query is not None:
            if resolved_options is None:
                resolved_options = {"is_query": is_query}
            else:
                resolved_options = {**resolved_options, "is_query": is_query}

        # Add params if any are non-default
        params: dict[str, Any] = {}
        if output_types is not None:
            params["output_types"] = output_types
        if instruction is not None:
            params["instruction"] = instruction
        if output_dtype is not None:
            params["output_dtype"] = output_dtype
        if resolved_options is not None:
            params["options"] = resolved_options
        if params:
            request_body["params"] = params

        # Serialize with msgpack
        body = pack_msgpack(request_body, use_bin_type=True)

        # Build headers with optional GPU and pool routing
        headers: dict[str, str] = {}
        if resolved_gpu:
            headers["X-SIE-MACHINE-PROFILE"] = resolved_gpu
        if pool_name:
            headers["X-SIE-Pool"] = pool_name

        # Set up provisioning timeout
        timeout = provision_timeout_s if provision_timeout_s is not None else DEFAULT_PROVISION_TIMEOUT_S
        start_time = time.monotonic()

        # Local retry counter for LoRA loading (model loading uses time-based timeout only)
        lora_retries = 0
        # Retry counter for server-side OOM (RESOURCE_EXHAUSTED).
        oom_retries = 0
        connect_retries = 0
        after_capacity_wait = False

        # Retry loop for retryable provisioning/capacity responses.
        while True:
            # Compute per-request timeout: cap to remaining provision time
            # This ensures a single hanging request can't exceed the overall timeout
            elapsed = time.monotonic() - start_time
            remaining = timeout - elapsed
            if remaining <= 0 and not after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            after_capacity_wait = False
            request_timeout = self._attempt_timeout(remaining)

            try:
                response = await self._post(
                    f"/v1/encode/{model}",
                    data=body,
                    headers=headers,
                    client_timeout=request_timeout,
                    traceparent=traceparent,
                )
            except _RETRYABLE_TRANSPORT_ERRORS as e:
                if wait_for_capacity:
                    delay_s = compute_retry_delay(
                        start_time=start_time,
                        timeout=timeout,
                        error_label="Transient transport error",
                        error=e,
                    )
                    if delay_s is not None:
                        self._record_retry()
                        await asyncio.sleep(delay_s)
                        continue
                msg = (
                    f"Connection lost mid-request ({type(e).__name__}); "
                    f"the peer closed the connection before sending a complete response: {e}"
                )
                raise SIEConnectionError(msg) from e
            except _CONNECT_PHASE_ERRORS as e:
                if wait_for_capacity and is_transient_connect_error(e):
                    delay_s = compute_retry_delay(
                        start_time=start_time,
                        timeout=timeout,
                        error_label="Connect error",
                        error=e,
                        attempt=connect_retries,
                        target=self._base_url,
                    )
                    if delay_s is not None:
                        connect_retries += 1
                        self._record_retry()
                        await asyncio.sleep(delay_s)
                        continue
                msg = f"Failed to connect to {self._base_url}: {e}"
                raise SIEConnectionError(msg) from e
            except _SENT_REQUEST_TIMEOUT_ERRORS as e:
                raise SIEConnectionError(read_timeout_message(e)) from e
            except (aiohttp.ClientError, OSError) as e:
                msg = f"Failed to connect to {self._base_url}: {e}"
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(
                response,
                start_time=start_time,
                budget_s=timeout,
                accept=MSGPACK_CONTENT_TYPE,
                traceparent=traceparent,
            )

            # Short-circuit terminal load failures.
            raise_if_model_load_failed(response, model=model)

            # Handle 503 with LORA_LOADING or MODEL_LOADING - auto-retry
            if response.status_code == 503:
                error_code = get_error_code(response)
                if error_code == PROVISIONING_ERROR_CODE:
                    actual_delay = provisioning_retry_delay(
                        response,
                        gpu=resolved_gpu,
                        wait_for_capacity=wait_for_capacity,
                        start_time=start_time,
                        timeout=timeout,
                    )
                    logger.debug(
                        "Provisioning in progress, retrying in %.1fs (timeout: %.1fs)",
                        actual_delay,
                        timeout,
                    )
                    self._record_retry()
                    await asyncio.sleep(actual_delay)
                    after_capacity_wait = True
                    continue

                if error_code == LORA_LOADING_ERROR_CODE:
                    elapsed = time.monotonic() - start_time
                    if elapsed >= timeout:
                        msg = f"Provision timeout ({timeout:.1f}s) exceeded while a LoRA for '{model}' was loading"
                        raise ProvisioningError(msg, gpu=resolved_gpu, request=parse_request_metadata(response.headers))

                    lora_retries += 1

                    if lora_retries > LORA_LOADING_MAX_RETRIES:
                        # Extract lora from options for error message
                        selected_lora = lora_selection(resolved_options)
                        lora_name = None if selected_lora is LORA_UNSET else selected_lora
                        msg = f"LoRA loading timeout after {lora_retries} retries"
                        raise LoraLoadingError(
                            msg,
                            lora=str(lora_name) if lora_name else None,
                            model=model,
                            request=parse_request_metadata(response.headers),
                        )

                    # Wait and retry
                    retry_after = get_retry_after(response)
                    delay = min(retry_after_or_default(retry_after, LORA_LOADING_DEFAULT_DELAY_S), timeout - elapsed)
                    logger.debug(
                        "LoRA loading, retrying in %.1fs (attempt %d/%d)",
                        delay,
                        lora_retries,
                        LORA_LOADING_MAX_RETRIES,
                    )
                    self._record_retry()
                    await asyncio.sleep(delay)
                    after_capacity_wait = True
                    continue

                if error_code == MODEL_LOADING_ERROR_CODE:
                    # Check if we've exceeded the provision timeout
                    elapsed = time.monotonic() - start_time
                    if elapsed >= timeout:
                        msg = f"Model loading timeout after {elapsed:.1f}s for '{model}'"
                        raise ModelLoadingError(msg, model=model, request=parse_request_metadata(response.headers))

                    # Wait and retry, respecting remaining time
                    retry_after = get_retry_after(response)
                    delay = retry_after_or_default(retry_after, MODEL_LOADING_DEFAULT_DELAY_S)
                    remaining = timeout - elapsed
                    actual_delay = min(delay, remaining)
                    logger.info(
                        "Model loading in progress, retrying in %.1fs (elapsed: %.1fs, timeout: %.1fs)",
                        actual_delay,
                        elapsed,
                        timeout,
                    )
                    self._record_retry()
                    await asyncio.sleep(actual_delay)
                    after_capacity_wait = True
                    continue

                if error_code == RESOURCE_EXHAUSTED_ERROR_CODE:
                    oom_retries = await _handle_oom_retry(
                        response,
                        start_time=start_time,
                        oom_retries=oom_retries,
                        max_oom_retries=max_oom_retries,
                        timeout=timeout,
                        model=model,
                    )
                    self._record_retry()
                    continue

            # Retryable pre-execution admission backpressure (pass-2 audit
            # B1/B2/B7): a 429 RATE_LIMIT, or a retryable 503
            # (BILLING_CAPACITY_UNAVAILABLE / QUEUE_FULL) the ladder above did
            # not match. No work was published, so retry within the
            # provision-timeout budget honoring Retry-After; a give-up raises a
            # typed RateLimitError (429) or the server's terminal 503.
            # 402/403 credit/account errors are terminal and NOT handled here.
            admission_delay = admission_retry_delay(response, start_time=start_time, timeout=timeout)
            if admission_delay is not None:
                logger.info(
                    "Admission backpressure (HTTP %d), retrying in %.1fs (timeout: %.1fs)",
                    response.status_code,
                    admission_delay,
                    timeout,
                )
                self._record_retry()
                await asyncio.sleep(admission_delay)
                continue

            # Handle 504 (gateway timeout): queued work was published, but the
            # gateway did not receive a worker result before its deadline.
            # Encode/score/extract are idempotent, so callers that opted into
            # wait_for_capacity can retry within provision_timeout_s.
            if response.status_code == HTTP_GATEWAY_TIMEOUT and wait_for_capacity:
                elapsed = time.monotonic() - start_time
                if elapsed < timeout:
                    retry_after = get_retry_after(response)
                    delay = retry_after_or_default(retry_after, MODEL_LOADING_DEFAULT_DELAY_S)
                    remaining = timeout - elapsed
                    actual_delay = min(delay, remaining)
                    logger.info(
                        "Gateway timeout (504), retrying in %.1fs (elapsed: %.1fs, timeout: %.1fs)",
                        actual_delay,
                        elapsed,
                        timeout,
                    )
                    self._record_retry()
                    await asyncio.sleep(actual_delay)
                    continue

            # Handle errors
            if response.status_code >= HTTP_CLIENT_ERROR:
                handle_error(response)

            # Success - break out of retry loop
            break

        self._check_server_version(response)

        # Deserialize response
        response_data = parse_terminal_msgpack_object(response, owner="encode")

        # Get timing info if present
        timing = response_data.get("timing")

        # Parse results and inject timing into each
        results = parse_encode_results(response_data["items"])
        response_model = response_data.get("model")
        if isinstance(response_model, str) and response_model:
            for result in results:
                result["model"] = response_model
        if timing:
            for result in results:
                result["timing"] = timing

        attach_request_metadata(results, response.headers, response_data)
        attach_gateway_timing(results, response.headers)
        # Guard the 1:1 input↔output contract before any positional access
        # (``results[0]`` below, or batch reassembly in callers). The gateway's
        # queue path returns mixed-success batches as 200 with only the
        # successful items, so a desynced count otherwise misaligns every
        # zip-inputs-to-outputs consumer (#1526, finding U1).
        validate_batch_result_count(
            results,
            items_list,  # ty: ignore[invalid-argument-type]
            model,
            operation="encode",
            request=parse_request_metadata(response.headers),
        )

        # Return single result if single item was passed
        return results[0] if single_item else results

    async def list_models(self) -> list[ModelInfo]:
        """Async version of list_models(). See SIEClient.list_models() for details."""
        try:
            response = await self._get(
                "/v1/models",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except TimeoutError as e:
            msg = f"Request timed out: {e}"
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = f"Failed to connect to {self._base_url}: {e}"
            raise SIEConnectionError(msg) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)

        data = response.json()
        return data["models"]

    async def recommend(
        self,
        task: str,
        *,
        target_language: str | None = None,
        # Same rationale as `estimate`: this is the per-call HTTP budget, not a
        # caller-supplied cancellation budget.
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> Recommendation:
        """Async version of recommend(). See SIEClient.recommend() for details."""
        self._reset_retry_count()
        try:
            response = await self._post(
                RECOMMEND_PATH,
                json_data=build_recommend_body(task, target_language),
                headers={
                    "Accept": JSON_CONTENT_TYPE,
                    "Content-Type": JSON_CONTENT_TYPE,
                },
                timeout_s=timeout if timeout is not None else self._timeout,
            )
        except TimeoutError as e:
            msg = f"Request timed out: {e}"
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = f"Failed to connect to {self._base_url}: {e}"
            raise SIEConnectionError(msg) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)

        return cast("Recommendation", response.json())

    async def system_one(
        self,
        model: str,
        state: str | Mapping[str, Any] | list[Any],
        questions: Mapping[str, Any],
        *,
        options: dict[str, Any] | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
    ) -> SystemOneResult:
        """Answer typed questions about one state (System One).

        Answers ``noul`` (yes/no), ``choice`` (pick one) and ``score``
        (ordinal) questions about a text, a JSON object, or a list of
        conversation turns with a decision model, in the response shape of
        SIE's System One-compatible ``POST /v1/systemone``. It runs as one
        ``extract`` call, so it waits for capacity and model loading like
        :meth:`extract`. A state or question set that does not fit the model's
        window raises instead of being truncated.

        Args:
            model: A decision model, e.g. ``"fastino/GLiNER2.5-Decide"``.
            state: The text to judge, a JSON object, or a list of turns.
            questions: Typed questions by id, ``{"type", "instructions"?,
                "criteria"?}``; a score question takes at most 10 levels.
            options: Runtime options, as for :meth:`extract`.
            gpu: Target GPU type, as for :meth:`extract`.
            wait_for_capacity: As for :meth:`extract`.
            provision_timeout_s: As for :meth:`extract`.

        Returns:
            ``{"model", "answers", "usage"}``, one answer per question id.

        Raises:
            RequestError: A malformed question or state, input that does not
                fit the model's window, or a model that does not answer typed
                questions. Otherwise as :meth:`extract`.

        Example:
            >>> result = await client.system_one(
            ...     "fastino/GLiNER2.5-Decide",
            ...     "I was charged twice. Please fix this ASAP.",
            ...     {"spam": {"type": "noul", "instructions": "Is this spam?"}},
            ... )
            >>> sorted(result["answers"]["spam"])
            ['answer', 'confidence', 'noul', 'type']
        """
        item, output_schema = system_one_request(state, questions)
        result = await self.extract(
            model,
            item,
            output_schema=output_schema,
            options={**(options or {}), **SYSTEM_ONE_OPTIONS},
            gpu=gpu,
            wait_for_capacity=wait_for_capacity,
            provision_timeout_s=provision_timeout_s,
        )
        return system_one_result(model, result, output_schema)

    async def estimate(
        self,
        endpoint: str,
        request: Mapping[str, Any],
        *,
        # ASYNC109: the transport's own per-call timeout (aiohttp
        # ClientTimeout), mirroring the sync twin's `timeout` keyword; not a
        # caller-supplied cancellation budget.
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> CostEstimate:
        """Async version of estimate(). See SIEClient.estimate() for details."""
        self._reset_retry_count()
        body = build_estimate_envelope(endpoint, request)
        try:
            response = await self._post(
                ESTIMATE_PATH,
                json_data=body,
                headers={
                    "Accept": JSON_CONTENT_TYPE,
                    "Content-Type": JSON_CONTENT_TYPE,
                },
                timeout_s=timeout if timeout is not None else self._timeout,
            )
        except TimeoutError as e:
            msg = f"Request timed out: {e}"
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = f"Failed to connect to {self._base_url}: {e}"
            raise SIEConnectionError(msg) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            raise_if_estimate_unroutable(response)
            handle_error(response)

        return parse_cost_estimate(response.json())

    async def get_model(self, model: str) -> ModelInfo:
        """Async version of get_model(). See SIEClient.get_model() for details."""
        try:
            response = await self._get(
                f"/v1/models/{model}",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except TimeoutError as e:
            msg = f"Request timed out: {e}"
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = f"Failed to connect to {self._base_url}: {e}"
            raise SIEConnectionError(msg) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)

        return response.json()

    async def _detect_endpoint_type(self) -> Literal["cluster", "worker"]:
        """Detect whether base_url is a gateway (cluster) or worker endpoint."""
        try:
            response = await self._get(
                "/health",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except (aiohttp.ClientError, OSError):
            return "worker"

        if response.status_code == 200:
            try:
                payload = response.json()
            except ValueError:
                return "worker"
            if isinstance(payload, dict) and payload.get("type") == "gateway":
                return "cluster"
        return "worker"

    def _ws_url(self, path: str) -> str:
        """Build websocket URL from base_url."""
        if self._base_url.startswith("https://"):
            scheme = "wss://"
            rest = self._base_url[len("https://") :]
        elif self._base_url.startswith("http://"):
            scheme = "ws://"
            rest = self._base_url[len("http://") :]
        else:
            scheme = "ws://"
            rest = self._base_url
        return f"{scheme}{rest}{path}"

    def _websocket_headers(self, websocket_url: str) -> dict[str, str]:
        """Build edge-confined headers for one WebSocket handshake."""
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if self._base_url_headers and websocket_matches_base_url_origin(self._base_url, websocket_url):
            headers.update(self._base_url_headers)
        return headers

    async def watch(
        self,
        *,
        mode: Literal["auto", "cluster", "worker"] = "auto",
    ) -> AsyncIterator[StatusMessage]:
        """Stream real-time status updates from the server or gateway."""
        import websockets

        class _NoRedirectConnect(websockets.connect):
            """WebSocket connector that never forwards edge credentials to redirects."""

            def process_redirect(self, exc: Exception) -> Exception:
                return exc

        if mode == "auto":
            detected = await self._detect_endpoint_type()
            paths = ["/ws/cluster-status"] if detected == "cluster" else ["/ws/status"]
        elif mode == "cluster":
            paths = ["/ws/cluster-status"]
        else:
            paths = ["/ws/status"]

        for path in paths:
            ws_url = self._ws_url(path)
            try:
                # websockets 15 enables ambient proxies by default; preserve direct
                # connections across the supported 14/15 dependency range.
                proxy_options: dict[str, Any] = (
                    {"proxy": None} if "proxy" in signature(websockets.connect).parameters else {}
                )
                async with _NoRedirectConnect(
                    ws_url,
                    additional_headers=self._websocket_headers(ws_url),
                    **proxy_options,
                ) as ws:
                    async for message in ws:
                        if isinstance(message, bytes):
                            payload = message.decode("utf-8")
                        else:
                            payload = message
                        data = json.loads(payload)
                        yield data
                return
            except websockets.exceptions.InvalidStatus as e:
                raise RequestError(f"WebSocket connection failed: {e.response.status_code}") from e
            except (websockets.WebSocketException, OSError, json.JSONDecodeError) as e:
                raise SIEConnectionError(f"WebSocket error: {e}") from e

    async def get_capacity(self, *, gpu: str | None = None) -> CapacityInfo:
        """Async version of get_capacity(). See SIEClient.get_capacity() for details."""
        try:
            response = await self._get(
                "/health",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except TimeoutError as e:
            msg = f"Request timed out: {e}"
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = f"Failed to connect to {self._base_url}: {e}"
            raise SIEConnectionError(msg) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)

        data = response.json()

        # Check if this is a gateway (has 'type': 'gateway') or worker
        if data.get("type") != "gateway":
            msg = "get_capacity() requires a gateway endpoint. This appears to be a worker."
            raise RequestError(msg, code="not_gateway", status_code=400)

        # Build CapacityInfo
        cluster = data.get("cluster", {})
        workers_data = data.get("workers", [])

        # Filter by GPU if specified
        if gpu:
            gpu_lower = gpu.lower()
            workers_data = [w for w in workers_data if w.get("gpu", "").lower() == gpu_lower]

        workers: list[WorkerInfo] = [
            WorkerInfo(
                name=w.get("name", ""),
                url=w.get("url", ""),
                gpu=w.get("gpu", ""),
                gpu_count=w.get("gpu_count", 0),
                ready_gpu_slots=w.get(
                    "ready_gpu_slots",
                    w.get("gpu_count", 1 if w.get("healthy", False) else 0),
                ),
                healthy=w.get("healthy", False),
                queue_depth=w.get("queue_depth", 0),
                pending_cost=w.get("pending_cost", 0),
                inflight_batches=w.get("inflight_batches", 0),
                loaded_models=w.get("loaded_models", []),
                memory_used_bytes=w.get("memory_used_bytes", 0),
                memory_total_bytes=w.get("memory_total_bytes", 0),
                bundle=w.get("bundle", ""),
                bundle_config_hash=w.get("bundle_config_hash", ""),
            )
            for w in workers_data
        ]

        return CapacityInfo(
            status=data.get("status", "unknown"),
            worker_count=len(workers) if gpu else cluster.get("worker_count", 0),
            gpu_count=cluster.get("gpu_count", 0),
            models_loaded=cluster.get("models_loaded", 0),
            configured_gpu_types=data.get("configured_gpu_types", []),
            live_gpu_types=data.get("live_gpu_types", []),
            workers=workers,
        )

    async def wait_for_capacity(
        self,
        gpu: str,
        *,
        model: str | None = None,
        timeout_s: float | None = None,
        poll_interval_s: float = 5.0,
    ) -> CapacityInfo:
        """Async version of wait_for_capacity(). See SIEClient.wait_for_capacity() for details."""
        timeout = timeout_s if timeout_s is not None else DEFAULT_PROVISION_TIMEOUT_S
        start_time = time.monotonic()

        # If model is specified, use encode with wait_for_capacity to trigger
        # both scale-up and model loading
        if model:
            await self.encode(
                model,
                Item(text="warmup"),
                gpu=gpu,
                wait_for_capacity=True,
                provision_timeout_s=timeout,
            )
            # After successful encode, get capacity info
            return await self.get_capacity(gpu=gpu)

        # Otherwise, poll capacity until workers are available
        while True:
            try:
                capacity = await self.get_capacity(gpu=gpu)
                if capacity.get("worker_count", 0) > 0:
                    return capacity
            except (SIEConnectionError, RequestError):
                pass  # Keep trying

            elapsed = time.monotonic() - start_time
            if elapsed >= timeout:
                msg = f"Timeout after {elapsed:.1f}s waiting for GPU '{gpu}' capacity"
                raise ProvisioningError(msg, gpu=gpu)

            # Wait before next poll
            remaining = timeout - elapsed
            delay = min(poll_interval_s, remaining)
            await asyncio.sleep(delay)

    async def score(
        self,
        model: str,
        query: Item,
        items: list[Item],
        *,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
    ) -> ScoreResult:
        """Score items against a query using a reranker model.

        Async version of :meth:`SIEClient.score`. See that method for full
        parameter documentation.
        """
        self._reset_retry_count()
        # Resolve defaults and pool
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)
        resolved_options = self._resolve_options(options)
        query_for_wire, items_for_wire = convert_score_images_for_wire(query, items)

        # Build request body
        request_body: dict[str, Any] = {
            "query": query_for_wire,
            "items": items_for_wire,
        }
        if instruction is not None:
            request_body["instruction"] = instruction
        if resolved_options is not None:
            request_body["options"] = resolved_options

        # Serialize with msgpack
        body = pack_msgpack(request_body, use_bin_type=True)

        # Build headers with optional GPU and pool routing
        headers: dict[str, str] = {}
        if resolved_gpu:
            headers["X-SIE-MACHINE-PROFILE"] = resolved_gpu
        if pool_name:
            headers["X-SIE-Pool"] = pool_name

        # Set up provisioning timeout
        timeout = provision_timeout_s if provision_timeout_s is not None else DEFAULT_PROVISION_TIMEOUT_S
        start_time = time.monotonic()

        # Local retry counter for LoRA loading (model loading uses time-based timeout only)
        lora_retries = 0
        # OOM retry counter (RESOURCE_EXHAUSTED) — bounded with exponential backoff.
        oom_retries = 0
        connect_retries = 0
        after_capacity_wait = False

        # Retry loop for retryable provisioning/capacity responses.
        while True:
            # Compute per-request timeout: cap to remaining provision time
            # This ensures a single hanging request can't exceed the overall timeout
            elapsed = time.monotonic() - start_time
            remaining = timeout - elapsed
            if remaining <= 0 and not after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            after_capacity_wait = False
            request_timeout = self._attempt_timeout(remaining)

            try:
                response = await self._post(
                    f"/v1/score/{model}",
                    data=body,
                    headers=headers,
                    client_timeout=request_timeout,
                )
            except _RETRYABLE_TRANSPORT_ERRORS as e:
                if wait_for_capacity:
                    delay_s = compute_retry_delay(
                        start_time=start_time,
                        timeout=timeout,
                        error_label="Transient transport error",
                        error=e,
                    )
                    if delay_s is not None:
                        self._record_retry()
                        await asyncio.sleep(delay_s)
                        continue
                msg = (
                    f"Connection lost mid-request ({type(e).__name__}); "
                    f"the peer closed the connection before sending a complete response: {e}"
                )
                raise SIEConnectionError(msg) from e
            except _CONNECT_PHASE_ERRORS as e:
                if wait_for_capacity and is_transient_connect_error(e):
                    delay_s = compute_retry_delay(
                        start_time=start_time,
                        timeout=timeout,
                        error_label="Connect error",
                        error=e,
                        attempt=connect_retries,
                        target=self._base_url,
                    )
                    if delay_s is not None:
                        connect_retries += 1
                        self._record_retry()
                        await asyncio.sleep(delay_s)
                        continue
                msg = f"Failed to connect to {self._base_url}: {e}"
                raise SIEConnectionError(msg) from e
            except _SENT_REQUEST_TIMEOUT_ERRORS as e:
                raise SIEConnectionError(read_timeout_message(e)) from e
            except (aiohttp.ClientError, OSError) as e:
                msg = f"Failed to connect to {self._base_url}: {e}"
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(
                response,
                start_time=start_time,
                budget_s=timeout,
                accept=MSGPACK_CONTENT_TYPE,
            )

            # Short-circuit terminal load failures.
            raise_if_model_load_failed(response, model=model)

            # Handle 503 with LORA_LOADING or MODEL_LOADING - auto-retry
            if response.status_code == 503:
                error_code = get_error_code(response)
                if error_code == PROVISIONING_ERROR_CODE:
                    actual_delay = provisioning_retry_delay(
                        response,
                        gpu=resolved_gpu,
                        wait_for_capacity=wait_for_capacity,
                        start_time=start_time,
                        timeout=timeout,
                    )
                    logger.debug(
                        "Provisioning in progress, retrying in %.1fs (timeout: %.1fs)",
                        actual_delay,
                        timeout,
                    )
                    self._record_retry()
                    await asyncio.sleep(actual_delay)
                    after_capacity_wait = True
                    continue

                if error_code == LORA_LOADING_ERROR_CODE:
                    elapsed = time.monotonic() - start_time
                    if elapsed >= timeout:
                        msg = f"Provision timeout ({timeout:.1f}s) exceeded while a LoRA for '{model}' was loading"
                        raise ProvisioningError(msg, gpu=resolved_gpu, request=parse_request_metadata(response.headers))

                    lora_retries += 1

                    if lora_retries > LORA_LOADING_MAX_RETRIES:
                        # Extract lora from options for error message
                        selected_lora = lora_selection(resolved_options)
                        lora_name = None if selected_lora is LORA_UNSET else selected_lora
                        msg = f"LoRA loading timeout after {lora_retries} retries"
                        raise LoraLoadingError(
                            msg,
                            lora=str(lora_name) if lora_name else None,
                            model=model,
                            request=parse_request_metadata(response.headers),
                        )

                    # Wait and retry
                    retry_after = get_retry_after(response)
                    delay = min(retry_after_or_default(retry_after, LORA_LOADING_DEFAULT_DELAY_S), timeout - elapsed)
                    logger.debug(
                        "LoRA loading, retrying in %.1fs (attempt %d/%d)",
                        delay,
                        lora_retries,
                        LORA_LOADING_MAX_RETRIES,
                    )
                    self._record_retry()
                    await asyncio.sleep(delay)
                    after_capacity_wait = True
                    continue

                if error_code == MODEL_LOADING_ERROR_CODE:
                    elapsed = time.monotonic() - start_time
                    if elapsed >= timeout:
                        msg = f"Model loading timeout after {elapsed:.1f}s for '{model}'"
                        raise ModelLoadingError(msg, model=model, request=parse_request_metadata(response.headers))

                    retry_after = get_retry_after(response)
                    delay = retry_after_or_default(retry_after, MODEL_LOADING_DEFAULT_DELAY_S)
                    remaining = timeout - elapsed
                    actual_delay = min(delay, remaining)
                    logger.info(
                        "Model loading in progress, retrying in %.1fs (elapsed: %.1fs, timeout: %.1fs)",
                        actual_delay,
                        elapsed,
                        timeout,
                    )
                    self._record_retry()
                    await asyncio.sleep(actual_delay)
                    after_capacity_wait = True
                    continue

                if error_code == RESOURCE_EXHAUSTED_ERROR_CODE:
                    oom_retries = await _handle_oom_retry(
                        response,
                        start_time=start_time,
                        oom_retries=oom_retries,
                        max_oom_retries=max_oom_retries,
                        timeout=timeout,
                        model=model,
                    )
                    self._record_retry()
                    continue

            # Retryable pre-execution admission backpressure (pass-2 audit
            # B1/B2/B7): a 429 RATE_LIMIT, or a retryable 503
            # (BILLING_CAPACITY_UNAVAILABLE / QUEUE_FULL) the ladder above did
            # not match. No work was published, so retry within the
            # provision-timeout budget honoring Retry-After; a give-up raises a
            # typed RateLimitError (429) or the server's terminal 503.
            # 402/403 credit/account errors are terminal and NOT handled here.
            admission_delay = admission_retry_delay(response, start_time=start_time, timeout=timeout)
            if admission_delay is not None:
                logger.info(
                    "Admission backpressure (HTTP %d), retrying in %.1fs (timeout: %.1fs)",
                    response.status_code,
                    admission_delay,
                    timeout,
                )
                self._record_retry()
                await asyncio.sleep(admission_delay)
                continue

            # Handle 504 (gateway timeout). See encode() above for rationale.
            if response.status_code == HTTP_GATEWAY_TIMEOUT and wait_for_capacity:
                elapsed = time.monotonic() - start_time
                if elapsed < timeout:
                    retry_after = get_retry_after(response)
                    delay = retry_after_or_default(retry_after, MODEL_LOADING_DEFAULT_DELAY_S)
                    remaining = timeout - elapsed
                    actual_delay = min(delay, remaining)
                    logger.info(
                        "Gateway timeout (504), retrying in %.1fs (elapsed: %.1fs, timeout: %.1fs)",
                        actual_delay,
                        elapsed,
                        timeout,
                    )
                    self._record_retry()
                    await asyncio.sleep(actual_delay)
                    continue

            if response.status_code >= HTTP_CLIENT_ERROR:
                handle_error(response)

            break

        self._check_server_version(response)

        response_data = parse_terminal_msgpack_object(response, owner="score")

        result = parse_score_result(response_data)
        attach_request_metadata([result], response.headers, response_data)
        return result

    async def generate(
        self,
        model: str,
        prompt: str,
        *,
        max_new_tokens: int,
        images: Sequence[ImageLike | GenerateImage | dict[str, Any]] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        grammar: GenerateGrammar | Mapping[str, Any] | None = None,
        seed: int | None = None,
        logit_bias: dict[str, float] | None = None,
        routing_key: str | None = None,
        prompt_cache_key: str | None = None,
        safety_identifier: str | None = None,
        lora_adapter: str | None | UnsetLora = LORA_UNSET,
        options: dict[str, Any] | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
        read_timeout_s: float | None = None,
    ) -> GenerateResult:
        """Async sibling of :meth:`SIEClient.generate`.

        See the sync docstring for parameter semantics. This method
        awaits the aggregated outcome; use :meth:`stream_generate` for
        SIE-native chunk streaming.
        """
        self._reset_retry_count()
        resolved_grammar = validate_generate_grammar(grammar) if grammar is not None else None
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)

        safe_model = model.replace("/", "__")

        resolved_options = self._resolve_options(options)
        request_body: dict[str, Any] = {
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
        }
        if images is not None:
            request_body["images"] = convert_images_for_json(images)
        if stop is not None:
            request_body["stop"] = stop
        optional_fields = {
            "temperature": temperature,
            "top_p": top_p,
            "options": resolved_options,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "grammar": resolved_grammar,
            "seed": seed,
            "logit_bias": logit_bias,
            "routing_key": routing_key,
            "prompt_cache_key": prompt_cache_key,
            "safety_identifier": safety_identifier,
        }
        request_body.update({key: value for key, value in optional_fields.items() if value is not None})
        if lora_adapter is not LORA_UNSET:
            request_body["lora_adapter"] = lora_adapter
        lora_selection(request_body)
        validate_generate_request_body(request_body)

        body = json.dumps(request_body).encode("utf-8")
        headers: dict[str, str] = {"content-type": JSON_CONTENT_TYPE, "accept": JSON_CONTENT_TYPE}
        if resolved_gpu:
            headers["X-SIE-MACHINE-PROFILE"] = resolved_gpu
        if pool_name:
            headers["X-SIE-Pool"] = pool_name

        timeout = provision_timeout_s if provision_timeout_s is not None else DEFAULT_PROVISION_TIMEOUT_S
        start_time = time.monotonic()
        oom_retries = 0
        connect_retries = 0
        after_capacity_wait = False

        while True:
            elapsed = time.monotonic() - start_time
            remaining = timeout - elapsed
            if remaining <= 0 and not after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            after_capacity_wait = False
            request_timeout = self._attempt_timeout(remaining, read_timeout_s)

            try:
                async with (
                    self._throttle(),
                    self._ensure_session().post(
                        f"/v1/generate/{safe_model}",
                        data=body,
                        headers=self._headers_for_request(f"/v1/generate/{safe_model}", headers),
                        timeout=request_timeout,
                        allow_redirects=False,
                    ) as raw,
                ):
                    content = await raw.read()
                    response = _AioResponse(raw.status, content, raw.headers)
            except _CONNECT_PHASE_ERRORS as e:
                # Connect-phase failures happen before the request is sent,
                # so no generation could have started — safe to retry.
                if wait_for_capacity and is_transient_connect_error(e):
                    delay_s = compute_retry_delay(
                        start_time=start_time,
                        timeout=timeout,
                        error_label="Connect error",
                        error=e,
                        attempt=connect_retries,
                        target=self._base_url,
                    )
                    if delay_s is not None:
                        connect_retries += 1
                        self._record_retry()
                        await asyncio.sleep(delay_s)
                        continue
                msg = f"Failed to connect to {self._base_url}: {e}"
                raise SIEConnectionError(msg) from e
            except (aiohttp.ClientError, OSError) as e:
                # Every other transport failure, including read timeouts and
                # peer resets, can fire after the request body was sent, so the
                # worker may already be — or have finished — generating.
                # Generation is NOT idempotent and carries no dedup key, so
                # surface the error instead of re-running it.
                msg = f"Request failed: {e}"
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(response, start_time=start_time, budget_s=timeout)
            raise_if_model_load_failed(response, model=model)

            if response.status_code == 503:
                error_code = get_error_code(response)
                if error_code == PROVISIONING_ERROR_CODE:
                    delay = provisioning_retry_delay(
                        response,
                        gpu=resolved_gpu,
                        wait_for_capacity=wait_for_capacity,
                        start_time=start_time,
                        timeout=timeout,
                    )
                    self._record_retry()
                    await asyncio.sleep(delay)
                    after_capacity_wait = True
                    continue

                if error_code == MODEL_LOADING_ERROR_CODE:
                    # Retried regardless of ``wait_for_capacity``, matching
                    # encode/score/extract/chat/responses/streaming: the worker
                    # has already accepted the request and is loading the model,
                    # so this is a pre-execution signal, not a capacity wait.
                    elapsed = time.monotonic() - start_time
                    if elapsed >= timeout:
                        msg = f"Model loading timeout after {elapsed:.1f}s for '{model}'"
                        raise ModelLoadingError(msg, model=model, request=parse_request_metadata(response.headers))
                    retry_after = get_retry_after(response)
                    delay = retry_after_or_default(retry_after, MODEL_LOADING_DEFAULT_DELAY_S)
                    remaining = timeout - elapsed
                    if delay >= remaining:
                        # Sleeping through the rest of the budget would make
                        # the NEXT loop iteration raise a generic
                        # ProvisioningError; surface the typed root cause now.
                        msg = (
                            f"Model loading retry delay ({delay:.1f}s) would exceed the "
                            f"provision timeout ({timeout:.1f}s, {elapsed:.1f}s elapsed) for '{model}'"
                        )
                        raise ModelLoadingError(msg, model=model, request=parse_request_metadata(response.headers))
                    self._record_retry()
                    await asyncio.sleep(delay)
                    continue
                if error_code == RESOURCE_EXHAUSTED_ERROR_CODE:
                    oom_retries = await _handle_oom_retry(
                        response,
                        start_time=start_time,
                        oom_retries=oom_retries,
                        max_oom_retries=max_oom_retries,
                        timeout=timeout,
                        model=model,
                    )
                    self._record_retry()
                    continue

            # Retryable pre-execution admission backpressure (pass-2 audit
            # B1/B2/B7): a 429 RATE_LIMIT, or a retryable 503
            # (BILLING_CAPACITY_UNAVAILABLE / QUEUE_FULL) the ladder above did
            # not match. No work was published, so retry within the
            # provision-timeout budget honoring Retry-After; a give-up raises a
            # typed RateLimitError (429) or the server's terminal 503.
            # 402/403 credit/account errors are terminal and NOT handled here.
            admission_delay = admission_retry_delay(response, start_time=start_time, timeout=timeout)
            if admission_delay is not None:
                logger.info(
                    "Admission backpressure (HTTP %d), retrying in %.1fs (timeout: %.1fs)",
                    response.status_code,
                    admission_delay,
                    timeout,
                )
                self._record_retry()
                await asyncio.sleep(admission_delay)
                continue

            # Do NOT retry 504 here. Unlike the idempotent encode/score/extract
            # paths (which keep the 504 retry block), generation is NOT
            # idempotent and carries no dedup key. A 504 GATEWAY_TIMEOUT is a
            # *post-publish* timeout: the work item is already on the queue and
            # a worker may be — or have finished — generating. Retrying would
            # issue a SECOND billable generation with a different completion, so
            # surface it as a terminal ServerError instead (same reasoning as
            # the mid-flight transport-error block above). The pre-execution
            # 503 MODEL_LOADING / PROVISIONING retries above remain because
            # those fire *before* any generation can have started
            # (MODEL_LOADING unconditionally; PROVISIONING when the caller
            # has opted into capacity waiting).
            if response.status_code == HTTP_GATEWAY_TIMEOUT:
                msg = (
                    "Gateway timed out (504) after the generate request was published to the "
                    "queue; a worker may already be generating. Not retried because generation "
                    "is non-idempotent (retrying could double-bill). Re-issue manually if needed."
                )
                raise ServerError(
                    msg,
                    code=get_error_code(response),
                    status_code=response.status_code,
                    param=get_error_param(response),
                    request=parse_request_metadata(response.headers),
                    retry_after=get_retry_after(response),
                )

            if response.status_code >= HTTP_CLIENT_ERROR:
                handle_error(response)
            break

        self._check_server_version(response)

        data = parse_terminal_json_object(response, owner="generate")
        result = _parse_generate_result_async(data, request=parse_request_metadata(response.headers, data))
        attach_request_metadata([result], response.headers, data)
        return result

    async def responses(
        self,
        model: str,
        input: str | Sequence[ResponseInputItem],
        *,
        instructions: str | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        tools: Sequence[ResponseTool] | None = None,
        tool_choice: ResponseToolChoice | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning: ResponseReasoning | None = None,
        text: ResponseTextConfig | None = None,
        metadata: dict[str, str] | None = None,
        prompt_cache_key: str | None = None,
        user: str | None = None,
        safety_identifier: str | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
        read_timeout_s: float | None = None,
    ) -> ResponseResult:
        """Async counterpart of :meth:`SIEClient.responses`.

        The gateway serves Responses statelessly: send the whole conversation
        in ``input`` every turn. For streaming use :meth:`stream_responses`.
        Retry behavior matches the sync method: only explicit
        pre-execution capacity signals, pre-dispatch admission rejections and
        connect-before-send failures are retried; mid-flight failures, read
        timeouts and post-publish 504 responses are terminal because
        generation is non-idempotent.
        """
        self._reset_retry_count()
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)
        body = json.dumps(
            build_responses_body(
                model,
                input,
                instructions=instructions,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
                reasoning=reasoning,
                text=text,
                metadata=metadata,
                prompt_cache_key=prompt_cache_key,
                user=user,
                safety_identifier=safety_identifier,
            )
        ).encode("utf-8")
        headers: dict[str, str] = {"content-type": JSON_CONTENT_TYPE, "accept": JSON_CONTENT_TYPE}
        if resolved_gpu:
            headers["X-SIE-MACHINE-PROFILE"] = resolved_gpu
        if pool_name:
            headers["X-SIE-Pool"] = pool_name

        timeout = provision_timeout_s if provision_timeout_s is not None else DEFAULT_PROVISION_TIMEOUT_S
        start_time = time.monotonic()
        oom_retries = 0
        connect_retries = 0
        after_capacity_wait = False
        while True:
            remaining = timeout - (time.monotonic() - start_time)
            if remaining <= 0 and not after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            after_capacity_wait = False
            try:
                async with (
                    self._throttle(),
                    self._ensure_session().post(
                        "/v1/responses",
                        data=body,
                        headers=self._headers_for_request("/v1/responses", headers),
                        timeout=self._attempt_timeout(remaining, read_timeout_s),
                        allow_redirects=False,
                    ) as raw,
                ):
                    content = await raw.read()
                    response = _AioResponse(raw.status, content, raw.headers)
            except _CONNECT_PHASE_ERRORS as e:
                if wait_for_capacity and is_transient_connect_error(e):
                    delay_s = compute_retry_delay(
                        start_time=start_time,
                        timeout=timeout,
                        error_label="Connect error",
                        error=e,
                        attempt=connect_retries,
                        target=self._base_url,
                    )
                    if delay_s is not None:
                        connect_retries += 1
                        self._record_retry()
                        await asyncio.sleep(delay_s)
                        continue
                msg = f"Failed to connect to {self._base_url}: {e}"
                raise SIEConnectionError(msg) from e
            except (aiohttp.ClientError, OSError) as e:
                msg = f"Request failed: {e}"
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(response, start_time=start_time, budget_s=timeout)
            if response.status_code == 200:
                break
            delay, oom_retries = next_stream_retry_delay(
                response,
                model=model,
                gpu=resolved_gpu,
                wait_for_capacity=wait_for_capacity,
                start_time=start_time,
                timeout=timeout,
                oom_retries=oom_retries,
                max_oom_retries=max_oom_retries,
            )
            self._record_retry()
            await asyncio.sleep(delay)
            after_capacity_wait = True

        self._check_server_version(response)
        data = parse_terminal_json_object(response, owner="Responses")
        attach_request_metadata([data], response.headers, data)
        return cast("ResponseResult", data)

    async def stream_responses(
        self,
        model: str,
        input: str | Sequence[ResponseInputItem],
        *,
        instructions: str | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        tools: Sequence[ResponseTool] | None = None,
        tool_choice: ResponseToolChoice | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning: ResponseReasoning | None = None,
        text: ResponseTextConfig | None = None,
        metadata: dict[str, str] | None = None,
        prompt_cache_key: str | None = None,
        user: str | None = None,
        safety_identifier: str | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
    ) -> AsyncIterator[ResponseStreamEvent]:
        """Streaming OpenAI-compatible Responses result.

        Async counterpart of :meth:`SIEClient.stream_responses`. Yields
        :class:`ResponseStreamEvent` events; raises :class:`ServerError` on a
        ``response.failed`` or error event. Breaking out of the iterator early
        closes the stream so the worker stops generating.
        """
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)
        body = json.dumps(
            build_responses_body(
                model,
                input,
                stream=True,
                instructions=instructions,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
                reasoning=reasoning,
                text=text,
                metadata=metadata,
                prompt_cache_key=prompt_cache_key,
                user=user,
                safety_identifier=safety_identifier,
            )
        ).encode("utf-8")
        headers = sse_headers(resolved_gpu, pool_name)
        async with contextlib.aclosing(
            self._stream_sse_chunks(
                "/v1/responses",
                body,
                headers,
                model=model,
                resolved_gpu=resolved_gpu,
                wait_for_capacity=wait_for_capacity,
                provision_timeout_s=provision_timeout_s,
                max_oom_retries=max_oom_retries,
            )
        ) as events:
            async for event in events:
                yield event

    async def chat_completions(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        stop: str | list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        parallel_tool_calls: bool | None = None,
        response_format: dict[str, Any] | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        n: int | None = None,
        best_of: int | None = None,
        logprobs: bool | None = None,
        top_logprobs: int | None = None,
        logit_bias: dict[str, float] | None = None,
        seed: int | None = None,
        user: str | None = None,
        safety_identifier: str | None = None,
        lora_adapter: str | None | UnsetLora = LORA_UNSET,
        include_reasoning: bool | None = None,
        gpu: str | None = None,
        extra_body: dict[str, Any] | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
        read_timeout_s: float | None = None,
    ) -> ChatCompletion:
        """Non-streaming OpenAI-compatible chat completion (``/v1/chat/completions``).

        Async counterpart of :meth:`SIEClient.chat_completions`. For token
        streaming use :meth:`stream_chat_completions`. Generation is
        non-idempotent, so only pre-execution capacity signals and
        pre-dispatch admission rejections are retried; a 504 surfaces as
        :class:`ServerError`. ``read_timeout_s`` sets how long to wait for the
        complete response once the request is sent.

        Typed kwargs cover the full gateway-supported field set (see
        :func:`build_chat_body` for the canonical list); ``extra_body`` is
        still merged last for forward-compat fields the typed surface does
        not name yet.
        """
        self._reset_retry_count()
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)
        body = json.dumps(
            build_chat_body(
                model,
                messages,
                stream=False,
                max_completion_tokens=max_completion_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                stop=stop,
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
                response_format=response_format,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                n=n,
                best_of=best_of,
                logprobs=logprobs,
                top_logprobs=top_logprobs,
                logit_bias=logit_bias,
                seed=seed,
                user=user,
                safety_identifier=safety_identifier,
                lora_adapter=lora_adapter,
                include_reasoning=include_reasoning,
                extra_body=extra_body,
            )
        ).encode("utf-8")
        headers: dict[str, str] = {"content-type": JSON_CONTENT_TYPE, "accept": JSON_CONTENT_TYPE}
        if resolved_gpu:
            headers["X-SIE-MACHINE-PROFILE"] = resolved_gpu
        if pool_name:
            headers["X-SIE-Pool"] = pool_name

        timeout = provision_timeout_s if provision_timeout_s is not None else DEFAULT_PROVISION_TIMEOUT_S
        start_time = time.monotonic()
        oom_retries = 0
        connect_retries = 0
        after_capacity_wait = False
        while True:
            remaining = timeout - (time.monotonic() - start_time)
            if remaining <= 0 and not after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            after_capacity_wait = False
            try:
                async with (
                    self._throttle(),
                    self._ensure_session().post(
                        "/v1/chat/completions",
                        data=body,
                        headers=self._headers_for_request("/v1/chat/completions", headers),
                        timeout=self._attempt_timeout(remaining, read_timeout_s),
                        allow_redirects=False,
                    ) as raw,
                ):
                    content = await raw.read()
                    response = _AioResponse(raw.status, content, raw.headers)
            except _CONNECT_PHASE_ERRORS as e:
                if wait_for_capacity and is_transient_connect_error(e):
                    delay_s = compute_retry_delay(
                        start_time=start_time,
                        timeout=timeout,
                        error_label="Connect error",
                        error=e,
                        attempt=connect_retries,
                        target=self._base_url,
                    )
                    if delay_s is not None:
                        connect_retries += 1
                        self._record_retry()
                        await asyncio.sleep(delay_s)
                        continue
                msg = f"Failed to connect to {self._base_url}: {e}"
                raise SIEConnectionError(msg) from e
            except (aiohttp.ClientError, OSError) as e:
                # Non-idempotent: a mid-flight failure may already have started
                # a generation, so surface it instead of silently re-running.
                msg = f"Request failed: {e}"
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(response, start_time=start_time, budget_s=timeout)
            if response.status_code == 200:
                break
            delay, oom_retries = next_stream_retry_delay(
                response,
                model=model,
                gpu=resolved_gpu,
                wait_for_capacity=wait_for_capacity,
                start_time=start_time,
                timeout=timeout,
                oom_retries=oom_retries,
                max_oom_retries=max_oom_retries,
            )
            self._record_retry()
            await asyncio.sleep(delay)
            after_capacity_wait = True

        self._check_server_version(response)
        data = parse_terminal_json_object(response, owner="chat completion")
        attach_request_metadata([data], response.headers, data)
        return cast("ChatCompletion", data)

    async def stream_chat_completions(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        stop: str | list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        parallel_tool_calls: bool | None = None,
        response_format: dict[str, Any] | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        n: int | None = None,
        logprobs: bool | None = None,
        top_logprobs: int | None = None,
        logit_bias: dict[str, float] | None = None,
        seed: int | None = None,
        user: str | None = None,
        safety_identifier: str | None = None,
        lora_adapter: str | None | UnsetLora = LORA_UNSET,
        stream_options: dict[str, Any] | None = None,
        include_reasoning: bool | None = None,
        gpu: str | None = None,
        extra_body: dict[str, Any] | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Streaming OpenAI-compatible chat completion.

        Async counterpart of :meth:`SIEClient.stream_chat_completions`. Yields
        :class:`ChatCompletionChunk` events; raises :class:`ServerError` on a
        mid-stream error chunk. Breaking out of the iterator early closes the
        stream so the worker stops generating.

        ``best_of`` is intentionally not exposed on the streaming surface —
        the gateway rejects ``best_of`` together with ``stream: true``.
        """
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)
        body = json.dumps(
            build_chat_body(
                model,
                messages,
                stream=True,
                max_completion_tokens=max_completion_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                stop=stop,
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
                response_format=response_format,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                n=n,
                logprobs=logprobs,
                top_logprobs=top_logprobs,
                logit_bias=logit_bias,
                seed=seed,
                user=user,
                safety_identifier=safety_identifier,
                lora_adapter=lora_adapter,
                stream_options=stream_options,
                include_reasoning=include_reasoning,
                extra_body=extra_body,
            )
        ).encode("utf-8")
        headers = sse_headers(resolved_gpu, pool_name)
        async with contextlib.aclosing(
            self._stream_sse_chunks(
                "/v1/chat/completions",
                body,
                headers,
                model=model,
                resolved_gpu=resolved_gpu,
                wait_for_capacity=wait_for_capacity,
                provision_timeout_s=provision_timeout_s,
                max_oom_retries=max_oom_retries,
            )
        ) as chunks:
            async for chunk in chunks:
                yield chunk

    async def stream_generate(
        self,
        model: str,
        prompt: str,
        *,
        max_new_tokens: int,
        images: Sequence[ImageLike | GenerateImage | dict[str, Any]] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        grammar: GenerateGrammar | Mapping[str, Any] | None = None,
        seed: int | None = None,
        logit_bias: dict[str, float] | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        routing_key: str | None = None,
        prompt_cache_key: str | None = None,
        safety_identifier: str | None = None,
        lora_adapter: str | None | UnsetLora = LORA_UNSET,
        gpu: str | None = None,
        options: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
    ) -> AsyncIterator[GenerateChunk]:
        """Streaming SIE-native generation (``/v1/generate/{model}``).

        Async counterpart of :meth:`SIEClient.stream_generate`.
        """
        resolved_grammar = validate_generate_grammar(grammar) if grammar is not None else None
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)
        safe_model = model.replace("/", "__")
        resolved_options = self._resolve_options(options)
        req: dict[str, Any] = {
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "stream": True,
        }
        if images is not None:
            req["images"] = convert_images_for_json(images)
        if stop is not None:
            req["stop"] = stop
        optional_fields = {
            "frequency_penalty": frequency_penalty,
            "temperature": temperature,
            "top_p": top_p,
            "options": resolved_options,
            "presence_penalty": presence_penalty,
            "grammar": resolved_grammar,
            "seed": seed,
            "logit_bias": logit_bias,
            "routing_key": routing_key,
            "prompt_cache_key": prompt_cache_key,
            "safety_identifier": safety_identifier,
        }
        req.update({key: value for key, value in optional_fields.items() if value is not None})
        if lora_adapter is not LORA_UNSET:
            req["lora_adapter"] = lora_adapter
        if logprobs:
            req["logprobs"] = True
            if top_logprobs is not None:
                req["top_logprobs"] = top_logprobs
        req = merge_lora_extra_body(req, extra_body)
        validate_generate_request_body(req)
        if not req.get("logprobs"):
            req.pop("top_logprobs", None)
        req.update(prompt=prompt, max_new_tokens=max_new_tokens, stream=True)
        body = json.dumps(req).encode("utf-8")
        headers = sse_headers(resolved_gpu, pool_name)
        async with contextlib.aclosing(
            self._stream_sse_chunks(
                f"/v1/generate/{safe_model}",
                body,
                headers,
                model=model,
                resolved_gpu=resolved_gpu,
                wait_for_capacity=wait_for_capacity,
                provision_timeout_s=provision_timeout_s,
                max_oom_retries=max_oom_retries,
            )
        ) as chunks:
            async for chunk in chunks:
                yield chunk

    async def _stream_sse_chunks(
        self,
        url: str,
        body: bytes,
        headers: dict[str, str],
        *,
        model: str,
        resolved_gpu: str | None,
        wait_for_capacity: bool,
        provision_timeout_s: float | None,
        max_oom_retries: int,
    ) -> AsyncGenerator[Any, None]:
        """Open an aiohttp SSE stream (with pre-stream provisioning retry) and yield chunks.

        Shared by :meth:`stream_chat_completions`, :meth:`stream_responses`
        and :meth:`stream_generate`.
        Pre-execution capacity errors are retried when they arrive either as
        an HTTP 503 or as the first SSE event. Once a chunk has been yielded a
        failure is terminal (non-idempotent). The ``async with`` keeps the
        connection open while the caller consumes the generator.
        A natural EOF requires an explicit or semantic completion marker;
        an interrupted generation is never retried.
        """
        self._reset_retry_count()
        timeout = provision_timeout_s if provision_timeout_s is not None else DEFAULT_PROVISION_TIMEOUT_S
        start_time = time.monotonic()
        oom_retries = 0
        connect_retries = 0
        after_capacity_wait = False
        while True:
            remaining = timeout - (time.monotonic() - start_time)
            if remaining <= 0 and not after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            after_capacity_wait = False
            retry_delay: float | None = None
            try:
                async with (
                    self._throttle(),
                    self._ensure_session().post(
                        url,
                        data=body,
                        headers=self._headers_for_request(url, headers),
                        # No ``total`` timeout: it would cover the entire SSE
                        # body and kill any stream running longer than
                        # ``timeout_s`` mid-generation (the TS SDK documents
                        # the same trap and uses a pre-stream-only timeout).
                        # Connection establishment stays bounded by the
                        # pre-stream retry budget; reads are bounded
                        # *per-read* so a dead connection still fails within
                        # ~``timeout_s`` while a healthy long stream — whose
                        # chunks keep arriving — survives. Mirrors the sync
                        # twin, where the httpx float timeout is per-phase
                        # (per socket read), not total.
                        timeout=aiohttp.ClientTimeout(
                            total=None,
                            connect=min(self._timeout, attempt_timeout_cap(remaining)),
                            sock_connect=min(self._connect_timeout, attempt_timeout_cap(remaining)),
                            sock_read=self._timeout,
                        ),
                        # aiohttp refuses a line longer than twice ``read_bufsize``.
                        read_bufsize=SSE_MAX_LINE_BYTES // 2,
                        allow_redirects=False,
                    ) as raw,
                ):
                    if raw.status != 200:
                        content = await raw.read()
                        response = _AioResponse(raw.status, content, raw.headers)
                        retry_delay, oom_retries = next_stream_retry_delay(
                            response,
                            model=model,
                            gpu=resolved_gpu,
                            wait_for_capacity=wait_for_capacity,
                            start_time=start_time,
                            timeout=timeout,
                            oom_retries=oom_retries,
                            max_oom_retries=max_oom_retries,
                        )
                    else:
                        self._check_server_version(_AioResponse(raw.status, b"", raw.headers))
                        yielded_chunk = False
                        chat_choices = None
                        if url == "/v1/chat/completions":
                            chat_choices = json.loads(body).get("n")
                            if chat_choices is None:
                                chat_choices = 1
                        completion = SSECompletion(chat_choices=chat_choices, responses=url == "/v1/responses")
                        async for payload in aiter_sse_payloads(_aiter_text_lines(raw.content), completion=completion):
                            try:
                                chunk = json.loads(payload)
                            except json.JSONDecodeError as e:
                                msg = f"Malformed SSE chunk from server: {e}"
                                raise RequestError(msg) from e
                            if isinstance(chunk, dict):
                                err = sse_chunk_error(chunk)
                                if err is not None:
                                    code, message, param, retry_after_s = err
                                    # Terminal error chunks — on both the
                                    # SIE-native generate shape and the OpenAI
                                    # chat shape — carry the gateway request
                                    # id in-band (streamed responses have no
                                    # terminal headers); forward it so typed
                                    # errors like ``empty_model_output`` stay
                                    # correlatable (#3136).
                                    request_id = valid_stream_request_id(chunk.get("request_id"))
                                    error_headers: dict[str, str] = {}
                                    if request_id:
                                        error_headers[REQUEST_ID_HEADER] = request_id
                                    if retry_after_s is not None:
                                        error_headers["Retry-After"] = str(retry_after_s)
                                    if not yielded_chunk:
                                        capacity_response = _AioResponse(
                                            HTTP_SERVICE_UNAVAILABLE,
                                            json.dumps(
                                                {
                                                    "error": {
                                                        "code": code,
                                                        "message": message,
                                                        "param": param,
                                                        "retry_after_s": retry_after_s,
                                                    }
                                                }
                                            ).encode(),
                                            error_headers,
                                        )
                                        retry_delay, oom_retries = next_stream_retry_delay(
                                            capacity_response,
                                            model=model,
                                            gpu=resolved_gpu,
                                            wait_for_capacity=wait_for_capacity,
                                            start_time=start_time,
                                            timeout=timeout,
                                            oom_retries=oom_retries,
                                            max_oom_retries=max_oom_retries,
                                        )
                                        break
                                    raise ServerError(
                                        message,
                                        code=code,
                                        param=param,
                                        request=parse_request_metadata(error_headers),
                                        retry_after=float(retry_after_s) if retry_after_s is not None else None,
                                    )
                            completion.observe(chunk)
                            yield chunk
                            yielded_chunk = True
                        else:
                            completion.require_complete()
                            return
            except _CONNECT_PHASE_ERRORS as e:
                if wait_for_capacity and is_transient_connect_error(e):
                    delay_s = compute_retry_delay(
                        start_time=start_time,
                        timeout=timeout,
                        error_label="Connect error",
                        error=e,
                        attempt=connect_retries,
                        target=self._base_url,
                    )
                    if delay_s is not None:
                        connect_retries += 1
                        self._record_retry()
                        await asyncio.sleep(delay_s)
                        continue
                msg = f"Failed to connect to {self._base_url}: {e}"
                raise SIEConnectionError(msg) from e
            except (aiohttp.ClientError, OSError, TimeoutError) as e:
                # Mid-stream/transport failure: non-idempotent, do not retry.
                msg = f"Connection lost during stream ({type(e).__name__}): {e}"
                raise SIEConnectionError(msg) from e
            # Reached only on the non-200 pre-stream retry path.
            if retry_delay is not None:
                self._record_retry()
                await asyncio.sleep(retry_delay)
                after_capacity_wait = True

    # Use overload for proper type hints when single item vs list
    @overload
    async def extract(
        self,
        model: str,
        items: Item,
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
    ) -> ExtractResult: ...

    @overload
    async def extract(
        self,
        model: str,
        items: list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
    ) -> list[ExtractResult]: ...

    async def extract(
        self,
        model: str,
        items: Item | list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
    ) -> ExtractResult | list[ExtractResult]:
        """Async version of extract(). See SIEClient.extract() for details."""
        self._reset_retry_count()
        # Track if single item was passed
        single_item = not isinstance(items, list)
        items_list = [items] if single_item else items

        # Convert media and documents to wire format (bytes + format hint)
        items_for_wire = []
        for item in items_list:
            wire_item: dict[str, Any] = {**item}  # ty: ignore[invalid-argument-type]
            if "images" in wire_item:
                wire_item = convert_item_images(wire_item)
            if "audio" in wire_item:
                wire_item = convert_item_audio(wire_item)
            if "document" in wire_item:
                wire_item = convert_item_document(wire_item)
            items_for_wire.append(wire_item)

        # Build request body
        request_body: dict[str, Any] = {"items": items_for_wire}

        # Resolve defaults and pool
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)
        resolved_options = self._resolve_options(options)

        # Add params if any are non-default
        params: dict[str, Any] = {}
        if labels is not None:
            params["labels"] = labels
        if output_schema is not None:
            params["output_schema"] = output_schema
        if instruction is not None:
            params["instruction"] = instruction
        if resolved_options is not None:
            params["options"] = resolved_options
        if params:
            request_body["params"] = params

        # Serialize with msgpack
        body = pack_msgpack(request_body, use_bin_type=True)

        # Build headers with optional GPU and pool routing
        headers: dict[str, str] = {}
        if resolved_gpu:
            headers["X-SIE-MACHINE-PROFILE"] = resolved_gpu
        if pool_name:
            headers["X-SIE-Pool"] = pool_name

        # Set up provisioning timeout
        timeout = provision_timeout_s if provision_timeout_s is not None else DEFAULT_PROVISION_TIMEOUT_S
        start_time = time.monotonic()

        # Local retry counter for LoRA loading (model loading uses time-based timeout only)
        lora_retries = 0
        # OOM retry counter (RESOURCE_EXHAUSTED) — bounded with exponential backoff.
        oom_retries = 0
        connect_retries = 0
        after_capacity_wait = False

        # Retry loop for retryable provisioning/capacity responses.
        while True:
            # Compute per-request timeout: cap to remaining provision time
            # This ensures a single hanging request can't exceed the overall timeout
            elapsed = time.monotonic() - start_time
            remaining = timeout - elapsed
            if remaining <= 0 and not after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            after_capacity_wait = False
            request_timeout = self._attempt_timeout(remaining)

            try:
                response = await self._post(
                    f"/v1/extract/{model}",
                    data=body,
                    headers=headers,
                    client_timeout=request_timeout,
                )
            except _RETRYABLE_TRANSPORT_ERRORS as e:
                if wait_for_capacity:
                    delay_s = compute_retry_delay(
                        start_time=start_time,
                        timeout=timeout,
                        error_label="Transient transport error",
                        error=e,
                    )
                    if delay_s is not None:
                        self._record_retry()
                        await asyncio.sleep(delay_s)
                        continue
                msg = (
                    f"Connection lost mid-request ({type(e).__name__}); "
                    f"the peer closed the connection before sending a complete response: {e}"
                )
                raise SIEConnectionError(msg) from e
            except _CONNECT_PHASE_ERRORS as e:
                if wait_for_capacity and is_transient_connect_error(e):
                    delay_s = compute_retry_delay(
                        start_time=start_time,
                        timeout=timeout,
                        error_label="Connect error",
                        error=e,
                        attempt=connect_retries,
                        target=self._base_url,
                    )
                    if delay_s is not None:
                        connect_retries += 1
                        self._record_retry()
                        await asyncio.sleep(delay_s)
                        continue
                msg = f"Failed to connect to {self._base_url}: {e}"
                raise SIEConnectionError(msg) from e
            except _SENT_REQUEST_TIMEOUT_ERRORS as e:
                raise SIEConnectionError(read_timeout_message(e)) from e
            except (aiohttp.ClientError, OSError) as e:
                msg = f"Failed to connect to {self._base_url}: {e}"
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(
                response,
                start_time=start_time,
                budget_s=timeout,
                accept=MSGPACK_CONTENT_TYPE,
            )

            # Short-circuit terminal load failures.
            raise_if_model_load_failed(response, model=model)

            # Short-circuit token-budget overruns (#849).
            raise_if_input_too_long(response, model=model)

            # Handle 503 with LORA_LOADING or MODEL_LOADING - auto-retry
            if response.status_code == 503:
                error_code = get_error_code(response)
                if error_code == PROVISIONING_ERROR_CODE:
                    actual_delay = provisioning_retry_delay(
                        response,
                        gpu=resolved_gpu,
                        wait_for_capacity=wait_for_capacity,
                        start_time=start_time,
                        timeout=timeout,
                    )
                    logger.debug(
                        "Provisioning in progress, retrying in %.1fs (timeout: %.1fs)",
                        actual_delay,
                        timeout,
                    )
                    self._record_retry()
                    await asyncio.sleep(actual_delay)
                    after_capacity_wait = True
                    continue

                if error_code == LORA_LOADING_ERROR_CODE:
                    elapsed = time.monotonic() - start_time
                    if elapsed >= timeout:
                        msg = f"Provision timeout ({timeout:.1f}s) exceeded while a LoRA for '{model}' was loading"
                        raise ProvisioningError(msg, gpu=resolved_gpu, request=parse_request_metadata(response.headers))

                    lora_retries += 1

                    if lora_retries > LORA_LOADING_MAX_RETRIES:
                        # Extract lora from options for error message
                        selected_lora = lora_selection(resolved_options)
                        lora_name = None if selected_lora is LORA_UNSET else selected_lora
                        msg = f"LoRA loading timeout after {lora_retries} retries"
                        raise LoraLoadingError(
                            msg,
                            lora=str(lora_name) if lora_name else None,
                            model=model,
                            request=parse_request_metadata(response.headers),
                        )

                    # Wait and retry
                    retry_after = get_retry_after(response)
                    delay = min(retry_after_or_default(retry_after, LORA_LOADING_DEFAULT_DELAY_S), timeout - elapsed)
                    logger.debug(
                        "LoRA loading, retrying in %.1fs (attempt %d/%d)",
                        delay,
                        lora_retries,
                        LORA_LOADING_MAX_RETRIES,
                    )
                    self._record_retry()
                    await asyncio.sleep(delay)
                    after_capacity_wait = True
                    continue

                if error_code == MODEL_LOADING_ERROR_CODE:
                    elapsed = time.monotonic() - start_time
                    if elapsed >= timeout:
                        msg = f"Model loading timeout after {elapsed:.1f}s for '{model}'"
                        raise ModelLoadingError(msg, model=model, request=parse_request_metadata(response.headers))

                    retry_after = get_retry_after(response)
                    delay = retry_after_or_default(retry_after, MODEL_LOADING_DEFAULT_DELAY_S)
                    remaining = timeout - elapsed
                    actual_delay = min(delay, remaining)
                    logger.info(
                        "Model loading in progress, retrying in %.1fs (elapsed: %.1fs, timeout: %.1fs)",
                        actual_delay,
                        elapsed,
                        timeout,
                    )
                    self._record_retry()
                    await asyncio.sleep(actual_delay)
                    after_capacity_wait = True
                    continue

                if error_code == RESOURCE_EXHAUSTED_ERROR_CODE:
                    oom_retries = await _handle_oom_retry(
                        response,
                        start_time=start_time,
                        oom_retries=oom_retries,
                        max_oom_retries=max_oom_retries,
                        timeout=timeout,
                        model=model,
                    )
                    self._record_retry()
                    continue

            # Retryable pre-execution admission backpressure (pass-2 audit
            # B1/B2/B7): a 429 RATE_LIMIT, or a retryable 503
            # (BILLING_CAPACITY_UNAVAILABLE / QUEUE_FULL) the ladder above did
            # not match. No work was published, so retry within the
            # provision-timeout budget honoring Retry-After; a give-up raises a
            # typed RateLimitError (429) or the server's terminal 503.
            # 402/403 credit/account errors are terminal and NOT handled here.
            admission_delay = admission_retry_delay(response, start_time=start_time, timeout=timeout)
            if admission_delay is not None:
                logger.info(
                    "Admission backpressure (HTTP %d), retrying in %.1fs (timeout: %.1fs)",
                    response.status_code,
                    admission_delay,
                    timeout,
                )
                self._record_retry()
                await asyncio.sleep(admission_delay)
                continue

            # Handle 504 (gateway timeout). See encode() above for rationale.
            if response.status_code == HTTP_GATEWAY_TIMEOUT and wait_for_capacity:
                elapsed = time.monotonic() - start_time
                if elapsed < timeout:
                    retry_after = get_retry_after(response)
                    delay = retry_after_or_default(retry_after, MODEL_LOADING_DEFAULT_DELAY_S)
                    remaining = timeout - elapsed
                    actual_delay = min(delay, remaining)
                    logger.info(
                        "Gateway timeout (504), retrying in %.1fs (elapsed: %.1fs, timeout: %.1fs)",
                        actual_delay,
                        elapsed,
                        timeout,
                    )
                    self._record_retry()
                    await asyncio.sleep(actual_delay)
                    continue

            if response.status_code >= HTTP_CLIENT_ERROR:
                handle_error(response)

            break

        self._check_server_version(response)

        response_data = parse_terminal_msgpack_object(response, owner="extract")

        results = parse_extract_results(response_data["items"])
        response_model = response_data.get("model")
        if isinstance(response_model, str) and response_model:
            for result in results:
                result["model"] = response_model
        attach_request_metadata(results, response.headers, response_data)
        # Same positional contract as encode: ``results[0]`` below and
        # index-based reassembly in batch callers both assume one result per
        # input, and the queue path drops failed items from a 200 body.
        validate_batch_result_count(
            results,
            items_list,  # ty: ignore[invalid-argument-type]
            model,
            operation="extract",
            request=parse_request_metadata(response.headers),
        )

        return results[0] if single_item else results


# ---------------------------------------------------------------------------
# Jobs + connections namespaces — async variants of the sync
# namespaces; reuse the client's aiohttp session and bearer auth.
# ---------------------------------------------------------------------------


class _AsyncNamespace:
    """Shared JSON transport for the async jobs/connections namespaces."""

    def __init__(self, client: SIEAsyncClient) -> None:
        self._c = client

    async def _request_json(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = None,
        request_headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        include_base_url_headers: bool = True,
    ) -> Any:
        """One JSON request over the client's aiohttp session (bearer auth reused).

        ``timeout_s`` overrides the session default for a single call — long-running
        POSTs (jobs.submit / batches.create) floor it to 120s so a large preflight
        does not abort while the server keeps working.
        """
        headers = {"Accept": JSON_CONTENT_TYPE, **dict(request_headers or {})}
        try:
            if method == "GET":
                response = await self._c._get(
                    url,
                    headers=headers,
                    include_base_url_headers=include_base_url_headers,
                )
            elif method == "DELETE":
                response = await self._c._delete(
                    url,
                    headers=headers,
                    include_base_url_headers=include_base_url_headers,
                )
            else:
                # Pre-serialize so the Content-Type is unambiguously application/json.
                headers["Content-Type"] = JSON_CONTENT_TYPE
                response = await self._c._post(
                    url,
                    data=json.dumps(json_body).encode("utf-8"),
                    headers=headers,
                    timeout_s=timeout_s,
                    include_base_url_headers=include_base_url_headers,
                )
        except TimeoutError as e:
            msg = f"Request timed out: {e}"
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = f"Failed to connect to {url}: {e}"
            raise SIEConnectionError(msg) from e
        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)
        self._c._check_server_version(response)
        if not response.content:
            return {}
        return response.json()


class _AsyncJobs(_AsyncNamespace):
    """Async batch class — see :class:`SIEClient` ``.jobs`` for the contract."""

    async def submit(
        self,
        *,
        source: Any,
        model: str,
        operation: str = "encode",
        sink: Any = None,
        connection: str | None = None,
        sink_connection: str | None = None,
        field_map: Mapping[str, Any] | None = None,
        output_field: str | None = None,
        execution: Literal["plan", "run"] | None = None,
        when: Any = None,
        output_types: Sequence[str] | None = None,
        options: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> JobSubmitResult | JobStatus:
        """Async ``jobs.submit``. See :class:`SIEClient` ``.jobs.submit`` for details."""
        body = build_job_body(
            source=source,
            operation=operation,
            model=model,
            sink=sink,
            connection=connection,
            sink_connection=sink_connection,
            field_map=field_map,
            output_field=output_field,
            execution=execution,
            when=when,
            output_types=output_types,
            options=options,
        )
        request_headers = None
        if "src" in body:
            request_headers = {"Idempotency-Key": require_connector_idempotency_key(idempotency_key)}
        elif idempotency_key is not None:
            msg = "idempotency_key applies only to connector-src jobs; inline items must omit it"
            raise ValueError(msg)
        return await self._request_json(
            "POST",
            "/v1/jobs",
            json_body=body,
            request_headers=request_headers,
            timeout_s=max(self._c._timeout, 120.0),
        )

    async def get(self, job_id: str) -> JobStatus:
        """Async ``jobs.get``."""
        return await self._request_json("GET", f"/v1/jobs/{quote(job_id, safe='')}")

    async def list(self) -> Sequence[JobStatus]:
        """Async ``jobs.list``."""
        data = await self._request_json("GET", "/v1/jobs")
        if isinstance(data, dict):
            return data.get("data", [])
        return data if isinstance(data, list) else []

    async def cancel(self, job_id: str) -> JobStatus:
        """Async ``jobs.cancel``."""
        return await self._request_json("POST", f"/v1/jobs/{quote(job_id, safe='')}/cancel")

    async def execute(self, job_id: str, plan_revision: int, idempotency_key: str) -> JobStatus:
        """Async ``jobs.execute`` — confirm one exact connector plan revision."""
        return await self._request_json(
            "POST",
            f"/v1/jobs/{quote(job_id, safe='')}/execute",
            json_body={"plan_revision": plan_revision},
            request_headers={"Idempotency-Key": require_connector_idempotency_key(idempotency_key)},
        )

    async def repair(
        self,
        job_id: str,
        plan_revision: int,
        recovery_attempt_ordinal: int,
        idempotency_key: str,
    ) -> JobStatus:
        """Async ``jobs.repair`` — repair one exact recovery-required attempt."""
        return await self._request_json(
            "POST",
            f"/v1/jobs/{quote(job_id, safe='')}/repair",
            json_body={
                "plan_revision": plan_revision,
                "recovery_attempt_ordinal": recovery_attempt_ordinal,
            },
            request_headers={"Idempotency-Key": require_connector_idempotency_key(idempotency_key)},
        )

    async def results(self, job_id: str) -> JobResults:
        """Async ``jobs.results`` — read + decode a terminal job's chunk refs.

        Reads every chunk that published a ref (a ``failed`` chunk still carries
        one with its SUCCESSFUL, already-billed siblings plus the per-item
        failures); only chunks with no ref are skipped. Raises ``RequestError``
        with code ``job_not_terminal`` on a non-terminal job, warns neutrally
        when fewer items are retrieved than ``total_items``, and warns distinctly
        when a chunk ref could not be decoded. See the sync
        :meth:`SIEClient.jobs.results` for the full contract.
        """
        refreshes = 0
        while True:
            job = await self.get(job_id)
            state = job.get("state")
            if state not in TERMINAL_JOB_STATES:
                msg = (
                    f"job {job_id} is {state!r}, not terminal; results are decodable only after the "
                    "job reaches a terminal state (succeeded/failed/suspended/cancelled)"
                )
                raise RequestError(msg, code=JOB_NOT_TERMINAL_ERROR_CODE, status_code=409)
            chunks = job_chunks(job)
            items = []
            try:
                for chunk in chunks:
                    ref = chunk.get("ref")
                    if not ref:
                        continue
                    raw = await self._read_ref(ref)
                    try:
                        items.extend(decode_chunk_bytes(raw))
                    except MalformedChunkError:
                        # Garbage bytes are a DECODE fault, not proof of failed
                        # publication/billing — confine it and flag it distinctly.
                        warnings.warn(
                            f"job {job_id} chunk (seq={chunk.get('seq')}) ref could not be decoded "
                            "(malformed bytes); its items are omitted from the results",
                            stacklevel=2,
                        )
            except RequestError as exc:
                refreshable = exc.status_code == 404 and exc.code == JOB_RESULT_NOT_FOUND_ERROR_CODE
                if refreshable and refreshes < JOB_RESULT_REF_MAX_REFRESHES:
                    refreshes += 1
                    continue
                raise
            dims = next((it["dims"] for it in items if it.get("dims")), None)
            retrieved = len(items)
            total_items = job.get("total_items")
            if total_items is not None and retrieved < total_items:
                # Neutral: state only what is known; do not assert a cause.
                warnings.warn(
                    f"job {job_id} results are incomplete: retrieved {retrieved} of {total_items} items",
                    stacklevel=2,
                )
            return {
                "job_id": job.get("id", job_id),
                "state": state,
                "total_items": total_items,
                "settled_credits": job.get("settled_credits"),
                "settled_credits_decimal": parse_credits_decimal(job.get("settled_credits_decimal")),
                "chunks": chunks,
                "retrieved": retrieved,
                "dims": dims,
                "items": items,
            }

    async def wait(
        self,
        job_id: str,
        *,
        timeout_s: float = 600.0,
        poll_s: float = 2.0,
        raise_on_failure: bool = False,
    ) -> JobStatus:
        """Poll until terminal, or return a connector plan at its stable planned phase.

        With ``raise_on_failure=True`` a non-successful terminal
        (``failed``/``suspended``/``cancelled``) raises :class:`JobFailedError`
        carrying the status doc's ``outcome``/``error_code``. The default is
        unchanged and back-compatible (see the sync :meth:`SIEClient.jobs.wait`).
        """
        deadline = time.monotonic() + timeout_s
        while True:
            job = await self.get(job_id)
            if job.get("phase") == "planned":
                return job
            state = job.get("state")
            if state in TERMINAL_JOB_STATES:
                if raise_on_failure and state != "succeeded":
                    outcome = job.get("outcome")
                    error_code = job.get("error_code")
                    reason = f" (outcome={outcome!r}, error_code={error_code!r})" if outcome or error_code else ""
                    msg = f"job {job_id} terminated {state!r}{reason}"
                    raise JobFailedError(
                        msg,
                        job_id=job.get("id", job_id),
                        state=state,
                        outcome=outcome,
                        error_code=error_code,
                    )
                return job
            if time.monotonic() >= deadline:
                msg = f"job {job_id} still {state!r} after {timeout_s:.0f}s"
                raise RequestError(msg, code="job_wait_timeout", status_code=504)
            await asyncio.sleep(poll_s)

    async def _read_ref(self, ref: str) -> bytes:
        """Retrieve a chunk's payload-store ref (local path or http(s) URL, POC).

        http(s) refs are fetched without the client's ``Authorization`` header.
        An exact gateway-origin capability ref receives the configured edge
        headers (for example Modal proxy auth); external refs remain bare. Ref
        redirects are never followed, so neither credential can reach a redirect
        target.
        """
        if ref.startswith(("http://", "https://")):
            timeout = aiohttp.ClientTimeout(total=self._c._timeout)
            headers = {"Accept": "application/octet-stream"}
            if self._c._base_url_headers and request_matches_base_url_origin(self._c._base_url, ref):
                headers.update(self._c._base_url_headers)
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.get(ref, headers=headers, allow_redirects=False) as resp,
            ):
                response = _AioResponse(resp.status, await resp.read(), resp.headers)
            if response.status_code >= HTTP_CLIENT_ERROR:
                handle_error(response)
            return response.content
        path = Path(ref)
        if await asyncio.to_thread(path.exists):
            return await asyncio.to_thread(path.read_bytes)
        msg = f"cannot retrieve payload-store ref {ref!r} (POC reads local-path and http(s) refs)"
        raise RequestError(msg, code="bad_ref", status_code=400)


class _AsyncConnections(_AsyncNamespace):
    """Async org-scoped connections — see :class:`SIEClient` ``.connections``."""

    def _base(self) -> str:
        if not self._c._control_plane_url:
            msg = "connections require control_plane_url on the client: SIEAsyncClient(..., control_plane_url=..., org=...)"
            raise ValueError(msg)
        if not self._c._org:
            msg = "connections require org on the client: SIEAsyncClient(..., org=...)"
            raise ValueError(msg)
        return f"{self._c._control_plane_url}/internal/orgs/{self._c._org}/connections"

    async def add(
        self,
        name: str,
        type: str,
        secret: str,
        *,
        source_schema: str | None = None,
        sink_schema: str | None = None,
    ) -> ConnectionCreated:
        """Async ``connections.add`` with optional PostgreSQL schema policy."""
        require_connection_name(name)
        body: dict[str, Any] = {"type": type, "name": name, "secret": secret}
        schema_policy = require_connection_schema_policy(type, source_schema, sink_schema)
        if schema_policy is not None:
            body["source_schema"], body["sink_schema"] = schema_policy
        return await self._request_json("POST", self._base(), json_body=body, include_base_url_headers=False)

    async def list(self) -> Sequence[Connection]:
        """Async ``connections.list`` (secrets redacted)."""
        data = await self._request_json("GET", self._base(), include_base_url_headers=False)
        if isinstance(data, dict):
            return data.get("connections", [])
        return data if isinstance(data, list) else []

    async def revoke(self, name: str) -> ConnectionRevoked:
        """Async ``connections.revoke``."""
        canonical_name = require_connection_name(name)
        return await self._request_json("DELETE", f"{self._base()}/{canonical_name}", include_base_url_headers=False)


# ---------------------------------------------------------------------------
# Files + batches namespaces — async variants of the sync
# namespaces; reuse the client's aiohttp session and bearer auth. Method
# names/args mirror `openai.files` / `openai.batches`.
# ---------------------------------------------------------------------------


class _AsyncFiles(_AsyncNamespace):
    """Async OpenAI-compatible Files API — see :class:`SIEClient` ``.files``."""

    async def upload(
        self,
        file: str | Path | bytes | bytearray | IO[bytes],
        *,
        purpose: str = "batch",
        filename: str | None = None,
    ) -> File:
        """Async ``files.upload`` (``POST /v1/files``)."""
        # resolve_upload does blocking path/file-like reads; off-load it so a
        # large upload does not stall the event loop.
        content, name = await asyncio.to_thread(resolve_upload, file, filename)
        query = urlencode({"purpose": purpose, "filename": name})
        try:
            response = await self._c._post(
                f"/v1/files?{query}",
                data=content,
                headers={"Accept": JSON_CONTENT_TYPE, "Content-Type": "application/jsonl"},
                timeout_s=max(self._c._timeout, 120.0),
            )
        except TimeoutError as e:
            msg = f"Request timed out: {e}"
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = f"Failed to connect to {self._c._base_url}: {e}"
            raise SIEConnectionError(msg) from e
        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)
        self._c._check_server_version(response)
        return response.json()

    async def create(
        self,
        *,
        file: str | Path | bytes | bytearray | IO[bytes],
        purpose: str = "batch",
    ) -> File:
        """OpenAI-exact alias for :meth:`upload` (``files.create(file=, purpose=)``)."""
        return await self.upload(file, purpose=purpose)

    async def retrieve(self, file_id: str) -> File:
        """Async ``files.retrieve`` (``GET /v1/files/{id}``)."""
        return await self._request_json("GET", f"/v1/files/{file_id}")

    async def list(
        self,
        *,
        after: str | None = None,
        limit: int | None = None,
        order: Literal["asc", "desc"] | None = None,
        purpose: str | None = None,
    ) -> Sequence[File]:
        """List the org's live files with OpenAI cursor/filter arguments."""
        page = await self.list_page(after=after, limit=limit, order=order, purpose=purpose)
        return page.get("data", [])

    async def list_page(
        self,
        *,
        after: str | None = None,
        limit: int | None = None,
        order: Literal["asc", "desc"] | None = None,
        purpose: str | None = None,
    ) -> FileList:
        """Return one file cursor page, including pagination metadata."""
        params = {
            key: value
            for key, value in {
                "after": after,
                "limit": limit,
                "order": order,
                "purpose": purpose,
            }.items()
            if value is not None
        }
        path = f"/v1/files?{urlencode(params)}" if params else "/v1/files"
        data = await self._request_json("GET", path)
        if isinstance(data, dict):
            return cast("FileList", data)
        files = data if isinstance(data, list) else []
        return {
            "object": "list",
            "data": files,
            "first_id": files[0].get("id") if files else None,
            "last_id": files[-1].get("id") if files else None,
            "has_more": False,
        }

    async def content(self, file_id: str) -> bytes:
        """Async ``files.content`` — download a file's raw bytes (``GET /v1/files/{id}/content``)."""
        try:
            response = await self._c._get(
                f"/v1/files/{file_id}/content",
                headers={"Accept": "application/jsonl"},
            )
        except TimeoutError as e:
            msg = f"Request timed out: {e}"
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = f"Failed to connect to {self._c._base_url}: {e}"
            raise SIEConnectionError(msg) from e
        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)
        return response.content

    async def delete(self, file_id: str) -> FileDeleted:
        """Async ``files.delete`` (``DELETE /v1/files/{id}``; additive OpenAI-parity)."""
        return await self._request_json("DELETE", f"/v1/files/{file_id}")


class _AsyncBatches(_AsyncNamespace):
    """Async OpenAI-compatible Batch API — see :class:`SIEClient` ``.batches``."""

    async def create(
        self,
        *,
        input_file_id: str,
        endpoint: str = "/v1/embeddings",
        completion_window: str = "24h",
        metadata: dict[str, Any] | None = None,
    ) -> Batch:
        """Async ``batches.create`` (``POST /v1/batches``)."""
        body: dict[str, Any] = {
            "input_file_id": input_file_id,
            "endpoint": endpoint,
            "completion_window": completion_window,
        }
        if metadata is not None:
            body["metadata"] = metadata
        return await self._request_json("POST", "/v1/batches", json_body=body, timeout_s=max(self._c._timeout, 120.0))

    async def retrieve(self, batch_id: str) -> Batch:
        """Async ``batches.retrieve`` (``GET /v1/batches/{id}``)."""
        return await self._request_json("GET", f"/v1/batches/{batch_id}")

    async def list(self, *, after: str | None = None, limit: int | None = None) -> Sequence[Batch]:
        """List the org's batches while preserving the historical sequence return."""
        page = await self.list_page(after=after, limit=limit)
        return page.get("data", [])

    async def list_page(self, *, after: str | None = None, limit: int | None = None) -> BatchList:
        """Return one batch cursor page, including pagination metadata."""
        params = {key: value for key, value in {"after": after, "limit": limit}.items() if value is not None}
        path = f"/v1/batches?{urlencode(params)}" if params else "/v1/batches"
        data = await self._request_json("GET", path)
        if isinstance(data, dict):
            return cast("BatchList", data)
        batches = data if isinstance(data, list) else []
        return {
            "object": "list",
            "data": batches,
            "first_id": batches[0].get("id") if batches else None,
            "last_id": batches[-1].get("id") if batches else None,
            "has_more": False,
        }

    async def cancel(self, batch_id: str) -> Batch:
        """Async ``batches.cancel`` (``POST /v1/batches/{id}/cancel``; additive OpenAI-parity)."""
        return await self._request_json("POST", f"/v1/batches/{batch_id}/cancel")
