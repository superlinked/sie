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
import copy
import json
import logging
import sys
import time
import warnings
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from inspect import signature
from pathlib import Path
from typing import IO, Any, Literal, cast, overload
from urllib.parse import urlencode, urlsplit

import aiohttp
from aiohttp.http_exceptions import LineTooLong
from typing_extensions import Self

from sie_sdk._msgpack import packb as pack_msgpack
from sie_sdk.audio import convert_item_audio
from sie_sdk.client._lora import (
    LORA_UNSET,
    UnsetLora,
    merge_runtime_lora_options,
)
from sie_sdk.decisions import build_decisions_body, check_decisions_response
from sie_sdk.documents import convert_item_document
from sie_sdk.files import resolve_upload
from sie_sdk.images import ImageLike, convert_item_images
from sie_sdk.jobs import (
    TERMINAL_JOB_STATES,
    MalformedChunkError,
    build_job_body,
    decode_chunk_bytes,
    job_chunks,
)
from sie_sdk.systemone import SYSTEM_ONE_OPTIONS, system_one_request, system_one_result
from sie_sdk.types import (
    Batch,
    BatchList,
    CapacityInfo,
    ChatCompletion,
    ChatCompletionChunk,
    ChatMessage,
    CostEstimate,
    DecisionBatchResult,
    DecisionInput,
    DecisionQuestion,
    DecisionResult,
    EncodeResult,
    ExtractResult,
    File,
    FileDeleted,
    FileList,
    GenerateChunk,
    GenerateGrammar,
    GenerateImage,
    GenerateResult,
    Item,
    JobResults,
    JobStatus,
    JobSubmitResult,
    ModelInfo,
    OutputType,
    PoolInfo,
    PoolSpec,
    Recommendation,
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

from ._generate_body import build_generate_body
from ._retry import (
    GenerationRetryState,
    IdempotentRetryState,
    next_generation_retry_delay,
    next_idempotent_retry_delay,
    parse_generate_result,
)
from ._shared import (
    DEFAULT_LEASE_RENEWAL_INTERVAL_S,
    DEFAULT_PROVISION_TIMEOUT_S,
    ESTIMATE_PATH,
    HTTP_CLIENT_ERROR,
    HTTP_SERVICE_UNAVAILABLE,
    JOB_NOT_TERMINAL_ERROR_CODE,
    JOB_RESULT_NOT_FOUND_ERROR_CODE,
    JOB_RESULT_REF_MAX_REFRESHES,
    JOB_RESULT_REF_MAX_RETRIES,
    JSON_CONTENT_TYPE,
    MODAL_CONTINUATION_MAX_HOPS,
    MODEL_REVISION_HEADER,
    MSGPACK_CONTENT_TYPE,
    RECOMMEND_PATH,
    REMOTE_HEADER,
    REQUEST_ID_HEADER,
    RESOURCE_EXHAUSTED_MAX_RETRIES,
    SDK_VERSION_HEADER,
    SERVER_VERSION_HEADER,
    SUBMIT_TIMEOUT_FLOOR_S,
    AcceptedRequest,
    attach_gateway_timing,
    attach_request_metadata,
    attempt_timeout_cap,
    basic_auth_header,
    build_chat_body,
    build_estimate_envelope,
    build_recommend_body,
    build_responses_body,
    check_base_url_headers_origin,
    check_header_value,
    check_request_path,
    check_version_skew,
    compute_oom_backoff,
    compute_retry_delay,
    continuation_deadline,
    continuation_timeout,
    convert_encode_item_for_wire,
    convert_score_images_for_wire,
    copy_base_url_headers,
    dump_json,
    environment_proxy,
    get_sdk_version,
    handle_error,
    is_transient_connect_error,
    is_transient_poll_error,
    join_base_url,
    modal_continuation_path,
    model_path,
    must_not_be_retried,
    next_stream_retry_delay,
    parse_cost_estimate,
    parse_encode_results,
    parse_extract_results,
    parse_gpu_param,
    parse_json_reply,
    parse_model_list,
    parse_request_metadata,
    parse_score_result,
    parse_terminal_json_object,
    parse_terminal_msgpack_object,
    path_segment,
    poll_retry_delay,
    pool_error_message,
    pool_renewal_path,
    pool_reply,
    pool_state,
    raise_for_accepted_response,
    raise_if_estimate_unroutable,
    raise_if_input_too_long,
    raise_if_model_load_failed,
    raise_if_not_success,
    read_timeout_message,
    request_matches_base_url_origin,
    request_under_base_url,
    resolve_api_key,
    resolve_base_url,
    resolve_timeouts,
    safe_label,
    split_base_url_credentials,
    sse_chunk_error,
    sse_chunk_raw_message,
    sse_headers,
    submit_retry_delay,
    transport_failure_message,
    url_cannot_be_sent,
    url_is_not_valid,
    valid_stream_request_id,
    validate_base_url,
    validate_base_url_credentials,
    validate_batch_result_count,
    validate_encode_traceparent,
    validate_generate_grammar,
    watch_message_data,
    websocket_matches_base_url_origin,
)
from ._sse import SSE_MAX_LINE_BYTES, SSECompletion, aiter_sse_payloads, decode_line
from .errors import (
    JobFailedError,
    PoolError,
    ProvisioningError,
    RequestError,
    ServerError,
    SIEConnectionError,
    SIEError,
)

logger = logging.getLogger(__name__)


class _PoolCreationInFlight:
    def __init__(self, future: asyncio.Future[None]) -> None:
        self.future = future
        # The lease renewal task that replaces this entry once the pool exists.
        self.renewal: asyncio.Task[None] | None = None


_PoolTaskEntry = asyncio.Task[None] | _PoolCreationInFlight


def _caller_cancelling() -> bool:
    """Whether a cancellation of the current task is pending.

    Python 3.11 and later count them with ``Task.cancelling()``. Python 3.10
    cannot tell, and this is always ``False`` there.
    """
    if sys.version_info >= (3, 11):
        task = asyncio.current_task()
        return task is not None and task.cancelling() > 0
    return False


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


# aiohttp raises `asyncio.TimeoutError`, which Python 3.10 keeps apart from the
# builtin `TimeoutError`; from 3.11 the two are the same class.
_TIMEOUT_ERRORS: tuple[type[BaseException], ...] = (TimeoutError, asyncio.TimeoutError)


class _RetryTooLateError(Exception):
    """A retry was not sent because its time limit passed first."""


@dataclass(frozen=True)
class _FinalAttempt:
    """The attempt sent after a capacity wait, which the server may accept and bill.

    Its waits for a concurrency slot and for a connection share one connect
    timeout (``connect_s``). Its answer then has one read timeout (``read_s``)
    after the later of the end of the budget and the moment it holds the
    slot, so no wait before sending shortens it.
    """

    budget_end: float
    connect_s: float
    read_s: float
    gpu: str | None

    def timeout(self, timeout: aiohttp.ClientTimeout, *, waited_s: float) -> aiohttp.ClientTimeout:
        """``timeout`` for the attempt once it holds the slot, after ``waited_s`` waiting for it.

        aiohttp reads a limit of 0 as no limit, so the connect phase keeps at
        least 1 ms.
        """
        connect_s = max(self.connect_s - waited_s, 0.001)
        answer_s = max(self.budget_end - time.monotonic(), 0.0) + self.read_s
        sock_connect = connect_s if timeout.sock_connect is None else min(timeout.sock_connect, connect_s)
        return aiohttp.ClientTimeout(
            total=connect_s + answer_s,
            connect=connect_s,
            sock_connect=sock_connect,
            sock_read=timeout.sock_read,
        )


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
# ECONNRESET). `ClientOSError` is also the base of the connect-phase errors.
_RETRYABLE_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    aiohttp.ServerDisconnectedError,
    aiohttp.ClientPayloadError,
    aiohttp.ClientOSError,
    ConnectionResetError,
)

# Timeouts after the request may have reached the server: never retried.
# Call-site `except` order: `_CONNECT_PHASE_ERRORS` →
# `_RETRYABLE_TRANSPORT_ERRORS` → `_SENT_REQUEST_TIMEOUT_ERRORS` →
# `(ClientError, OSError)` (first-match routing requires most-specific first).
_SENT_REQUEST_TIMEOUT_ERRORS: tuple[type[BaseException], ...] = (
    *_TIMEOUT_ERRORS,
    aiohttp.ServerTimeoutError,
)


def _failure_summary(error: BaseException) -> str:
    """How a failed call's message starts. Only a connect-phase error means that there was no connection."""
    return "Failed to connect" if isinstance(error, _CONNECT_PHASE_ERRORS) else "Request failed"


_LEASE_RENEWAL_MAX_RETRIES = 5

# Slow enough for a poor connection, and it ends an upload to a server that no longer reads.
_UPLOAD_MIN_BYTES_PER_S = 64 * 1024

# An idle connection is given up before the server closes it: uvicorn does so
# after 5 s, common proxies after 60 s or more. A request that is sent while the
# server closes its connection is lost, and a generation is not sent again.
_KEEPALIVE_TIMEOUT_S = 4.0

# Per-task retry counts keyed by client. Each update stores a new mapping, so
# a task spawned from this context never shares counts with its parent. The
# mapping holds each client weakly: a collected client's entry goes away with
# it, in every copy, so it neither accumulates nor reaches a later client that
# Python gives the same `id`.
_LAST_RETRY_COUNTS: contextvars.ContextVar[weakref.WeakKeyDictionary[SIEAsyncClient, int] | None] = (
    contextvars.ContextVar("sie_sdk_async_last_retry_counts", default=None)
)
# Per-task model revisions keyed by client, stored like the retry counts.
_LAST_MODEL_REVISIONS: contextvars.ContextVar[weakref.WeakKeyDictionary[SIEAsyncClient, str | None] | None] = (
    contextvars.ContextVar("sie_sdk_async_last_model_revisions", default=None)
)


async def _aiter_text_lines(content: aiohttp.StreamReader) -> AsyncIterator[str]:
    """Decode an aiohttp byte ``StreamReader`` into newline-stripped text lines.

    aiohttp async-iterates ``content`` as byte chunks split on newline
    boundaries (each includes the trailing newline). We split them at a lone CR
    too, decode UTF-8 and strip the line ending, so the SSE parser sees the
    same lines as from the sync client's ``iter_text_lines``. A line longer
    than aiohttp accepts raises :class:`RequestError` instead of aiohttp's own
    error.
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
        for line in raw.splitlines():
            yield decode_line(line)


def _proxy_arguments(url: str) -> dict[str, Any]:
    """The aiohttp arguments that send a request for ``url`` through the environment's proxy, if it names one."""
    proxy = environment_proxy(url)
    if proxy is None:
        return {}
    address, credentials = proxy
    if credentials is None:
        return {"proxy": address}
    return {"proxy": address, "proxy_auth": aiohttp.BasicAuth(*credentials, encoding="utf-8")}


async def _close_session(session: aiohttp.ClientSession) -> None:
    """Close a session whose event loop has ended."""
    with contextlib.suppress(Exception):
        await session.close()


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
            A path in it is kept: with ``"https://host/sie"`` requests go to
            ``https://host/sie/v1/...``. A base URL with a query or a fragment
            is refused. Userinfo in it, as in ``https://user:pass@host``, is
            sent as Basic auth to that origin. It cannot be combined with an
            API key, and a login that holds ``:`` is refused.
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
            Serverless origin while ``SIE_BASE_URL`` is unset. Pass ``""`` to send
            no API key, which also turns off ``SIE_API_KEY``. Userinfo in
            ``base_url`` is still sent as Basic auth. With userinfo in
            ``base_url`` and ``api_key`` omitted, a ``SIE_API_KEY`` that
            applies to its origin is refused at construction.
        gpu: GPU type for requests (e.g., "l4", "a100-80gb"). Can be overridden per-call.
        options: Options dict for requests. Merged with per-call options (per-call wins).
        pool: Resource pool spec for isolated capacity. Created lazily on first request.
            Format: {"name": "pool-name", "gpus": {"l4": 2, "a100-40gb": 1}}.
        base_url_headers: Optional additional headers for the configured gateway
            origin. Values are copied at construction and never forwarded to an
            external payload-store reference or redirect target. Same-origin
            capability refs receive only these edge headers.
        connect_timeout_s: Seconds allowed to establish a connection (default:
            10). A connection that cannot be established is retried under
            ``wait_for_capacity``.
        read_timeout_s: Seconds to wait for response data once a request is
            sent (default: 180, longer than the gateway's default 120 s
            request deadline and than the 150 s after which the server
            redirects a long request to its result). A read timeout is never
            retried, because the server may still be processing the request.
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
        base_url_headers: Mapping[str, str] | None = None,
        connect_timeout_s: float | None = None,
        read_timeout_s: float | None = None,
        remote: Literal["forbid"] | None = None,
    ) -> None:
        base_url = resolve_base_url(base_url, api_key)
        api_key = resolve_api_key(api_key, base_url)
        # Normalize base_url (remove trailing slash)
        validate_base_url(base_url)
        validate_base_url_credentials(base_url, api_key)
        # The spec is copied before it is checked, and the copy is kept, so a
        # later change to the caller's dict cannot reach the server.
        pool = copy.deepcopy(pool)
        # A spec without a name is refused below, with its own message.
        if pool is not None and "name" in pool:
            path_segment(pool["name"], "pool name")
            # The name is also sent as the X-SIE-Pool header.
            check_header_value(pool["name"], "pool name")
        self._base_url = base_url.rstrip("/")
        self._request_base_url, self._base_url_auth = split_base_url_credentials(self._base_url)
        self._proxy = _proxy_arguments(self._base_url)
        self._base_url_headers = copy_base_url_headers(base_url_headers)
        if self._base_url_headers:
            check_base_url_headers_origin(self._base_url)
        self._connect_timeout, self._timeout = resolve_timeouts(timeout_s, connect_timeout_s, read_timeout_s)
        self._default_gpu = gpu
        self._default_options = options
        self._api_key = api_key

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
        self._max_concurrency = max_concurrency
        self._semaphore: asyncio.Semaphore | None = (
            asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None
        )
        self._session: aiohttp.ClientSession | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closing_session: asyncio.Task[None] | None = None
        self._closed = False

        # First-class batch surface.
        self.jobs = _AsyncJobs(self)
        # OpenAI-compatible Files + Batches surface — a
        # `base_url` swap makes an `openai` batch caller work unchanged.
        self.files = _AsyncFiles(self)
        self.batches = _AsyncBatches(self)

    def _use_running_loop(self) -> None:
        """Move the client to the running event loop if its last call was on another one.

        A session, a lock and a task belong to one loop, so a call after
        ``asyncio.run()`` has ended starts with new ones. A client that another
        thread's running loop uses is not moved.
        """
        loop = asyncio.get_running_loop()
        previous = self._loop
        if previous is loop or self._closed:
            return
        if previous is not None:
            if previous.is_running():
                msg = "This client is in use on another running event loop. Create one client per event loop."
                raise SIEError(msg)
            self._pools_lock = asyncio.Lock()
            self._pool_lock = asyncio.Lock()
            if self._max_concurrency is not None:
                self._semaphore = asyncio.Semaphore(self._max_concurrency)
            self._pool_created = False
            self._lease_renewal_task = None
            self._pools = {
                name: asyncio.create_task(self._pool_lease_renewal_loop(name), name=f"pool-lease-{name}")
                for name, entry in self._pools.items()
                if isinstance(entry, asyncio.Task)
            }
            if self._session is not None:
                self._closing_session = asyncio.create_task(_close_session(self._session))
                self._session = None
        self._loop = loop

    def _ensure_session(self) -> aiohttp.ClientSession:
        """Lazily create the aiohttp session on first use (requires a running loop)."""
        if self._session is None:
            connector = aiohttp.TCPConnector(
                limit=self._max_connections,
                limit_per_host=self._max_connections,
                keepalive_timeout=_KEEPALIVE_TIMEOUT_S,
                enable_cleanup_closed=True,
            )
            # No session base_url: aiohttp before 3.11 refuses one with a path,
            # and later releases drop that path. Requests are joined by
            # :meth:`_url` instead.
            self._session = aiohttp.ClientSession(
                connector=connector,
                # UTF-8, as httpx encodes the sync client's Basic auth.
                auth=aiohttp.BasicAuth(*self._base_url_auth, encoding="utf-8") if self._base_url_auth else None,
                timeout=aiohttp.ClientTimeout(total=self._timeout, sock_connect=self._connect_timeout),
                headers=self._headers,
                json_serialize=dump_json,
            )
        return self._session

    def _url(self, path: str) -> str:
        """The URL a request for ``path`` goes to (see :func:`join_base_url`).

        It never holds the base URL's userinfo, which the session sends as
        Basic auth, and a relative path must pass :func:`check_request_path`.
        """
        if not urlsplit(path).scheme:
            check_request_path(path)
        return join_base_url(self._request_base_url, path)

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
        through ``asyncio.gather``) records its count in that task only. A
        ``GET`` or ``DELETE`` that aiohttp itself sends again after a lost
        connection is not counted.
        """
        counts = _LAST_RETRY_COUNTS.get()
        return counts.get(self, 0) if counts else 0

    @property
    def last_model_revision(self) -> str | None:
        """Return the deployed execution revision observed on the latest call awaited in this task.

        Tracked per asyncio context, like :attr:`last_retry_count`. The value
        is the ``X-SIE-Model-Revision`` header, with the same meaning as the
        sync client's property: on a gateway buffered response it is the
        lowercase 64-hex executed bundle/config SHA-256, not the catalog's
        weights revision. It is ``None`` when the header is absent, including
        gateway SSE, whose headers precede the terminal execution evidence.
        """
        revisions = _LAST_MODEL_REVISIONS.get()
        return revisions.get(self) if revisions else None

    def _set_model_revision(self, value: str | None) -> None:
        revisions = weakref.WeakKeyDictionary(_LAST_MODEL_REVISIONS.get() or {})
        revisions[self] = value
        _LAST_MODEL_REVISIONS.set(revisions)

    def _set_retry_count(self, value: int) -> None:
        counts = weakref.WeakKeyDictionary(_LAST_RETRY_COUNTS.get() or {})
        counts[self] = value
        _LAST_RETRY_COUNTS.set(counts)

    def _reset_retry_count(self) -> None:
        """Begin a public call."""
        self._use_running_loop()
        self._set_retry_count(0)
        self._set_model_revision(None)

    def _record_retry(self) -> None:
        self._set_retry_count(self.last_retry_count + 1)

    def _attempt_timeout(
        self, remaining: float, read_timeout_s: float | None = None, *, final_attempt: bool = False
    ) -> aiohttp.ClientTimeout:
        """Timeouts for one attempt, capped by the remaining provision budget.

        An explicit per-call ``read_timeout_s`` is honoured as given. See
        :func:`attempt_timeout_cap` for the final attempt.
        """
        cap = attempt_timeout_cap(remaining, final_attempt=final_attempt)
        read = read_timeout_s if read_timeout_s is not None else min(self._timeout, cap)
        return aiohttp.ClientTimeout(
            total=max(remaining, read),
            connect=read,
            sock_connect=min(self._connect_timeout, cap),
            sock_read=read,
        )

    def _file_timeout(self, read_s: float, *, upload_bytes: int = 0) -> aiohttp.ClientTimeout:
        """Timeouts for a file body: one for each read, as in the sync client.

        aiohttp has none for a write, so an upload also gets one for the whole,
        in which it must reach ``_UPLOAD_MIN_BYTES_PER_S``.
        """
        total = read_s + upload_bytes / _UPLOAD_MIN_BYTES_PER_S if upload_bytes else None
        return aiohttp.ClientTimeout(total=total, connect=read_s, sock_connect=self._connect_timeout, sock_read=read_s)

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

    async def _acquire_slot(self, timeout_s: float) -> bool:
        """Take a concurrency slot, if configured; ``False`` when none frees in time.

        ``asyncio.wait_for`` is not used: before Python 3.12 it drops a
        cancellation that arrives just as the slot is taken, and the request
        would still be sent.
        """
        semaphore = self._semaphore
        if semaphore is None:
            return True
        acquired = asyncio.ensure_future(semaphore.acquire())
        try:
            await asyncio.wait({acquired}, timeout=timeout_s)
        except asyncio.CancelledError:
            if not acquired.cancel():
                semaphore.release()
            raise
        return not acquired.cancel()

    def _release_slot(self) -> None:
        if self._semaphore is not None:
            self._semaphore.release()

    @contextlib.asynccontextmanager
    async def _retry_slot(self, retry_by: float) -> AsyncIterator[None]:
        """Hold a concurrency slot for a retry, and count the retry.

        Raises :class:`_RetryTooLateError`, so that nothing is sent, when no slot
        frees by ``retry_by`` or that time has passed.
        """
        if not await self._acquire_slot(retry_by - time.monotonic()):
            raise _RetryTooLateError
        try:
            if time.monotonic() > retry_by:
                raise _RetryTooLateError
            self._record_retry()
            yield
        finally:
            self._release_slot()

    @contextlib.asynccontextmanager
    async def _attempt_slot(
        self, timeout: aiohttp.ClientTimeout, final: _FinalAttempt | None
    ) -> AsyncIterator[aiohttp.ClientTimeout]:
        """Hold a concurrency slot for one attempt, and yield the attempt's timeouts.

        A final attempt (see :class:`_FinalAttempt`) waits for the slot only
        within its connect timeout. If none frees it raises
        :class:`ProvisioningError` without sending. Its timeouts are measured
        once it holds the slot. Any other attempt waits as long as it takes and
        keeps ``timeout``.
        """
        if final is None:
            async with self._throttle():
                yield timeout
            return
        started = time.monotonic()
        if not await self._acquire_slot(final.connect_s):
            msg = (
                f"No concurrency slot became free within the connect timeout ({final.connect_s:.1f}s), "
                "so the final attempt was not sent"
            )
            raise ProvisioningError(msg, gpu=final.gpu)
        try:
            yield final.timeout(timeout, waited_s=time.monotonic() - started)
        finally:
            self._release_slot()

    def _final_attempt(
        self,
        start_time: float,
        budget_s: float,
        read_timeout_s: float | None = None,
        *,
        gpu: str | None,
        final_attempt: bool,
    ) -> _FinalAttempt | None:
        """The attempt's limits if it is the final one (see :class:`_FinalAttempt`), else ``None``."""
        if not final_attempt:
            return None
        return _FinalAttempt(
            budget_end=start_time + budget_s,
            connect_s=self._connect_timeout,
            read_s=read_timeout_s if read_timeout_s is not None else self._timeout,
            gpu=gpu,
        )

    async def _post(
        self,
        url: str,
        *,
        data: bytes | None = None,
        json_data: Any = None,
        headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
        client_timeout: aiohttp.ClientTimeout | None = None,
        traceparent: str | None = None,
        final: _FinalAttempt | None = None,
        retry_by: float | None = None,
    ) -> _AioResponse:
        """``POST`` once. ``retry_by`` marks a retry that must be sent by that
        ``time.monotonic()`` value (see :meth:`_retry_slot`); it cannot be
        combined with ``final``.
        """
        kw: dict[str, Any] = {}
        if data is not None:
            kw["data"] = data
        if json_data is not None:
            kw["json"] = json_data
        request_headers = self._headers_for_request(url, headers, traceparent=traceparent)
        if request_headers:
            kw["headers"] = request_headers
        if client_timeout is not None:
            kw["timeout"] = client_timeout
        elif timeout_s is not None:
            kw["timeout"] = aiohttp.ClientTimeout(total=timeout_s)
        kw["allow_redirects"] = False
        kw.update(self._proxy)
        if final is None or "timeout" not in kw:
            slot = self._throttle() if retry_by is None else self._retry_slot(retry_by)
            async with slot, self._ensure_session().post(self._url(url), **kw) as resp:
                body = await resp.read()
                return _AioResponse(resp.status, body, resp.headers)
        async with (
            self._attempt_slot(kw.pop("timeout"), final) as attempt_timeout,
            self._ensure_session().post(self._url(url), timeout=attempt_timeout, **kw) as resp,
        ):
            body = await resp.read()
            return _AioResponse(resp.status, body, resp.headers)

    async def _get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        client_timeout: aiohttp.ClientTimeout | None = None,
    ) -> _AioResponse:
        kw: dict[str, Any] = {}
        request_headers = self._headers_for_request(url, headers)
        if request_headers:
            kw["headers"] = request_headers
        if client_timeout is not None:
            kw["timeout"] = client_timeout
        kw["allow_redirects"] = False
        kw.update(self._proxy)

        async def fetch() -> _AioResponse:
            async with self._ensure_session().get(self._url(url), **kw) as resp:
                body = await resp.read()
                return _AioResponse(resp.status, body, resp.headers)

        async with self._throttle():
            try:
                return await fetch()
            except aiohttp.ClientPayloadError:
                # aiohttp itself repeats a GET once, but not after the headers have arrived.
                self._record_retry()
                return await fetch()

    async def _delete(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> _AioResponse:
        kw: dict[str, Any] = {}
        request_headers = self._headers_for_request(url, headers)
        if request_headers:
            kw["headers"] = request_headers
        kw["allow_redirects"] = False
        kw.update(self._proxy)
        async with self._throttle(), self._ensure_session().delete(self._url(url), **kw) as resp:
            body = await resp.read()
            return _AioResponse(resp.status, body, resp.headers)

    def _headers_for_request(
        self,
        url: str,
        headers: Mapping[str, str] | None,
        *,
        traceparent: str | None = None,
    ) -> dict[str, str]:
        """Build detached request headers with exact-origin edge credentials."""
        merged = dict(headers or {})
        if self._base_url_headers and request_matches_base_url_origin(self._base_url, url):
            merged.update(self._base_url_headers)
        if traceparent is not None and request_matches_base_url_origin(self._base_url, url):
            merged = {
                name: value for name, value in merged.items() if name.lower() not in {"traceparent", "tracestate"}
            }
            merged["traceparent"] = traceparent
        return merged

    def _check_server_version(self, response: _AioResponse) -> None:
        revision = response.headers.get(MODEL_REVISION_HEADER)
        self._set_model_revision(revision if isinstance(revision, str) and revision else None)
        if SIEAsyncClient._version_warning_logged:
            return
        server_version = response.headers.get(SERVER_VERSION_HEADER)
        if not server_version:
            return
        sdk_version = self._headers.get(SDK_VERSION_HEADER, "unknown")
        warning = check_version_skew(sdk_version, server_version)
        if warning:
            # The warning quotes the server's version header.
            logger.warning("%s", safe_label(warning))
            SIEAsyncClient._version_warning_logged = True

    async def _follow_modal_continuations(
        self,
        response: _AioResponse,
        *,
        start_time: float,
        budget_s: float,
        accept: str = JSON_CONTENT_TYPE,
        traceparent: str | None = None,
        read_timeout_s: float | None = None,
        final_attempt: bool = False,
        accepted: AcceptedRequest | None,
    ) -> _AioResponse:
        """Consume bounded same-origin Modal 303 result URLs without replaying POST.

        Each fetch uses GET with the attempt's read timeout (``read_timeout_s``,
        else the client's), for at most :data:`MODAL_CONTINUATION_MAX_HOPS`
        hops, and no fetch is made or waited for past one deadline (see
        :func:`continuation_deadline`). Before any capacity wait that deadline
        is the end of the budget. ``final_attempt`` marks the attempt sent
        right after a capacity wait: the server has accepted it, so its result
        is fetched until one read timeout after the later of the end of the
        budget and the arrival of the 303 that started the continuation. A
        deadline that runs out, between fetches, while a fetch waits for a
        concurrency slot or during a fetch, raises :class:`ProvisioningError`.
        Any other timeout raises :class:`SIEConnectionError`.

        ``accepted`` describes a non-idempotent request. An error in a
        response that came back through a continuation is then raised as
        final (see :func:`raise_for_accepted_response`), so no retry ladder
        sends the POST again. An idempotent call passes ``None``, and the
        response goes back to its ladder, which may send the request again.
        The argument has no default, so a new caller has to choose.
        """
        read_s = read_timeout_s if read_timeout_s is not None else self._timeout
        # Set by the first redirect, so a response that is not one reads no clock.
        deadline: float | None = None
        hops = 0
        repeated = False
        while hops < MODAL_CONTINUATION_MAX_HOPS:
            path = modal_continuation_path(self._base_url, response)
            if path is None:
                if hops and accepted is not None:
                    raise_for_accepted_response(response, accepted)
                return response
            now = time.monotonic()
            if deadline is None:
                deadline = continuation_deadline(
                    start_time=start_time,
                    budget_s=budget_s,
                    redirected_at=now,
                    read_s=read_s,
                    final_attempt=final_attempt,
                )
            left = deadline - now
            if left <= 0:
                raise continuation_timeout(budget_s, read_s, final_attempt=final_attempt)
            semaphore = self._semaphore
            if semaphore is not None:
                # Waiting for a concurrency slot counts against the deadline.
                try:
                    await asyncio.wait_for(semaphore.acquire(), timeout=left)
                except _TIMEOUT_ERRORS as exc:
                    raise continuation_timeout(budget_s, read_s, final_attempt=final_attempt) from exc
            try:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise continuation_timeout(budget_s, read_s, final_attempt=final_attempt)
                async with self._ensure_session().get(
                    self._url(path),
                    headers=self._headers_for_request(path, {"Accept": accept}, traceparent=traceparent),
                    timeout=self._attempt_timeout(left, min(read_s, left)),
                    allow_redirects=False,
                    **self._proxy,
                ) as raw:
                    content = await raw.read()
                    response = _AioResponse(raw.status, content, raw.headers)
            except _TIMEOUT_ERRORS as exc:
                if time.monotonic() >= deadline:
                    raise continuation_timeout(budget_s, read_s, final_attempt=final_attempt) from exc
                msg = f"Failed to retrieve the in-flight generation result: {type(exc).__name__}"
                raise SIEConnectionError(msg) from exc
            except (aiohttp.ClientError, OSError) as exc:
                # As in :meth:`_get`, a cut body is what aiohttp does not repeat itself.
                if isinstance(exc, aiohttp.ClientPayloadError) and not repeated:
                    repeated = True
                    self._record_retry()
                    continue
                msg = f"Failed to retrieve the in-flight generation result: {type(exc).__name__}"
                raise SIEConnectionError(msg) from exc
            finally:
                if semaphore is not None:
                    semaphore.release()
            hops += 1
            repeated = False
        if modal_continuation_path(self._base_url, response) is not None:
            msg = f"Provisioning result remained in flight after {MODAL_CONTINUATION_MAX_HOPS} continuation hops"
            raise ProvisioningError(msg)
        if accepted is not None:
            raise_for_accepted_response(response, accepted)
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
            logger.info("Creating pool '%s'", safe_label(pool_name))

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
                msg = transport_failure_message(
                    e,
                    "POST",
                    self._base_url,
                    "/v1/pools",
                    summary=f"Failed to create pool '{safe_label(pool_name)}': connection error",
                )
                raise SIEConnectionError(msg) from e

            if not 200 <= response.status_code < 300:
                error_msg = pool_error_message(response)
                msg = f"Failed to create pool '{safe_label(pool_name)}': {error_msg}"
                raise PoolError(msg, pool_name=pool_name)

            # Pool created successfully
            data = pool_reply(response)
            if data is None:
                msg = f"Failed to create pool '{safe_label(pool_name)}': the reply is not a JSON object"
                raise PoolError(msg, pool_name=pool_name)
            state = pool_state(data)
            logger.info("Pool '%s' created with state '%s'", safe_label(pool_name), safe_label(state))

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
        logger.debug("Started lease renewal task for pool '%s'", safe_label(self._pool_spec["name"]))

    async def _lease_renewal_loop(self) -> None:
        """Async task loop to renew pool lease."""
        if self._pool_spec is None:
            return

        pool_name = self._pool_spec["name"]
        renew_path = pool_renewal_path(pool_name)
        if renew_path is None:
            return

        while True:
            try:
                await asyncio.sleep(DEFAULT_LEASE_RENEWAL_INTERVAL_S)
            except asyncio.CancelledError:
                logger.debug("Lease renewal task cancelled for pool '%s'", safe_label(pool_name))
                return
            last_error: Exception | None = None
            for attempt in range(_LEASE_RENEWAL_MAX_RETRIES):
                try:
                    response = await self._post(
                        renew_path,
                        headers={"Accept": JSON_CONTENT_TYPE},
                    )
                    if response.status_code >= HTTP_CLIENT_ERROR:
                        logger.warning(
                            "Failed to renew lease for pool '%s': HTTP %d (attempt %d/%d)",
                            safe_label(pool_name),
                            response.status_code,
                            attempt + 1,
                            _LEASE_RENEWAL_MAX_RETRIES,
                        )
                        if must_not_be_retried(response):
                            break
                    else:
                        logger.debug("Renewed lease for pool '%s'", safe_label(pool_name))
                        break
                except asyncio.CancelledError:
                    logger.debug("Lease renewal task cancelled for pool '%s'", safe_label(pool_name))
                    return
                except (aiohttp.ClientError, OSError) as e:
                    last_error = e
                    logger.warning(
                        "Error renewing lease for pool '%s': %s (attempt %d/%d)",
                        safe_label(pool_name),
                        type(e).__name__,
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
                        safe_label(pool_name),
                        type(last_error).__name__,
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
        self._reset_retry_count()
        path_segment(name, "pool name")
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
                logger.debug("Pool '%s' creation already in flight", safe_label(name))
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

        try:
            logger.info(
                "Creating/updating pool '%s' with gpus=%s, gpu_caps=%s, bundle=%s",
                safe_label(name),
                safe_label(str(gpus)),
                safe_label(str(gpu_caps)),
                safe_label(str(bundle)),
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
                msg = transport_failure_message(
                    e,
                    "POST",
                    self._base_url,
                    "/v1/pools",
                    summary=f"Failed to create pool '{safe_label(name)}': connection error",
                )
                raise SIEConnectionError(msg) from e

            if not 200 <= response.status_code < 300:
                msg = f"Failed to create pool '{safe_label(name)}': {pool_error_message(response)}"
                raise PoolError(msg, pool_name=name)

            data = pool_reply(response)
            if data is None:
                msg = f"Failed to create pool '{safe_label(name)}': the reply is not a JSON object"
                raise PoolError(msg, pool_name=name)
            state = pool_state(data)
            logger.info("Pool '%s' created/updated with state '%s'", safe_label(name), safe_label(state))

            # Start lease renewal task for this pool if this client is not
            # already tracking it. Repeated create_pool calls intentionally still
            # POST so callers can update gpus/gpu_caps on the gateway.
            if reserved_slot and creation is not None:
                await self._start_pool_lease_renewal(name, creation)
        except BaseException as e:
            # Once the slot is reserved, any error, cancellation included,
            # clears it and fails the callers waiting on it, so none of them
            # and no later create_pool or delete_pool waits forever. Nothing
            # awaits between the check and the pop, so the lock is not taken:
            # waiting for it could be cancelled before the callers are failed.
            if reserved_slot and creation is not None:
                if self._pools.get(name) is creation:
                    self._pools.pop(name, None)
                _fail_pool_creation(creation.future, e)
            raise
        if reserved_slot and creation is not None:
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
                creation.renewal = task
            else:
                return
        logger.debug("Started lease renewal task for pool '%s'", safe_label(pool_name))

    async def _pool_lease_renewal_loop(self, pool_name: str) -> None:
        """Async task loop to renew pool lease."""
        renew_path = pool_renewal_path(pool_name)
        if renew_path is None:
            return
        while True:
            try:
                await asyncio.sleep(DEFAULT_LEASE_RENEWAL_INTERVAL_S)
            except asyncio.CancelledError:
                logger.debug("Lease renewal task cancelled for pool '%s'", safe_label(pool_name))
                return
            last_error: Exception | None = None
            for attempt in range(_LEASE_RENEWAL_MAX_RETRIES):
                try:
                    response = await self._post(
                        renew_path,
                        headers={"Accept": JSON_CONTENT_TYPE},
                    )
                    if response.status_code >= HTTP_CLIENT_ERROR:
                        logger.warning(
                            "Failed to renew lease for pool '%s': HTTP %d (attempt %d/%d)",
                            safe_label(pool_name),
                            response.status_code,
                            attempt + 1,
                            _LEASE_RENEWAL_MAX_RETRIES,
                        )
                        if must_not_be_retried(response):
                            break
                    else:
                        logger.debug("Renewed lease for pool '%s'", safe_label(pool_name))
                        break
                except asyncio.CancelledError:
                    logger.debug("Lease renewal task cancelled for pool '%s'", safe_label(pool_name))
                    return
                except (aiohttp.ClientError, OSError) as e:
                    last_error = e
                    logger.warning(
                        "Error renewing lease for pool '%s': %s (attempt %d/%d)",
                        safe_label(pool_name),
                        type(e).__name__,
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
                        safe_label(pool_name),
                        type(last_error).__name__,
                    )

    async def get_pool(self, name: str | None = None) -> PoolInfo | None:
        """Get information about a pool.

        Args:
            name: Pool name to look up. If None, uses the legacy constructor pool.

        Returns:
            PoolInfo if pool exists, None otherwise.
        """
        # Determine pool name (new API or legacy)
        self._reset_retry_count()
        if name is not None:
            pool_name = name
        elif self._pool_spec is not None:
            pool_name = self._pool_spec["name"]
        else:
            return None

        try:
            response = await self._get(
                f"/v1/pools/{path_segment(pool_name, 'pool name')}",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except (aiohttp.ClientError, OSError) as e:
            msg = transport_failure_message(
                e,
                "GET",
                self._base_url,
                f"/v1/pools/{pool_name}",
                summary=f"Failed to get pool '{safe_label(pool_name)}': connection error",
            )
            raise SIEConnectionError(msg) from e

        if response.status_code == 404:
            return None

        if not 200 <= response.status_code < 300:
            error_msg = pool_error_message(response)
            msg = f"Failed to get pool '{safe_label(pool_name)}': {error_msg}"
            raise PoolError(msg, pool_name=pool_name)

        data = pool_reply(response)
        if data is None:
            msg = f"Failed to get pool '{safe_label(pool_name)}': the reply is not a JSON object"
            raise PoolError(msg, pool_name=pool_name)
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
        self._reset_retry_count()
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
            try:
                await asyncio.shield(entry.future)
            except asyncio.CancelledError:
                # A cancelled caller sends no DELETE. Python 3.11 and later
                # count the cancellations requested for this task. On 3.10,
                # the shield keeps the creation running, so its future is
                # cancelled only when the creation was, but a caller
                # cancelled in the same step as the creation cannot be told
                # apart.
                if sys.version_info >= (3, 11):
                    if _caller_cancelling():
                        raise
                elif not entry.future.cancelled():
                    raise
            except Exception:  # noqa: BLE001, S110 - a creation's own failure, of any type, does not stop the delete
                pass
            # Only the entry of the creation waited on is removed: the
            # creation itself or the renewal task it started. A creation that
            # began once that one settled keeps its entry.
            async with self._pools_lock:
                current_entry = self._pools.get(pool_name)
                if current_entry is not None and (current_entry is entry or current_entry is entry.renewal):
                    self._pools.pop(pool_name)
                    entry = current_entry
                else:
                    entry = None

        if isinstance(entry, asyncio.Task):
            entry.cancel()
            try:
                await entry
            except asyncio.CancelledError:
                pass

        # Also handle legacy pool cleanup if this is the legacy pool
        if self._pool_spec is not None and pool_name == self._pool_spec.get("name"):
            await self._cleanup_pool()

        # A lease renewal task returns when cancelled, so a cancellation of
        # this caller while it stopped one, for this pool or the legacy pool,
        # can come back as a normal return. A cancelled caller sends no
        # DELETE. A stale count, from a cancellation suppressed without
        # Task.uncancel(), fails closed: no DELETE, and the lease expires.
        if _caller_cancelling():
            raise asyncio.CancelledError

        try:
            response = await self._delete(
                f"/v1/pools/{path_segment(pool_name, 'pool name')}",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except (aiohttp.ClientError, OSError) as e:
            msg = transport_failure_message(
                e,
                "DELETE",
                self._base_url,
                f"/v1/pools/{pool_name}",
                summary=f"Failed to delete pool '{safe_label(pool_name)}': connection error",
            )
            raise SIEConnectionError(msg) from e

        if response.status_code == 404:
            if self._pool_spec is not None and pool_name == self._pool_spec.get("name"):
                self._pool_created = False
            return False

        if not 200 <= response.status_code < 300:
            error_msg = pool_error_message(response)
            msg = f"Failed to delete pool '{safe_label(pool_name)}': {error_msg}"
            raise PoolError(msg, pool_name=pool_name)

        if self._pool_spec is not None and pool_name == self._pool_spec.get("name"):
            self._pool_created = False
        logger.info("Deleted pool '%s'", safe_label(pool_name))
        return True

    async def close(self) -> None:
        """Close the HTTP session and cleanup pool resources."""
        await self._cleanup_all_pools()
        closing = self._closing_session
        # A task of another event loop cannot be awaited here.
        if closing is not None and closing.get_loop() is asyncio.get_running_loop():
            await asyncio.wait({closing})
        self._closing_session = None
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
        self._reset_retry_count()
        validate_encode_traceparent(traceparent)
        # Track if single item was passed
        single_item = not isinstance(items, list)
        items_list = [items] if single_item else items

        def convert_items() -> list[Any]:
            return [convert_encode_item_for_wire(item) for item in items_list]

        # A video can be a path to a large file; off-load the read so it does not stall the event loop.
        if any("video" in item for item in items_list):
            items_for_wire = await asyncio.to_thread(convert_items)
        else:
            items_for_wire = convert_items()

        # Build request body
        request_body: dict[str, Any] = {"items": items_for_wire}

        # Resolve defaults and pool
        # The model is checked before a legacy pool can be created for it.
        request_path = f"/v1/encode/{model_path(model)}"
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

        ladder = IdempotentRetryState(start_time=start_time, timeout=timeout)
        connect_retries = 0

        # Retry loop for retryable provisioning/capacity responses.
        while True:
            # Compute per-request timeout: cap to remaining provision time
            # This ensures a single hanging request can't exceed the overall timeout
            elapsed = time.monotonic() - start_time
            remaining = timeout - elapsed
            if remaining <= 0 and not ladder.after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            final_attempt = ladder.after_capacity_wait
            ladder.after_capacity_wait = False
            request_timeout = self._attempt_timeout(remaining, final_attempt=final_attempt)

            try:
                response = await self._post(
                    request_path,
                    data=body,
                    headers=headers,
                    client_timeout=request_timeout,
                    final=self._final_attempt(start_time, timeout, gpu=resolved_gpu, final_attempt=final_attempt),
                    traceparent=traceparent,
                )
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
                msg = transport_failure_message(
                    e, "POST", self._base_url, f"/v1/encode/{model}", summary="Failed to connect"
                )
                raise SIEConnectionError(msg) from e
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
                msg = transport_failure_message(
                    e,
                    "POST",
                    self._base_url,
                    f"/v1/encode/{model}",
                    summary="Connection lost mid-request",
                    hint="The peer closed the connection before sending a complete response.",
                )
                raise SIEConnectionError(msg) from e
            except _SENT_REQUEST_TIMEOUT_ERRORS as e:
                raise SIEConnectionError(read_timeout_message(e, "POST", self._base_url, f"/v1/encode/{model}")) from e
            except (aiohttp.ClientError, OSError) as e:
                msg = transport_failure_message(
                    e, "POST", self._base_url, f"/v1/encode/{model}", summary="Request failed"
                )
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(
                response,
                start_time=start_time,
                budget_s=timeout,
                final_attempt=final_attempt,
                accepted=None,
                accept=MSGPACK_CONTENT_TYPE,
                traceparent=traceparent,
            )

            # Short-circuit terminal load failures.
            raise_if_model_load_failed(response, model=model)

            delay = next_idempotent_retry_delay(
                response,
                ladder,
                monotonic=time.monotonic,
                model=model,
                gpu=resolved_gpu,
                options=resolved_options,
                wait_for_capacity=wait_for_capacity,
                max_oom_retries=max_oom_retries,
                now=datetime.now(timezone.utc),
            )
            if delay is not None:
                if not ladder.count_after_wait:
                    self._record_retry()
                await asyncio.sleep(delay)
                if ladder.count_after_wait:
                    self._record_retry()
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
        request_metadata = parse_request_metadata(response.headers)
        results = parse_encode_results(
            response_data.get("items"), request=request_metadata, status_code=response.status_code
        )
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
            items_for_wire,
            model,
            operation="encode",
            request=request_metadata,
        )

        # Return single result if single item was passed
        return results[0] if single_item else results

    async def list_models(self) -> list[ModelInfo]:
        """Async version of list_models(). See SIEClient.list_models() for details."""
        self._reset_retry_count()
        try:
            response = await self._get(
                "/v1/models",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except _TIMEOUT_ERRORS as e:
            msg = transport_failure_message(e, "GET", self._base_url, "/v1/models", summary="Request timed out")
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = transport_failure_message(e, "GET", self._base_url, "/v1/models", summary=_failure_summary(e))
            raise SIEConnectionError(msg) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)

        return parse_model_list(response)

    async def recommend(
        self,
        task: str,
        *,
        target_language: str | None = None,
        # Same rationale as `estimate`: this is the per-call HTTP budget, not a
        # caller-supplied cancellation budget.
        timeout: float | None = None,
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
        except _TIMEOUT_ERRORS as e:
            msg = transport_failure_message(e, "POST", self._base_url, RECOMMEND_PATH, summary="Request timed out")
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = transport_failure_message(e, "POST", self._base_url, RECOMMEND_PATH, summary=_failure_summary(e))
            raise SIEConnectionError(msg) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)

        return cast("Recommendation", parse_terminal_json_object(response, owner="recommendation"))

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
        self._reset_retry_count()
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

    @overload
    async def decisions(
        self,
        model: str,
        input: str | Sequence[Mapping[str, Any]],
        *,
        inputs: None = None,
        questions: Sequence[DecisionQuestion] | None = None,
        segment: str | None = None,
        lora_adapter: str | None | UnsetLora = LORA_UNSET,
        safety_identifier: str | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
    ) -> DecisionResult: ...

    @overload
    async def decisions(
        self,
        model: str,
        input: None = None,
        *,
        inputs: Sequence[DecisionInput],
        questions: Sequence[DecisionQuestion] | None = None,
        lora_adapter: str | None | UnsetLora = LORA_UNSET,
        safety_identifier: str | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
    ) -> DecisionBatchResult: ...

    async def decisions(
        self,
        model: str,
        input: str | Sequence[Mapping[str, Any]] | None = None,
        *,
        inputs: Sequence[DecisionInput] | None = None,
        questions: Sequence[DecisionQuestion] | None = None,
        segment: str | None = None,
        lora_adapter: str | None | UnsetLora = LORA_UNSET,
        safety_identifier: str | None = None,
        gpu: str | None = None,
        wait_for_capacity: bool = True,
        provision_timeout_s: float | None = None,
        max_oom_retries: int = RESOURCE_EXHAUSTED_MAX_RETRIES,
    ) -> DecisionResult | DecisionBatchResult:
        """Answer typed questions about one text or many (``POST /v1/decisions``).

        A free-question model reads each question's ``instructions``. A
        fixed-question model answers its own labels: a question then needs only
        ``type`` and ``name``, and omitted ``questions`` mean every label that
        applies. Scoring is idempotent, so retries follow :meth:`extract`.

        Args:
            model: A decision model id.
            input: The text to judge, or text-only messages in conversation
                order for a free-question model.
            inputs: Fixed-question models only, instead of ``input``: texts
                scored in one request, each ``{"input", "segment"?}``.
            questions: ``predicate``, ``choice`` or ``score`` questions.
            segment: The kind of content of ``input``, for a model that defines
                segments. With ``inputs``, set it on each entry.
            lora_adapter: Declared LoRA name or source. ``None`` selects the
                base weights; omitted keeps the profile's default.
            safety_identifier: Optional opaque privacy-preserving safety id.
            gpu: Target GPU type or pool spec, as for :meth:`extract`.
            wait_for_capacity: As for :meth:`extract`.
            provision_timeout_s: As for :meth:`extract`.
            max_oom_retries: As for :meth:`extract`.

        Returns:
            For ``input``, ``answers`` in question order. For ``inputs``,
            ``results`` in input order; an input the model could not read has an
            ``error`` in its entry and does not fail the others.

        Raises:
            RequestError: The request was refused, including a single ``input``
                the model could not read. Otherwise as :meth:`extract`.

        Example:
            >>> batch = await client.decisions(
            ...     "acme/policy-classifier",
            ...     inputs=[{"input": "Buy cheap watches now!"}, {"input": "See you at noon."}],
            ...     questions=[{"type": "predicate", "name": "spam"}],
            ... )
            >>> [entry["answers"][0]["probability"] for entry in batch["results"] if "answers" in entry]
            [0.95, 0.02]
        """
        self._reset_retry_count()
        request_body = build_decisions_body(
            model,
            input,
            inputs=inputs,
            questions=questions,
            segment=segment,
            lora_adapter=lora_adapter,
            safety_identifier=safety_identifier,
        )
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)
        body = json.dumps(request_body).encode("utf-8")

        # Build headers with optional GPU and pool routing
        headers: dict[str, str] = {"content-type": JSON_CONTENT_TYPE, "accept": JSON_CONTENT_TYPE}
        if resolved_gpu:
            headers["X-SIE-MACHINE-PROFILE"] = resolved_gpu
        if pool_name:
            headers["X-SIE-Pool"] = pool_name

        # Set up provisioning timeout
        timeout = provision_timeout_s if provision_timeout_s is not None else DEFAULT_PROVISION_TIMEOUT_S
        start_time = time.monotonic()

        ladder = IdempotentRetryState(start_time=start_time, timeout=timeout)
        connect_retries = 0

        # Retry loop for retryable provisioning/capacity responses.
        while True:
            # Compute per-request timeout: cap to remaining provision time
            # This ensures a single hanging request can't exceed the overall timeout
            elapsed = time.monotonic() - start_time
            remaining = timeout - elapsed
            if remaining <= 0 and not ladder.after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            final_attempt = ladder.after_capacity_wait
            ladder.after_capacity_wait = False
            request_timeout = self._attempt_timeout(remaining, final_attempt=final_attempt)

            try:
                response = await self._post(
                    "/v1/decisions",
                    data=body,
                    headers=headers,
                    client_timeout=request_timeout,
                    final=self._final_attempt(start_time, timeout, gpu=resolved_gpu, final_attempt=final_attempt),
                )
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
                msg = transport_failure_message(e, "POST", self._base_url, "/v1/decisions", summary="Failed to connect")
                raise SIEConnectionError(msg) from e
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
                msg = transport_failure_message(
                    e,
                    "POST",
                    self._base_url,
                    "/v1/decisions",
                    summary="Connection lost mid-request",
                    hint="The peer closed the connection before sending a complete response.",
                )
                raise SIEConnectionError(msg) from e
            except _SENT_REQUEST_TIMEOUT_ERRORS as e:
                raise SIEConnectionError(read_timeout_message(e, "POST", self._base_url, "/v1/decisions")) from e
            except (aiohttp.ClientError, OSError) as e:
                msg = transport_failure_message(e, "POST", self._base_url, "/v1/decisions", summary="Request failed")
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(
                response,
                start_time=start_time,
                budget_s=timeout,
                final_attempt=final_attempt,
                accepted=None,
                accept=JSON_CONTENT_TYPE,
            )

            # Short-circuit terminal load failures.
            raise_if_model_load_failed(response, model=model)

            # Short-circuit token-budget overruns (#849).
            raise_if_input_too_long(response, model=model)

            delay = next_idempotent_retry_delay(
                response,
                ladder,
                monotonic=time.monotonic,
                model=model,
                gpu=resolved_gpu,
                options=request_body,
                wait_for_capacity=wait_for_capacity,
                max_oom_retries=max_oom_retries,
                now=datetime.now(timezone.utc),
            )
            if delay is not None:
                if not ladder.count_after_wait:
                    self._record_retry()
                await asyncio.sleep(delay)
                if ladder.count_after_wait:
                    self._record_retry()
                continue

            if response.status_code >= HTTP_CLIENT_ERROR:
                handle_error(response)

            break

        self._check_server_version(response)
        data = parse_terminal_json_object(response, owner="decisions")
        check_decisions_response(data, request_body, request=parse_request_metadata(response.headers))
        attach_request_metadata([data], response.headers, data)
        return cast("DecisionResult | DecisionBatchResult", data)

    async def estimate(
        self,
        endpoint: str,
        request: Mapping[str, Any],
        *,
        # ASYNC109: the transport's own per-call timeout (aiohttp
        # ClientTimeout), mirroring the sync twin's `timeout` keyword; not a
        # caller-supplied cancellation budget.
        timeout: float | None = None,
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
        except _TIMEOUT_ERRORS as e:
            msg = transport_failure_message(e, "POST", self._base_url, ESTIMATE_PATH, summary="Request timed out")
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = transport_failure_message(e, "POST", self._base_url, ESTIMATE_PATH, summary=_failure_summary(e))
            raise SIEConnectionError(msg) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            raise_if_estimate_unroutable(response)
            handle_error(response)

        return parse_cost_estimate(parse_terminal_json_object(response, owner="estimate"))

    async def get_model(self, model: str) -> ModelInfo:
        """Async version of get_model(). See SIEClient.get_model() for details."""
        self._reset_retry_count()
        try:
            response = await self._get(
                f"/v1/models/{model_path(model)}",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except _TIMEOUT_ERRORS as e:
            msg = transport_failure_message(
                e, "GET", self._base_url, f"/v1/models/{model}", summary="Request timed out"
            )
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = transport_failure_message(
                e, "GET", self._base_url, f"/v1/models/{model}", summary=_failure_summary(e)
            )
            raise SIEConnectionError(msg) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)

        return cast("ModelInfo", parse_terminal_json_object(response, owner="model"))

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
            except (ValueError, RecursionError):
                return "worker"
            if isinstance(payload, dict) and payload.get("type") == "gateway":
                return "cluster"
        return "worker"

    def _ws_url(self, path: str) -> str:
        """Build websocket URL from base_url, without its userinfo, which is sent as a header."""
        base_url = split_base_url_credentials(self._base_url)[0]
        if base_url.startswith("https://"):
            scheme = "wss://"
            rest = base_url[len("https://") :]
        elif base_url.startswith("http://"):
            scheme = "ws://"
            rest = base_url[len("http://") :]
        else:
            scheme = "ws://"
            rest = base_url
        return f"{scheme}{rest}{path}"

    def _websocket_headers(self, websocket_url: str) -> dict[str, str]:
        """Build edge-confined headers for one WebSocket handshake."""
        headers: dict[str, str] = {}
        request_base_url, credentials = split_base_url_credentials(self._base_url)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        elif credentials is not None and websocket_matches_base_url_origin(request_base_url, websocket_url):
            # Userinfo in the base URL, which is kept out of the WebSocket URL.
            headers["Authorization"] = basic_auth_header(credentials)
        if self._base_url_headers and websocket_matches_base_url_origin(self._base_url, websocket_url):
            headers.update(self._base_url_headers)
        return headers

    async def watch(
        self,
        *,
        mode: Literal["auto", "cluster", "worker"] = "auto",
    ) -> AsyncIterator[StatusMessage]:
        """Stream real-time status updates from the server or gateway."""
        self._reset_retry_count()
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
                        yield watch_message_data(message, self._base_url, ws_url)
                return
            except websockets.exceptions.InvalidStatus as e:
                raise RequestError(f"WebSocket connection failed: {e.response.status_code}") from e
            except (websockets.WebSocketException, OSError) as e:
                raise SIEConnectionError(
                    transport_failure_message(e, "GET", self._base_url, ws_url, summary="WebSocket error")
                ) from e

    async def get_capacity(self, *, gpu: str | None = None) -> CapacityInfo:
        """Async version of get_capacity(). See SIEClient.get_capacity() for details."""
        self._reset_retry_count()
        try:
            response = await self._get(
                "/health",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except _TIMEOUT_ERRORS as e:
            msg = transport_failure_message(e, "GET", self._base_url, "/health", summary="Request timed out")
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = transport_failure_message(e, "GET", self._base_url, "/health", summary=_failure_summary(e))
            raise SIEConnectionError(msg) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)

        data = parse_terminal_json_object(response, owner="capacity")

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
        self._reset_retry_count()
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
            except SIEError as e:
                if not is_transient_poll_error(e):
                    raise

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
        # The model is checked before a legacy pool can be created for it.
        request_path = f"/v1/score/{model_path(model)}"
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

        ladder = IdempotentRetryState(start_time=start_time, timeout=timeout)
        connect_retries = 0

        # Retry loop for retryable provisioning/capacity responses.
        while True:
            # Compute per-request timeout: cap to remaining provision time
            # This ensures a single hanging request can't exceed the overall timeout
            elapsed = time.monotonic() - start_time
            remaining = timeout - elapsed
            if remaining <= 0 and not ladder.after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            final_attempt = ladder.after_capacity_wait
            ladder.after_capacity_wait = False
            request_timeout = self._attempt_timeout(remaining, final_attempt=final_attempt)

            try:
                response = await self._post(
                    request_path,
                    data=body,
                    headers=headers,
                    client_timeout=request_timeout,
                    final=self._final_attempt(start_time, timeout, gpu=resolved_gpu, final_attempt=final_attempt),
                )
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
                msg = transport_failure_message(
                    e, "POST", self._base_url, f"/v1/score/{model}", summary="Failed to connect"
                )
                raise SIEConnectionError(msg) from e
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
                msg = transport_failure_message(
                    e,
                    "POST",
                    self._base_url,
                    f"/v1/score/{model}",
                    summary="Connection lost mid-request",
                    hint="The peer closed the connection before sending a complete response.",
                )
                raise SIEConnectionError(msg) from e
            except _SENT_REQUEST_TIMEOUT_ERRORS as e:
                raise SIEConnectionError(read_timeout_message(e, "POST", self._base_url, f"/v1/score/{model}")) from e
            except (aiohttp.ClientError, OSError) as e:
                msg = transport_failure_message(
                    e, "POST", self._base_url, f"/v1/score/{model}", summary="Request failed"
                )
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(
                response,
                start_time=start_time,
                budget_s=timeout,
                final_attempt=final_attempt,
                accepted=None,
                accept=MSGPACK_CONTENT_TYPE,
            )

            # Short-circuit terminal load failures.
            raise_if_model_load_failed(response, model=model)

            delay = next_idempotent_retry_delay(
                response,
                ladder,
                monotonic=time.monotonic,
                model=model,
                gpu=resolved_gpu,
                options=resolved_options,
                wait_for_capacity=wait_for_capacity,
                max_oom_retries=max_oom_retries,
                now=datetime.now(timezone.utc),
            )
            if delay is not None:
                if not ladder.count_after_wait:
                    self._record_retry()
                await asyncio.sleep(delay)
                if ladder.count_after_wait:
                    self._record_retry()
                continue

            if response.status_code >= HTTP_CLIENT_ERROR:
                handle_error(response)

            break

        self._check_server_version(response)

        response_data = parse_terminal_msgpack_object(response, owner="score")

        request_metadata = parse_request_metadata(response.headers)
        result = parse_score_result(response_data, request=request_metadata, status_code=response.status_code)
        validate_batch_result_count(
            result["scores"], items_for_wire, model, operation="score", request=request_metadata
        )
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
        # The model is checked before a legacy pool can be created for it.
        safe_model = model.replace("/", "__")
        request_path = f"/v1/generate/{model_path(safe_model)}"
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)

        resolved_options = self._resolve_options(options)
        request_body = build_generate_body(
            prompt,
            max_new_tokens=max_new_tokens,
            images=images,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            grammar=resolved_grammar,
            seed=seed,
            logit_bias=logit_bias,
            routing_key=routing_key,
            prompt_cache_key=prompt_cache_key,
            safety_identifier=safety_identifier,
            lora_adapter=lora_adapter,
            options=resolved_options,
        )

        body = json.dumps(request_body).encode("utf-8")
        headers: dict[str, str] = {"content-type": JSON_CONTENT_TYPE, "accept": JSON_CONTENT_TYPE}
        if resolved_gpu:
            headers["X-SIE-MACHINE-PROFILE"] = resolved_gpu
        if pool_name:
            headers["X-SIE-Pool"] = pool_name

        timeout = provision_timeout_s if provision_timeout_s is not None else DEFAULT_PROVISION_TIMEOUT_S
        start_time = time.monotonic()
        ladder = GenerationRetryState(start_time=start_time, timeout=timeout)
        connect_retries = 0

        while True:
            elapsed = time.monotonic() - start_time
            remaining = timeout - elapsed
            if remaining <= 0 and not ladder.after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            final_attempt = ladder.after_capacity_wait
            ladder.after_capacity_wait = False
            request_timeout = self._attempt_timeout(remaining, read_timeout_s, final_attempt=final_attempt)

            try:
                final = self._final_attempt(
                    start_time, timeout, read_timeout_s, gpu=resolved_gpu, final_attempt=final_attempt
                )
                async with (
                    self._attempt_slot(request_timeout, final) as attempt_timeout,
                    self._ensure_session().post(
                        self._url(request_path),
                        data=body,
                        headers=self._headers_for_request(f"/v1/generate/{safe_model}", headers),
                        timeout=attempt_timeout,
                        allow_redirects=False,
                        **self._proxy,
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
                msg = transport_failure_message(
                    e, "POST", self._base_url, f"/v1/generate/{safe_model}", summary="Failed to connect"
                )
                raise SIEConnectionError(msg) from e
            except (aiohttp.ClientError, OSError, *_TIMEOUT_ERRORS) as e:
                # Every other transport failure, including read timeouts and
                # peer resets, can fire after the request body was sent, so the
                # worker may already be — or have finished — generating.
                # Generation is NOT idempotent and carries no dedup key, so
                # surface the error instead of re-running it.
                msg = transport_failure_message(
                    e, "POST", self._base_url, f"/v1/generate/{safe_model}", summary="Request failed"
                )
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(
                response,
                start_time=start_time,
                budget_s=timeout,
                read_timeout_s=read_timeout_s,
                final_attempt=final_attempt,
                accepted=AcceptedRequest(model=model, gpu=resolved_gpu, oom_retries=ladder.oom_retries),
            )
            raise_if_model_load_failed(response, model=model)

            delay = next_generation_retry_delay(
                response,
                ladder,
                monotonic=time.monotonic,
                model=model,
                gpu=resolved_gpu,
                wait_for_capacity=wait_for_capacity,
                max_oom_retries=max_oom_retries,
                now=datetime.now(timezone.utc),
            )
            if delay is not None:
                if not ladder.count_after_wait:
                    self._record_retry()
                await asyncio.sleep(delay)
                if ladder.count_after_wait:
                    self._record_retry()
                continue

            if response.status_code >= HTTP_CLIENT_ERROR:
                handle_error(response)
            break

        self._check_server_version(response)

        data = parse_terminal_json_object(response, owner="generate")
        result = parse_generate_result(data, request=parse_request_metadata(response.headers, data))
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
            final_attempt = after_capacity_wait
            after_capacity_wait = False
            try:
                final = self._final_attempt(
                    start_time, timeout, read_timeout_s, gpu=resolved_gpu, final_attempt=final_attempt
                )
                async with (
                    self._attempt_slot(
                        self._attempt_timeout(remaining, read_timeout_s, final_attempt=final_attempt), final
                    ) as attempt_timeout,
                    self._ensure_session().post(
                        self._url("/v1/responses"),
                        data=body,
                        headers=self._headers_for_request("/v1/responses", headers),
                        timeout=attempt_timeout,
                        allow_redirects=False,
                        **self._proxy,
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
                msg = transport_failure_message(e, "POST", self._base_url, "/v1/responses", summary="Failed to connect")
                raise SIEConnectionError(msg) from e
            except (aiohttp.ClientError, OSError, *_TIMEOUT_ERRORS) as e:
                msg = transport_failure_message(e, "POST", self._base_url, "/v1/responses", summary="Request failed")
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(
                response,
                start_time=start_time,
                budget_s=timeout,
                read_timeout_s=read_timeout_s,
                final_attempt=final_attempt,
                accepted=AcceptedRequest(model=model, gpu=resolved_gpu, oom_retries=oom_retries),
            )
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
        self._reset_retry_count()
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
            final_attempt = after_capacity_wait
            after_capacity_wait = False
            try:
                final = self._final_attempt(
                    start_time, timeout, read_timeout_s, gpu=resolved_gpu, final_attempt=final_attempt
                )
                async with (
                    self._attempt_slot(
                        self._attempt_timeout(remaining, read_timeout_s, final_attempt=final_attempt), final
                    ) as attempt_timeout,
                    self._ensure_session().post(
                        self._url("/v1/chat/completions"),
                        data=body,
                        headers=self._headers_for_request("/v1/chat/completions", headers),
                        timeout=attempt_timeout,
                        allow_redirects=False,
                        **self._proxy,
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
                msg = transport_failure_message(
                    e, "POST", self._base_url, "/v1/chat/completions", summary="Failed to connect"
                )
                raise SIEConnectionError(msg) from e
            except (aiohttp.ClientError, OSError, *_TIMEOUT_ERRORS) as e:
                # Non-idempotent: a mid-flight failure may already have started
                # a generation, so surface it instead of silently re-running.
                msg = transport_failure_message(
                    e, "POST", self._base_url, "/v1/chat/completions", summary="Request failed"
                )
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(
                response,
                start_time=start_time,
                budget_s=timeout,
                read_timeout_s=read_timeout_s,
                final_attempt=final_attempt,
                accepted=AcceptedRequest(model=model, gpu=resolved_gpu, oom_retries=oom_retries),
            )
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
        self._reset_retry_count()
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
        self._reset_retry_count()
        resolved_grammar = validate_generate_grammar(grammar) if grammar is not None else None
        # The model is checked before a legacy pool can be created for it.
        safe_model = model.replace("/", "__")
        request_path = f"/v1/generate/{model_path(safe_model)}"
        pool_name, resolved_gpu = await self._resolve_pool_and_gpu(gpu)
        resolved_options = self._resolve_options(options)
        req = build_generate_body(
            prompt,
            max_new_tokens=max_new_tokens,
            images=images,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            grammar=resolved_grammar,
            seed=seed,
            logit_bias=logit_bias,
            routing_key=routing_key,
            prompt_cache_key=prompt_cache_key,
            safety_identifier=safety_identifier,
            lora_adapter=lora_adapter,
            options=resolved_options,
            stream=True,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            extra_body=extra_body,
        )
        body = json.dumps(req).encode("utf-8")
        headers = sse_headers(resolved_gpu, pool_name)
        async with contextlib.aclosing(
            self._stream_sse_chunks(
                request_path,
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
            final_attempt = after_capacity_wait
            after_capacity_wait = False
            retry_delay: float | None = None
            try:
                async with (
                    self._throttle(),
                    self._ensure_session().post(
                        self._url(url),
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
                            connect=min(self._timeout, attempt_timeout_cap(remaining, final_attempt=final_attempt)),
                            sock_connect=min(
                                self._connect_timeout, attempt_timeout_cap(remaining, final_attempt=final_attempt)
                            ),
                            sock_read=self._timeout,
                        ),
                        # aiohttp refuses a line longer than twice ``read_bufsize``.
                        read_bufsize=SSE_MAX_LINE_BYTES // 2,
                        allow_redirects=False,
                        **self._proxy,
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
                            malformed = None
                            try:
                                chunk = json.loads(payload)
                            except (json.JSONDecodeError, RecursionError) as e:
                                # RecursionError: a chunk nested too deeply to decode.
                                where = f" at char {e.pos}" if isinstance(e, json.JSONDecodeError) else ""
                                malformed = f"Malformed SSE chunk from server ({type(e).__name__}{where})"
                                chunk = None
                            if malformed is not None:
                                # Raised here, so the decoder's error, which holds the chunk, is not the context.
                                raise RequestError(malformed)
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
                                                        # Capped once, by handle_error.
                                                        "message": sse_chunk_raw_message(chunk),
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
                msg = transport_failure_message(e, "POST", self._base_url, url, summary="Failed to connect")
                raise SIEConnectionError(msg) from e
            except (aiohttp.ClientError, OSError, *_TIMEOUT_ERRORS) as e:
                # Mid-stream/transport failure: non-idempotent, do not retry.
                msg = transport_failure_message(e, "POST", self._base_url, url, summary="Connection lost during stream")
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
        # The model is checked before a legacy pool can be created for it.
        request_path = f"/v1/extract/{model_path(model)}"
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

        ladder = IdempotentRetryState(start_time=start_time, timeout=timeout)
        connect_retries = 0

        # Retry loop for retryable provisioning/capacity responses.
        while True:
            # Compute per-request timeout: cap to remaining provision time
            # This ensures a single hanging request can't exceed the overall timeout
            elapsed = time.monotonic() - start_time
            remaining = timeout - elapsed
            if remaining <= 0 and not ladder.after_capacity_wait:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded before request could be sent"
                raise ProvisioningError(msg, gpu=resolved_gpu)
            final_attempt = ladder.after_capacity_wait
            ladder.after_capacity_wait = False
            request_timeout = self._attempt_timeout(remaining, final_attempt=final_attempt)

            try:
                response = await self._post(
                    request_path,
                    data=body,
                    headers=headers,
                    client_timeout=request_timeout,
                    final=self._final_attempt(start_time, timeout, gpu=resolved_gpu, final_attempt=final_attempt),
                )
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
                msg = transport_failure_message(
                    e, "POST", self._base_url, f"/v1/extract/{model}", summary="Failed to connect"
                )
                raise SIEConnectionError(msg) from e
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
                msg = transport_failure_message(
                    e,
                    "POST",
                    self._base_url,
                    f"/v1/extract/{model}",
                    summary="Connection lost mid-request",
                    hint="The peer closed the connection before sending a complete response.",
                )
                raise SIEConnectionError(msg) from e
            except _SENT_REQUEST_TIMEOUT_ERRORS as e:
                raise SIEConnectionError(read_timeout_message(e, "POST", self._base_url, f"/v1/extract/{model}")) from e
            except (aiohttp.ClientError, OSError) as e:
                msg = transport_failure_message(
                    e, "POST", self._base_url, f"/v1/extract/{model}", summary="Request failed"
                )
                raise SIEConnectionError(msg) from e

            response = await self._follow_modal_continuations(
                response,
                start_time=start_time,
                budget_s=timeout,
                final_attempt=final_attempt,
                accepted=None,
                accept=MSGPACK_CONTENT_TYPE,
            )

            # Short-circuit terminal load failures.
            raise_if_model_load_failed(response, model=model)

            # Short-circuit token-budget overruns (#849).
            raise_if_input_too_long(response, model=model)

            delay = next_idempotent_retry_delay(
                response,
                ladder,
                monotonic=time.monotonic,
                model=model,
                gpu=resolved_gpu,
                options=resolved_options,
                wait_for_capacity=wait_for_capacity,
                max_oom_retries=max_oom_retries,
                now=datetime.now(timezone.utc),
            )
            if delay is not None:
                if not ladder.count_after_wait:
                    self._record_retry()
                await asyncio.sleep(delay)
                if ladder.count_after_wait:
                    self._record_retry()
                continue

            if response.status_code >= HTTP_CLIENT_ERROR:
                handle_error(response)

            break

        self._check_server_version(response)

        response_data = parse_terminal_msgpack_object(response, owner="extract")

        results = parse_extract_results(
            response_data.get("items"),
            request=parse_request_metadata(response.headers),
            status_code=response.status_code,
        )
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
            items_for_wire,
            model,
            operation="extract",
            request=parse_request_metadata(response.headers),
        )

        return results[0] if single_item else results


# ---------------------------------------------------------------------------
# Jobs namespace — async variant of the sync namespace; reuses the client's
# aiohttp session and bearer auth.
# ---------------------------------------------------------------------------


class _AsyncNamespace:
    """Shared JSON transport for the async namespaces."""

    def __init__(self, client: SIEAsyncClient) -> None:
        self._c = client

    async def _request_json(self, method: str, url: str, *, listing: bool = False) -> Any:
        """One JSON request over the client's aiohttp session (bearer auth reused)."""
        # A POST without a body sends JSON ``null``.
        return self._read_json(await self._send_json(method, url, data=b"null"), method=method, listing=listing)

    async def _submit_json(self, url: str, json_body: Any) -> Any:
        """``POST`` new work, sending it again while the gateway refuses it as busy.

        :func:`submit_retry_delay` decides what is retried. Each attempt has the
        whole submit timeout, because a shorter one could give up on a submit the
        server accepts. No retry starts later than one submit timeout after the
        first attempt.
        """
        # Serialized once, so a caller that changes its items during a wait
        # does not change the job.
        data = dump_json(json_body).encode("utf-8")
        timeout_s = max(self._c._timeout, SUBMIT_TIMEOUT_FLOOR_S)
        start_time = time.monotonic()
        response = await self._send_json("POST", url, data=data, timeout_s=timeout_s)
        while True:
            delay = submit_retry_delay(response, start_time=start_time, timeout=timeout_s)
            if delay is None:
                return self._read_json(response)
            await asyncio.sleep(delay)
            try:
                response = await self._send_json(
                    "POST", url, data=data, timeout_s=timeout_s, retry_by=start_time + timeout_s
                )
            except _RetryTooLateError:
                return self._read_json(response)

    async def _send_json(
        self,
        method: str,
        url: str,
        *,
        data: bytes,
        timeout_s: float | None = None,
        retry_by: float | None = None,
    ) -> _AioResponse:
        headers = {"Accept": JSON_CONTENT_TYPE}
        try:
            if method == "GET":
                response = await self._c._get(
                    url,
                    headers=headers,
                )
            elif method == "DELETE":
                response = await self._c._delete(
                    url,
                    headers=headers,
                )
            else:
                # Pre-serialize so the Content-Type is unambiguously application/json.
                headers["Content-Type"] = JSON_CONTENT_TYPE
                response = await self._c._post(
                    url,
                    data=data,
                    headers=headers,
                    timeout_s=timeout_s,
                    retry_by=retry_by,
                )
        except _TIMEOUT_ERRORS as e:
            msg = transport_failure_message(e, method, self._c._base_url, url, summary="Request timed out")
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = transport_failure_message(e, method, self._c._base_url, url, summary=_failure_summary(e))
            raise SIEConnectionError(msg) from e
        return response

    def _read_json(self, response: _AioResponse, *, method: str = "POST", listing: bool = False) -> Any:
        """The reply's JSON object. Only a ``listing`` may be a bare array, and only a ``DELETE`` or a 204 empty."""
        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)
        self._c._check_server_version(response)
        raise_if_not_success(response, owner="gateway")
        if not response.content and (method == "DELETE" or response.status_code == 204):
            return {}
        if listing:
            return parse_json_reply(response, owner="gateway")
        return parse_terminal_json_object(response, owner="gateway")


class _AsyncJobs(_AsyncNamespace):
    """Async batch class — see :class:`SIEClient` ``.jobs`` for the contract."""

    async def submit(
        self,
        *,
        source: Any,
        model: str,
        operation: str = "encode",
        sink: Any = None,
        when: Any = None,
        output_types: Sequence[str] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> JobSubmitResult:
        """Async ``jobs.submit``. See :class:`SIEClient` ``.jobs.submit`` for details."""
        self._c._reset_retry_count()
        body = build_job_body(
            source=source,
            operation=operation,
            model=model,
            sink=sink,
            when=when,
            output_types=output_types,
            options=options,
        )
        return await self._submit_json("/v1/jobs", body)

    async def get(self, job_id: str) -> JobStatus:
        """Async ``jobs.get``."""
        self._c._reset_retry_count()
        return await self._request_json("GET", f"/v1/jobs/{path_segment(job_id, 'job id')}")

    async def list(self) -> Sequence[JobStatus]:
        """Async ``jobs.list``."""
        self._c._reset_retry_count()
        data = await self._request_json("GET", "/v1/jobs", listing=True)
        if isinstance(data, dict):
            return data.get("data", [])
        return data if isinstance(data, list) else []

    async def cancel(self, job_id: str) -> JobStatus:
        """Async ``jobs.cancel``."""
        self._c._reset_retry_count()
        return await self._request_json("POST", f"/v1/jobs/{path_segment(job_id, 'job id')}/cancel")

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
        self._c._reset_retry_count()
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
        """Poll until the job reaches a terminal state.

        With ``raise_on_failure=True`` a non-successful terminal
        (``failed``/``suspended``/``cancelled``) raises :class:`JobFailedError`
        carrying the status doc's ``outcome``/``error_code``. The default is
        unchanged and back-compatible (see the sync :meth:`SIEClient.jobs.wait`).

        A lost connection and a 429, 502, 503 or 504 reply to one poll do not
        end the wait, unless the next poll would come after ``timeout_s``.
        Every other error does.
        """
        self._c._reset_retry_count()
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                job = await self.get(job_id)
            except SIEError as e:
                delay = poll_retry_delay(e, poll_s=poll_s, remaining=deadline - time.monotonic())
                if delay is None:
                    raise
                await asyncio.sleep(delay)
                if time.monotonic() >= deadline:
                    raise
                continue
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
        """Retrieve a chunk's payload-store ref, again after a passing failure (see :meth:`_fetch_ref`)."""
        retries = 0
        while True:
            try:
                return await self._fetch_ref(ref)
            except SIEError as e:
                if retries >= JOB_RESULT_REF_MAX_RETRIES or not is_transient_poll_error(e):
                    raise
                delay = compute_oom_backoff(getattr(e, "retry_after", None), retries, base_delay=1.0)
            self._c._record_retry()
            await asyncio.sleep(delay)
            retries += 1

    async def _fetch_ref(self, ref: str) -> bytes:
        """Fetch a chunk's payload-store ref once. It must be an http(s) URL.

        The server chooses the ref, so any other value is refused: a path would
        make the client open a local file of the server's choosing. Refs are
        fetched without the client's ``Authorization`` header.
        A capability ref on the exact gateway origin and under the base URL's
        path receives the configured edge headers (for example Modal proxy
        auth); any other ref remains bare. Ref
        redirects are never followed, so neither credential can reach a redirect
        target.
        """
        if not ref.startswith(("http://", "https://")):
            msg = "cannot retrieve a payload-store ref that is not an http(s) URL"
            raise RequestError(msg, code="bad_ref", status_code=400)
        if url_cannot_be_sent(ref):
            msg = "cannot retrieve a payload-store ref that holds a control character or a surrogate"
            raise RequestError(msg, code="bad_ref", status_code=400)
        if url_is_not_valid(ref):
            msg = "cannot retrieve a payload-store ref that is not a valid URL"
            raise RequestError(msg, code="bad_ref", status_code=400)
        timeout = self._c._file_timeout(self._c._timeout)
        headers = {"Accept": "application/octet-stream"}
        if self._c._base_url_headers and request_under_base_url(self._c._base_url, ref):
            headers.update(self._c._base_url_headers)
        response = None
        try:
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.get(ref, headers=headers, allow_redirects=False, **_proxy_arguments(ref)) as resp,
            ):
                response = _AioResponse(resp.status, await resp.read(), resp.headers)
        except (aiohttp.InvalidURL, UnicodeError):
            # A URL the check above let through. Its error quotes the ref, so
            # the refusal is raised below, without it as the context.
            pass
        except (aiohttp.ClientError, OSError, *_TIMEOUT_ERRORS) as e:
            raise SIEConnectionError(transport_failure_message(e, "GET", self._c._base_url, None)) from e
        if response is None:
            msg = "cannot retrieve a payload-store ref that is not a valid URL"
            raise RequestError(msg, code="bad_ref", status_code=400)
        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)
        raise_if_not_success(response, owner="payload-store ref")
        return response.content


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
        self._c._reset_retry_count()
        content, name = await asyncio.to_thread(resolve_upload, file, filename)
        query = urlencode({"purpose": purpose, "filename": name})
        try:
            response = await self._c._post(
                f"/v1/files?{query}",
                data=content,
                headers={"Accept": JSON_CONTENT_TYPE, "Content-Type": "application/jsonl"},
                client_timeout=self._c._file_timeout(max(self._c._timeout, 120.0), upload_bytes=len(content)),
            )
        except _TIMEOUT_ERRORS as e:
            msg = transport_failure_message(
                e, "POST", self._c._base_url, f"/v1/files?{query}", summary="Request timed out"
            )
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = transport_failure_message(
                e, "POST", self._c._base_url, f"/v1/files?{query}", summary=_failure_summary(e)
            )
            raise SIEConnectionError(msg) from e
        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)
        self._c._check_server_version(response)
        return cast("File", parse_terminal_json_object(response, owner="file"))

    async def create(
        self,
        *,
        file: str | Path | bytes | bytearray | IO[bytes],
        purpose: str = "batch",
    ) -> File:
        """OpenAI-exact alias for :meth:`upload` (``files.create(file=, purpose=)``)."""
        self._c._reset_retry_count()
        return await self.upload(file, purpose=purpose)

    async def retrieve(self, file_id: str) -> File:
        """Async ``files.retrieve`` (``GET /v1/files/{id}``)."""
        self._c._reset_retry_count()
        return await self._request_json("GET", f"/v1/files/{path_segment(file_id, 'file id')}")

    async def list(
        self,
        *,
        after: str | None = None,
        limit: int | None = None,
        order: Literal["asc", "desc"] | None = None,
        purpose: str | None = None,
    ) -> Sequence[File]:
        """List the org's live files with OpenAI cursor/filter arguments."""
        self._c._reset_retry_count()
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
        self._c._reset_retry_count()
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
        data = await self._request_json("GET", path, listing=True)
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
        self._c._reset_retry_count()
        try:
            response = await self._c._get(
                f"/v1/files/{path_segment(file_id, 'file id')}/content",
                headers={"Accept": "application/jsonl"},
                client_timeout=self._c._file_timeout(self._c._timeout),
            )
        except _TIMEOUT_ERRORS as e:
            msg = transport_failure_message(
                e, "GET", self._c._base_url, f"/v1/files/{file_id}/content", summary="Request timed out"
            )
            raise SIEConnectionError(msg) from e
        except (aiohttp.ClientError, OSError) as e:
            msg = transport_failure_message(
                e, "GET", self._c._base_url, f"/v1/files/{file_id}/content", summary=_failure_summary(e)
            )
            raise SIEConnectionError(msg) from e
        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)
        raise_if_not_success(response, owner="file content")
        return response.content

    async def delete(self, file_id: str) -> FileDeleted:
        """Async ``files.delete`` (``DELETE /v1/files/{id}``; additive OpenAI-parity)."""
        self._c._reset_retry_count()
        return await self._request_json("DELETE", f"/v1/files/{path_segment(file_id, 'file id')}")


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
        self._c._reset_retry_count()
        body: dict[str, Any] = {
            "input_file_id": input_file_id,
            "endpoint": endpoint,
            "completion_window": completion_window,
        }
        if metadata is not None:
            body["metadata"] = metadata
        return await self._submit_json("/v1/batches", body)

    async def retrieve(self, batch_id: str) -> Batch:
        """Async ``batches.retrieve`` (``GET /v1/batches/{id}``)."""
        self._c._reset_retry_count()
        return await self._request_json("GET", f"/v1/batches/{path_segment(batch_id, 'batch id')}")

    async def list(self, *, after: str | None = None, limit: int | None = None) -> Sequence[Batch]:
        """List the org's batches while preserving the historical sequence return."""
        self._c._reset_retry_count()
        page = await self.list_page(after=after, limit=limit)
        return page.get("data", [])

    async def list_page(self, *, after: str | None = None, limit: int | None = None) -> BatchList:
        """Return one batch cursor page, including pagination metadata."""
        self._c._reset_retry_count()
        params = {key: value for key, value in {"after": after, "limit": limit}.items() if value is not None}
        path = f"/v1/batches?{urlencode(params)}" if params else "/v1/batches"
        data = await self._request_json("GET", path, listing=True)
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
        self._c._reset_retry_count()
        return await self._request_json("POST", f"/v1/batches/{path_segment(batch_id, 'batch id')}/cancel")
