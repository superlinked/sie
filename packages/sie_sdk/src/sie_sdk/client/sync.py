"""Synchronous SIE Engine Client.

Provides a Python client for the Search Inference Engine server.

- Synchronous encode() method
- Accepts Item or list[Item], returns matching shape
- Uses msgpack for efficient serialization with native numpy support
- Returns numpy arrays directly

Example:
    >>> from sie_sdk import SIEClient
    >>> client = SIEClient("http://localhost:8080")
    >>> result = client.encode("BAAI/bge-m3", {"text": "Hello world"})
    >>> result["dense"]  # np.ndarray, shape [1024]

GPU Selection and Auto-Retry:
    >>> # Request specific GPU, auto-retry while scaling up
    >>> client = SIEClient("http://gateway:8080")
    >>> result = client.encode(
    ...     "BAAI/bge-m3",
    ...     {"text": "Hello"},
    ...     gpu="l4",
    ...     wait_for_capacity=True,  # Auto-retry explicit capacity 503s and transient transport errors
    ...     provision_timeout_s=900,  # Wait up to 15 min
    ... )

Resource Pools:
    >>> # Create pool for isolated capacity
    >>> client = SIEClient("http://gateway:8080")
    >>> client.create_pool("eval-bench", {"l4": 2})  # 2 L4 GPUs
    >>> result = client.encode("BAAI/bge-m3", {"text": "Hello"}, gpu="eval-bench/l4")
    >>> client.delete_pool("eval-bench")  # Cleanup when done
"""

from __future__ import annotations

import atexit
import contextlib
import copy
import json
import logging
import threading
import time
import warnings
import weakref
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from inspect import signature
from pathlib import Path
from typing import IO, Any, Literal, cast, overload
from urllib.parse import urlencode

import httpx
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
    check_version_skew,
    compute_oom_backoff,
    compute_retry_delay,
    continuation_deadline,
    continuation_timeout,
    convert_encode_item_for_wire,
    convert_score_images_for_wire,
    copy_base_url_headers,
    dump_json,
    get_sdk_version,
    handle_error,
    is_transient_connect_error,
    is_transient_poll_error,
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
from ._sse import SSECompletion, iter_sse_payloads, iter_text_lines
from ._sync_pool import SingleConnectionClients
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


# Failures before the request reached the server; retried under
# `wait_for_capacity=True` on every path.
_CONNECT_PHASE_ERRORS: tuple[type[Exception], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
)

# Transport errors retried under `wait_for_capacity=True` on the idempotent
# encode/score/extract paths: the body could not be written, or the peer
# severed the connection before a complete response arrived (proxy idle
# timeout, rolling restart, TCP reset). A read timeout is deliberately absent:
# the server received the request and may still be running it.
_RETRYABLE_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (
    httpx.WriteTimeout,
    httpx.RemoteProtocolError,
    httpx.ReadError,
    httpx.WriteError,
)

# Failures after the request may have reached the server; terminal on the
# non-idempotent generation paths.
_MID_FLIGHT_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (
    httpx.TimeoutException,
    httpx.RemoteProtocolError,
    httpx.ReadError,
    httpx.WriteError,
)

_LEASE_RENEWAL_MAX_RETRIES = 5

_DEFAULT_MAX_CONNECTIONS = 100


def _close_transport(transport: httpx.Client | SingleConnectionClients) -> None:
    """Safety net: close httpx transport if SIEClient.close() was not called.

    This is a module-level function (not a method) so it does not prevent
    garbage collection of the SIEClient instance.
    """
    with contextlib.suppress(Exception):
        transport.close()


def _confine_injected_client_origin(request: httpx.Request, *, base_url: str) -> None:
    """Keep a configured transport's credentials on its intended origin."""
    if not request_matches_base_url_origin(base_url, str(request.url)):
        raise httpx.RequestError("configured HTTP client refused a different origin", request=request)


class _OriginBasicAuth(httpx.Auth):
    """Basic auth from the base URL's userinfo, sent only to the base URL's origin.

    httpx sends a base URL's userinfo as Basic auth but keeps it in each
    request URL, which its request log line and its errors then show. The
    client sends requests to the base URL without it, and this sends it.
    """

    def __init__(self, base_url: str, credentials: tuple[str, str]) -> None:
        self._base_url = base_url
        self._basic = httpx.BasicAuth(*credentials)

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        if request_matches_base_url_origin(self._base_url, str(request.url)):
            yield from self._basic.auth_flow(request)
        else:
            yield request


def _attach_origin_scoped_headers(
    request: httpx.Request,
    *,
    base_url: str,
    headers: Mapping[str, str],
) -> None:
    """Attach edge headers only to a request at the gateway origin."""
    if request_matches_base_url_origin(base_url, str(request.url)):
        request.headers.update(headers)
        traceparent = request.extensions.get("sie_encode_traceparent")
        if traceparent is not None:
            request.headers["traceparent"] = traceparent
            request.headers.pop("tracestate", None)


# Request extension holding the request's :class:`_BodyLimit`. Read by
# :func:`_read_body_within_deadline`.
_RESPONSE_DEADLINE = "sie_response_deadline"


@dataclass(frozen=True)
class _BodyLimit:
    """When a response body must have arrived, fixed once its headers have.

    The deadline is the later of ``not_after``, a monotonic time, and
    ``after_headers_s`` after the headers arrive. A wait for a connection, a
    slow upload or a late answer then never takes time from the body. With
    ``whole_body`` a body whose end arrives after the deadline is refused too.
    """

    not_after: float
    after_headers_s: float = 0.0
    whole_body: bool = False


class _BodyWithinDeadline(httpx.SyncByteStream):
    """A response body that is read only until a monotonic deadline.

    httpx's read timeout limits each read, so a server that sends a byte just
    inside it could hold a response open indefinitely. The deadline is checked
    as each piece arrives and, with ``whole_body``, once the body ends.
    Passing it raises :class:`httpx.ReadTimeout`.
    """

    def __init__(
        self, body: httpx.SyncByteStream, *, deadline: float, whole_body: bool, request: httpx.Request
    ) -> None:
        self._body = body
        self._deadline = deadline
        self._whole_body = whole_body
        self._request = request

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._body:
            self._check()
            yield chunk
        if self._whole_body:
            self._check()

    def close(self) -> None:
        self._body.close()

    def _check(self) -> None:
        if time.monotonic() >= self._deadline:
            msg = "The response did not finish before the call's deadline"
            raise httpx.ReadTimeout(msg, request=self._request)


def _read_body_within_deadline(response: httpx.Response) -> None:
    """Response hook: bound the body of a request that carries a :class:`_BodyLimit`."""
    limit = response.request.extensions.get(_RESPONSE_DEADLINE)
    if isinstance(limit, _BodyLimit) and isinstance(response.stream, httpx.SyncByteStream):
        deadline = max(limit.not_after, time.monotonic() + limit.after_headers_s)
        response.stream = _BodyWithinDeadline(
            response.stream, deadline=deadline, whole_body=limit.whole_body, request=response.request
        )


def _with_body_limit(limit: _BodyLimit, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Request options that make the response hook apply ``limit``."""
    merged = dict(options or {})
    merged["extensions"] = {**merged.get("extensions", {}), _RESPONSE_DEADLINE: limit}
    return merged


class SIEClient:
    """Client for the Search Inference Engine.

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
        gpu: Default GPU/machine profile for requests (e.g., "l4", "l4-spot").
            Can be overridden per-call.
        options: Options dict for requests. Merged with per-call options (per-call wins).
        pool: DEPRECATED. Use create_pool() instead. Resource pool spec for isolated
            capacity. Format: {"name": "pool-name", "gpus": {"l4": 2}}.
        max_connections: Optional maximum number of HTTP connections (default:
            100). All are kept open for reuse. One that was idle for 4 seconds
            is not used again; the next request or ``close()`` closes it.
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
        http_client: Optional configured synchronous HTTP client for custom
            transports, proxy/TLS policy, or dynamic authentication. Its base
            URL must match ``base_url`` exactly and redirects must be disabled.
            It cannot be combined with userinfo in ``base_url``. SDK headers are added and requests stay confined to the gateway
            origin. Existing hooks, authentication, and transport settings are
            preserved. To use the SDK client from many threads, set the HTTP
            client's ``max_keepalive_connections`` to its ``max_connections``;
            httpx keeps only 20 by default and can then lose an answer.
            Pass ``api_key=""`` to avoid SDK environment credentials
            when the HTTP client supplies its own authentication. The SDK owns
            and closes this client; do not share it with another owner.

    Example:
        >>> client = SIEClient("http://localhost:8080")
        >>> result = client.encode("BAAI/bge-m3", {"text": "Hello world"})
        >>> print(result["dense"].shape)
        (1024,)

        >>> # With defaults for all requests
        >>> client = SIEClient(
        ...     "http://gateway:8080",
        ...     gpu="l4",
        ...     options={"normalize": True},
        ... )
        >>> result = client.encode("BAAI/bge-m3", {"text": "Hello"})  # uses l4
        >>> result = client.encode("BAAI/bge-m3", {"text": "Hello"}, gpu="a100")  # overrides

        >>> # With resource pool for isolated capacity (new API)
        >>> client = SIEClient("http://gateway:8080")
        >>> client.create_pool("eval-bench", {"l4": 2})
        >>> result = client.encode("BAAI/bge-m3", {"text": "Hello"}, gpu="eval-bench/l4")
        >>> client.delete_pool("eval-bench")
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
        base_url_headers: Mapping[str, str] | None = None,
        connect_timeout_s: float | None = None,
        read_timeout_s: float | None = None,
        remote: Literal["forbid"] | None = None,
        http_client: httpx.Client | None = None,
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
        self._base_url_headers = copy_base_url_headers(base_url_headers)
        if self._base_url_headers:
            check_base_url_headers_origin(self._base_url)
        self._connect_timeout, self._timeout = resolve_timeouts(timeout_s, connect_timeout_s, read_timeout_s)
        self._default_gpu = gpu
        self._default_options = options
        self._api_key = api_key

        # Multi-pool state: track created pools and their lease renewal threads
        # Key: pool name, Value: (lease_thread, stop_event)
        self._pools: dict[str, tuple[threading.Thread, threading.Event]] = {}
        self._pools_lock = threading.Lock()

        # Legacy pool state (DEPRECATED - for backward compatibility)
        self._pool_spec = pool
        self._pool_created = False
        self._pool_lock = threading.Lock()
        self._lease_renewal_thread: threading.Thread | None = None
        self._lease_renewal_stop = threading.Event()

        # Note: LoRA and model loading retry counters are now local to each method
        # to avoid interference between concurrent requests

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

        # Requests go to the base URL without its userinfo, which is sent as
        # Basic auth instead, so a request URL in a log line or an error
        # cannot carry it.
        request_base_url, base_url_auth = split_base_url_credentials(self._base_url)
        client_kwargs: dict[str, Any] = {
            "base_url": request_base_url,
            "timeout": httpx.Timeout(self._timeout, connect=self._connect_timeout),
            "headers": headers,
            "follow_redirects": False,
        }
        if base_url_auth is not None:
            client_kwargs["auth"] = _OriginBasicAuth(request_base_url, base_url_auth)
        client_kwargs["event_hooks"] = {
            "request": [
                partial(
                    _attach_origin_scoped_headers,
                    base_url=self._base_url,
                    headers=self._base_url_headers,
                )
            ],
            "response": [_read_body_within_deadline],
        }
        self._client: httpx.Client | SingleConnectionClients
        if http_client is None:
            self._client = SingleConnectionClients(
                max_connections=_DEFAULT_MAX_CONNECTIONS if max_connections is None else max_connections,
                **client_kwargs,
            )
        else:
            # The http_client's own base URL would keep the userinfo in every
            # request URL, and its requests could not be confined to the origin.
            if base_url_auth is not None:
                raise ValueError(
                    "http_client cannot be combined with userinfo in base_url; configure auth on it instead"
                )
            if str(http_client.base_url).rstrip("/") != str(httpx.URL(self._base_url)).rstrip("/"):
                raise ValueError("http_client base URL must match base_url")
            if http_client.is_closed or http_client.follow_redirects:
                raise ValueError("http_client must be open with redirects disabled")
            if max_connections is not None:
                raise ValueError("configure connection limits on http_client instead")
            http_client.headers.update(headers)
            http_client.event_hooks["request"].append(partial(_confine_injected_client_origin, base_url=self._base_url))
            http_client.event_hooks["request"].extend(client_kwargs.get("event_hooks", {}).get("request", []))
            # Several clients may share one http_client, and the hook must
            # bound a body once. It runs before the http_client's own response
            # hooks: httpx keeps a body a hook reads, so a hook that read it
            # first would read it with no limit.
            response_hooks = http_client.event_hooks["response"]
            if not any(hook is _read_body_within_deadline for hook in response_hooks):
                http_client.event_hooks["response"] = [_read_body_within_deadline, *response_hooks]
            self._client = http_client
        # Per-thread request evidence lets benchmark callers account for SDK
        # retries without changing normal response payloads.
        self._request_state = threading.local()

        # Safety net: ensure transport is closed even if close() is never called.
        # Uses weakref.finalize so the reference doesn't prevent GC.
        self._finalizer = weakref.finalize(self, _close_transport, self._client)

        # Register cleanup on interpreter exit
        if pool is not None:
            atexit.register(self._cleanup_pool)

        # First-class batch surface.
        self.jobs = _SyncJobs(self)
        # OpenAI-compatible Files + Batches surface — a
        # `base_url` swap makes an `openai` batch caller work unchanged.
        self.files = _SyncFiles(self)
        self.batches = _SyncBatches(self)

    @property
    def base_url(self) -> str:
        """Return the base URL of the SIE server."""
        return self._base_url

    @property
    def last_retry_count(self) -> int:
        """Return SDK retries performed by the latest call in this thread."""
        return int(getattr(self._request_state, "last_retry_count", 0))

    @property
    def last_model_revision(self) -> str | None:
        """Return the deployed execution revision observed on the latest call in this thread.

        The property name is retained for wire compatibility with
        ``X-SIE-Model-Revision``. On a gateway buffered response this is the
        lowercase 64-hex executed bundle/config SHA-256, not the catalog's
        weights revision (for example, a 40-hex Hugging Face commit).
        It is ``None`` when the header is absent, including gateway SSE:
        headers precede the terminal execution evidence. Fully consuming a
        stream does not populate this property from terminal chunk fields.
        """
        value = getattr(self._request_state, "last_model_revision", None)
        return str(value) if value is not None else None

    def _reset_retry_count(self) -> None:
        self._request_state.last_retry_count = 0
        self._request_state.last_model_revision = None

    def _record_retry(self) -> None:
        self._request_state.last_retry_count = self.last_retry_count + 1

    def _get_with_repeat(self, get: Callable[..., httpx.Response], *args: Any, **kwargs: Any) -> httpx.Response:
        """Send a ``GET``, and once more after a lost connection, as aiohttp does in the async client."""
        try:
            return get(*args, **kwargs)
        except _RETRYABLE_TRANSPORT_ERRORS:
            self._record_retry()
            return get(*args, **kwargs)

    def _attempt_timeout(
        self, remaining: float, read_timeout_s: float | None = None, *, final_attempt: bool = False
    ) -> httpx.Timeout:
        """Timeouts for one attempt, capped by the remaining provision budget.

        An explicit per-call ``read_timeout_s`` is honoured as given. See
        :func:`attempt_timeout_cap` for the final attempt.
        """
        cap = attempt_timeout_cap(remaining, final_attempt=final_attempt)
        read = read_timeout_s if read_timeout_s is not None else min(self._timeout, cap)
        connect = min(self._connect_timeout, cap)
        # After a capacity wait, waiting for a pooled connection counts as
        # connecting, so it cannot add a read timeout past the budget.
        return httpx.Timeout(read, connect=connect, pool=connect if final_attempt else read)

    def _attempt_body_limit(
        self, start_time: float, budget_s: float, read_timeout_s: float | None = None, *, final_attempt: bool
    ) -> _BodyLimit:
        """The limit on an attempt's answer, as the async client's total timeout gives.

        The body has one read timeout after its headers arrive, and never less
        than until the end of the budget. The final attempt's answer, sent once
        the budget may be spent, has one read timeout more than that.
        """
        read_s = read_timeout_s if read_timeout_s is not None else self._timeout
        not_after = start_time + budget_s + (read_s if final_attempt else 0.0)
        return _BodyLimit(not_after=not_after, after_headers_s=read_s)

    def _check_server_version(self, response: httpx.Response) -> None:
        revision = response.headers.get(MODEL_REVISION_HEADER)
        self._request_state.last_model_revision = revision if isinstance(revision, str) and revision else None
        if SIEClient._version_warning_logged:
            return
        server_version = response.headers.get(SERVER_VERSION_HEADER)
        if not server_version:
            return
        sdk_version = self._headers.get(SDK_VERSION_HEADER, "unknown")
        warning = check_version_skew(sdk_version, server_version)
        if warning:
            # The warning quotes the server's version header.
            logger.warning("%s", safe_label(warning))
            SIEClient._version_warning_logged = True

    def _follow_modal_continuations(
        self,
        response: httpx.Response,
        *,
        start_time: float,
        budget_s: float,
        accept: str = JSON_CONTENT_TYPE,
        traceparent: str | None = None,
        read_timeout_s: float | None = None,
        final_attempt: bool = False,
        accepted: AcceptedRequest | None,
    ) -> httpx.Response:
        """Consume bounded same-origin Modal 303 result URLs without replaying POST.

        Each fetch uses GET with the attempt's read timeout (``read_timeout_s``,
        else the client's), for at most :data:`MODAL_CONTINUATION_MAX_HOPS`
        hops, and no fetch is made or waited for past one deadline (see
        :func:`continuation_deadline`). Before any capacity wait that deadline
        is the end of the budget. ``final_attempt`` marks the attempt sent
        right after a capacity wait: the server has accepted it, so its result
        is fetched until one read timeout after the later of the end of the
        budget and the arrival of the 303 that started the continuation. A
        deadline that runs out, between fetches or during one, raises
        :class:`ProvisioningError`. Any other timeout raises
        :class:`SIEConnectionError`.

        ``accepted`` describes a non-idempotent request. An error in a
        response that came back through a continuation is then raised as
        final (see :func:`raise_for_accepted_response`), so no retry ladder
        sends the POST again. An idempotent call passes ``None``, and the
        response goes back to its ladder, which may send the request again.
        The argument has no default, so a new caller has to choose.
        """
        request_options: dict[str, Any] = {}
        if traceparent is not None:
            request_options["extensions"] = {"sie_encode_traceparent": traceparent}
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
            try:
                response = self._client.get(
                    path,
                    headers={"Accept": accept},
                    timeout=self._attempt_timeout(left, min(read_s, left)),
                    **_with_body_limit(_BodyLimit(not_after=deadline, whole_body=True), request_options),
                )
            except httpx.TimeoutException as exc:
                if time.monotonic() >= deadline:
                    raise continuation_timeout(budget_s, read_s, final_attempt=final_attempt) from exc
                msg = f"Failed to retrieve the in-flight generation result: {type(exc).__name__}"
                raise SIEConnectionError(msg) from exc
            except httpx.HTTPError as exc:
                if isinstance(exc, _RETRYABLE_TRANSPORT_ERRORS) and not repeated:
                    repeated = True
                    self._record_retry()
                    continue
                msg = f"Failed to retrieve the in-flight generation result: {type(exc).__name__}"
                raise SIEConnectionError(msg) from exc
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

    def _resolve_pool_and_gpu(self, gpu: str | None) -> tuple[str | None, str | None]:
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
                self._ensure_pool_created()
                return self._pool_spec["name"], None
            return None, None

        pool_name, gpu_type = parse_gpu_param(resolved_gpu)

        # If pool name in gpu param matches our pool, ensure it's created
        if pool_name and self._pool_spec and pool_name == self._pool_spec.get("name"):
            self._ensure_pool_created()

        return pool_name, gpu_type

    def _ensure_pool_created(self) -> None:
        """Ensure the pool is created (lazy initialization).

        Thread-safe - uses lock to prevent multiple creation attempts.
        Starts lease renewal background thread after pool creation.
        """
        if self._pool_spec is None:
            return

        with self._pool_lock:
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
                response = self._client.post(
                    "/v1/pools",
                    json=request_body,
                    headers={"Content-Type": JSON_CONTENT_TYPE, "Accept": JSON_CONTENT_TYPE},
                )
            except httpx.ConnectError as e:
                msg = transport_failure_message(
                    e,
                    "POST",
                    self._base_url,
                    "/v1/pools",
                    summary=f"Failed to create pool '{safe_label(pool_name)}': connection error",
                )
                raise SIEConnectionError(msg) from e
            except httpx.RequestError as e:
                raise SIEConnectionError(transport_failure_message(e, "POST", self._base_url, "/v1/pools")) from e

            if not 200 <= response.status_code < 300:
                # Parse error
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

            # Start lease renewal thread
            self._start_lease_renewal()

    def _start_lease_renewal(self) -> None:
        """Start the background lease renewal thread."""
        if self._pool_spec is None or self._lease_renewal_thread is not None:
            return

        self._lease_renewal_stop.clear()
        self._lease_renewal_thread = threading.Thread(
            target=self._lease_renewal_loop,
            name=f"pool-lease-{self._pool_spec['name']}",
            daemon=True,
        )
        self._lease_renewal_thread.start()
        logger.debug("Started lease renewal thread for pool '%s'", safe_label(self._pool_spec["name"]))

    def _lease_renewal_loop(self) -> None:
        """Background thread loop to renew pool lease."""
        if self._pool_spec is None:
            return

        pool_name = self._pool_spec["name"]
        renew_path = pool_renewal_path(pool_name)
        if renew_path is None:
            return

        while not self._lease_renewal_stop.wait(timeout=DEFAULT_LEASE_RENEWAL_INTERVAL_S):
            last_error: Exception | None = None
            for attempt in range(_LEASE_RENEWAL_MAX_RETRIES):
                try:
                    response = self._client.post(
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
                except (httpx.HTTPError, OSError) as e:
                    last_error = e
                    logger.warning(
                        "Error renewing lease for pool '%s': %s (attempt %d/%d)",
                        safe_label(pool_name),
                        type(e).__name__,
                        attempt + 1,
                        _LEASE_RENEWAL_MAX_RETRIES,
                    )
                backoff = min(2.0**attempt, 10.0)
                if self._lease_renewal_stop.wait(timeout=backoff):
                    return
            else:
                if last_error:
                    logger.error(
                        "All %d lease renewal attempts failed for pool '%s': %s",
                        _LEASE_RENEWAL_MAX_RETRIES,
                        safe_label(pool_name),
                        type(last_error).__name__,
                    )

    def _cleanup_pool(self) -> None:
        """Cleanup legacy pool resources on client close."""
        # Stop legacy lease renewal thread
        if self._lease_renewal_thread is not None:
            self._lease_renewal_stop.set()
            self._lease_renewal_thread.join(timeout=5.0)
            self._lease_renewal_thread = None

        # Note: Pool deletion is not done here - pools are GC'd by gateway
        # after inactivity. This allows pool reuse if client reconnects.

    def _cleanup_all_pools(self) -> None:
        """Cleanup all pool lease renewal threads."""
        # Stop all new-style pool threads
        with self._pools_lock:
            for pool_name, (thread, stop_event) in list(self._pools.items()):
                stop_event.set()
                thread.join(timeout=5.0)
            self._pools.clear()

        # Also cleanup legacy pool
        self._cleanup_pool()

    def create_pool(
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

        Pools reserve exclusive GPU capacity for your workload. Use them for:
        - Benchmarks that need consistent performance
        - Evaluations that shouldn't compete with production traffic
        - Isolated environments for testing

        Args:
            name: Pool name (used in gpu="pool_name/machine_profile" routing).
                The gateway stores and routes pool names in lowercase.
            gpus: Optional machine profile requirements for pool readiness, e.g.,
                {"l4": 2, "l4-spot": 1}.
                Keys are machine profile names from cluster config.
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

        Example:
            >>> client.create_pool("eval", {"l4": 2}, bundle="default", minimum_worker_count=1)
            >>> result = client.encode("BAAI/bge-m3", {"text": "Hello"}, gpu="eval/l4")
            >>> client.delete_pool("eval")
        """
        self._reset_retry_count()
        path_segment(name, "pool name")
        with self._pools_lock:
            already_tracking = name in self._pools

        if minimum_worker_count is not None and minimum_worker_count < 0:
            msg = "minimum_worker_count must be >= 0"
            raise ValueError(msg)

        logger.info(
            "Creating/updating pool '%s' with gpus=%s, gpu_caps=%s, bundle=%s",
            safe_label(name),
            safe_label(str(gpus)),
            safe_label(str(gpu_caps)),
            safe_label(str(bundle)),
        )

        # Build pool creation request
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
            response = self._client.post(
                "/v1/pools",
                json=request_body,
                headers={"Content-Type": JSON_CONTENT_TYPE, "Accept": JSON_CONTENT_TYPE},
            )
        except httpx.ConnectError as e:
            msg = transport_failure_message(
                e,
                "POST",
                self._base_url,
                "/v1/pools",
                summary=f"Failed to create pool '{safe_label(name)}': connection error",
            )
            raise SIEConnectionError(msg) from e
        except httpx.RequestError as e:
            raise SIEConnectionError(transport_failure_message(e, "POST", self._base_url, "/v1/pools")) from e

        if not 200 <= response.status_code < 300:
            # Parse error
            error_msg = pool_error_message(response)
            msg = f"Failed to create pool '{safe_label(name)}': {error_msg}"
            raise PoolError(msg, pool_name=name)

        # Pool created successfully
        data = pool_reply(response)
        if data is None:
            msg = f"Failed to create pool '{safe_label(name)}': the reply is not a JSON object"
            raise PoolError(msg, pool_name=name)
        state = pool_state(data)
        logger.info("Pool '%s' created/updated with state '%s'", safe_label(name), safe_label(state))

        # Start lease renewal thread for this pool if this client is not
        # already tracking it. Repeated create_pool calls intentionally still
        # POST so callers can update gpus/gpu_caps on the gateway.
        if not already_tracking:
            self._start_pool_lease_renewal(name)

    def _start_pool_lease_renewal(self, pool_name: str) -> None:
        """Start lease renewal thread for a pool."""
        with self._pools_lock:
            if pool_name in self._pools:
                return
            stop_event = threading.Event()
            thread = threading.Thread(
                target=self._pool_lease_renewal_loop,
                args=(pool_name, stop_event),
                name=f"pool-lease-{pool_name}",
                daemon=True,
            )
            self._pools[pool_name] = (thread, stop_event)
            thread.start()

        logger.debug("Started lease renewal thread for pool '%s'", safe_label(pool_name))

    def _pool_lease_renewal_loop(self, pool_name: str, stop_event: threading.Event) -> None:
        """Background thread loop to renew pool lease."""
        renew_path = pool_renewal_path(pool_name)
        if renew_path is None:
            return
        while not stop_event.wait(timeout=DEFAULT_LEASE_RENEWAL_INTERVAL_S):
            last_error: Exception | None = None
            for attempt in range(_LEASE_RENEWAL_MAX_RETRIES):
                try:
                    response = self._client.post(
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
                except (httpx.HTTPError, OSError) as e:
                    last_error = e
                    logger.warning(
                        "Error renewing lease for pool '%s': %s (attempt %d/%d)",
                        safe_label(pool_name),
                        type(e).__name__,
                        attempt + 1,
                        _LEASE_RENEWAL_MAX_RETRIES,
                    )
                backoff = min(2.0**attempt, 10.0)
                if stop_event.wait(timeout=backoff):
                    return
            else:
                if last_error:
                    logger.error(
                        "All %d lease renewal attempts failed for pool '%s': %s",
                        _LEASE_RENEWAL_MAX_RETRIES,
                        safe_label(pool_name),
                        type(last_error).__name__,
                    )

    def get_pool(self, name: str | None = None) -> PoolInfo | None:
        """Get information about a pool.

        Args:
            name: Pool name to look up. If None, uses the legacy constructor pool.

        Returns:
            PoolInfo if pool exists, None otherwise.

        Raises:
            SIEConnectionError: If unable to connect to the server.
            PoolError: If pool lookup fails.

        Example:
            >>> client.create_pool("eval", {"l4": 2})
            >>> info = client.get_pool("eval")
            >>> print(f"Pool state: {info['status']['state']}, workers: {len(info['status']['assigned_workers'])}")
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
            response = self._get_with_repeat(
                self._client.get,
                f"/v1/pools/{path_segment(pool_name, 'pool name')}",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except httpx.ConnectError as e:
            msg = transport_failure_message(
                e,
                "GET",
                self._base_url,
                f"/v1/pools/{pool_name}",
                summary=f"Failed to get pool '{safe_label(pool_name)}': connection error",
            )
            raise SIEConnectionError(msg) from e
        except httpx.RequestError as e:
            raise SIEConnectionError(
                transport_failure_message(e, "GET", self._base_url, f"/v1/pools/{pool_name}")
            ) from e

        if response.status_code == 404:
            # Pool doesn't exist yet (not created)
            return None

        if not 200 <= response.status_code < 300:
            error_msg = pool_error_message(response)
            msg = f"Failed to get pool '{safe_label(pool_name)}': {error_msg}"
            raise PoolError(msg, pool_name=pool_name)

        data = pool_reply(response)
        if data is None:
            msg = f"Failed to get pool '{safe_label(pool_name)}': the reply is not a JSON object"
            raise PoolError(msg, pool_name=pool_name)
        # Return the nested structure directly (matches PoolInfo TypedDict)
        return PoolInfo(
            name=data.get("name", pool_name),
            spec=data.get("spec", {}),
            status=data.get("status", {}),
        )

    def delete_pool(self, name: str | None = None) -> bool:
        """Delete a pool.

        This explicitly releases pool resources. Normally pools are GC'd
        automatically after inactivity, so this is only needed for
        immediate cleanup.

        Args:
            name: Pool name to delete. If None, uses the legacy constructor pool.

        Returns:
            True if pool was deleted, False if pool didn't exist.

        Raises:
            SIEConnectionError: If unable to connect to the server.
            PoolError: If pool deletion fails.

        Example:
            >>> client.create_pool("eval", {"l4": 2})
            >>> # ... use pool ...
            >>> client.delete_pool("eval")
            True
        """
        # Determine pool name (new API or legacy)
        self._reset_retry_count()
        if name is not None:
            pool_name = name
        elif self._pool_spec is not None:
            pool_name = self._pool_spec["name"]
        else:
            return False

        # Stop lease renewal thread for this pool
        with self._pools_lock:
            if pool_name in self._pools:
                thread, stop_event = self._pools.pop(pool_name)
                stop_event.set()
                thread.join(timeout=5.0)

        # Also handle legacy pool cleanup if this is the legacy pool
        if self._pool_spec is not None and pool_name == self._pool_spec.get("name"):
            self._cleanup_pool()

        try:
            response = self._client.delete(
                f"/v1/pools/{path_segment(pool_name, 'pool name')}",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except httpx.ConnectError as e:
            msg = transport_failure_message(
                e,
                "DELETE",
                self._base_url,
                f"/v1/pools/{pool_name}",
                summary=f"Failed to delete pool '{safe_label(pool_name)}': connection error",
            )
            raise SIEConnectionError(msg) from e
        except httpx.RequestError as e:
            raise SIEConnectionError(
                transport_failure_message(e, "DELETE", self._base_url, f"/v1/pools/{pool_name}")
            ) from e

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

    def close(self) -> None:
        """Close the HTTP client and cleanup pool resources."""
        self._cleanup_all_pools()
        self._client.close()
        self._finalizer.detach()  # Prevent double-close from GC finalizer

    def __enter__(self) -> Self:
        """Enter context manager."""
        return self

    def __exit__(self, *args: object) -> None:
        """Exit context manager."""
        self.close()

    # Use overload for proper type hints when single item vs list
    @overload
    def encode(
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
    def encode(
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

    def encode(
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
        """Encode items into vector representations.

        Args:
            model: Model name to use for encoding (e.g., "BAAI/bge-m3").
            items: Single Item or list of Items to encode.
            output_types: Which outputs to return: ["dense"], ["sparse"], ["dense", "sparse", "multivector"].
                         Default: ["dense"].
            instruction: Task instruction for instruction-tuned models.
            output_dtype: Output dtype: "float32", "float16", "int8", "uint8", "binary", "ubinary".
            is_query: Whether this is a query embedding (vs document). Affects some models
                     that use asymmetric encoding (e.g., BGE, E5). Default: None (model default).
            options: Runtime options dict. Can include "profile" to select a named profile,
                    or individual options like "muvera", "smve", "normalize", etc.
            gpu: Target GPU type (e.g., "l4", "a100-80gb"). Routes request to workers
                with matching GPU. Required when using the gateway with multiple GPU pools.
            traceparent: Optional W3C version-00 context for this logical call,
                unchanged across retries and same-origin continuations. Overrides
                constructor tracing headers without changing the pooled client.
                Inherited tracestate is omitted only when this option is set.
            wait_for_capacity: When True (default), auto-retry transient "not
                enough capacity yet" responses under ``provision_timeout_s`` —
                ``503 PROVISIONING`` (scale-from-zero provisioning);
                ``504`` gateway result timeouts for idempotent queue paths;
                connection failures and connect/pool/write timeouts; and
                transient mid-flight transport errors (``RemoteProtocolError``,
                ``ReadError``, ``WriteError`` — peer severed the connection
                before a complete response arrived). Retries honour the
                server's ``Retry-After`` header when present. When False,
                these surface immediately as ``ProvisioningError`` /
                ``ServerError`` / ``SIEConnectionError``. A read timeout is
                never retried: the request was sent and the server may still
                be processing it, so it raises ``SIEConnectionError``.
                Note: ``503 LORA_LOADING`` is retried regardless of this flag —
                the worker has already accepted the request and is loading the
                adapter. ``503 MODEL_LOADING`` and ``503 RESOURCE_EXHAUSTED``
                follow this flag: when False they raise at once. Their budgets
                are documented under ``ModelLoadingError`` / ``LoraLoadingError`` /
                ``ResourceExhaustedError`` below; the ``RESOURCE_EXHAUSTED``
                branch can be disabled by passing ``max_oom_retries=0``.
                The pre-dispatch admission signals ``429 RATE_LIMIT``,
                ``503 BILLING_CAPACITY_UNAVAILABLE``, ``503 QUEUE_FULL``, and
                ``503 QUEUE_UNAVAILABLE`` (queue backpressure) or
                ``503 KEY_STATE_UNAVAILABLE`` (API key not yet decided) with
                ``Retry-After`` are likewise retried regardless of this flag —
                no work has been published yet — honouring ``Retry-After`` and
                capped by ``provision_timeout_s``. On give-up they raise
                ``RateLimitError`` (429) or the server's terminal 503.
            provision_timeout_s: Maximum time to wait for capacity when wait_for_capacity=True.
                Default: 900 seconds (15 minutes).
            max_oom_retries: Public retry knob capping the number of
                ``503 RESOURCE_EXHAUSTED`` (server-side OOM) retries. Each
                retry uses bounded exponential backoff
                (``compute_oom_backoff``); a backoff longer than the remaining
                ``provision_timeout_s`` is clamped to it and followed by one
                final attempt. ``RESOURCE_EXHAUSTED`` retries run only when
                ``wait_for_capacity`` is True; set
                ``max_oom_retries=0`` to disable them entirely (the first
                OOM surfaces immediately as ``ResourceExhaustedError``).
                Default: ``RESOURCE_EXHAUSTED_MAX_RETRIES`` (3).

        Returns:
            EncodeResult if single item was passed, list[EncodeResult] if list was passed.
            Each result contains the requested output types as numpy arrays.

        Raises:
            RequestError: If the request is invalid (4xx response).
            ServerError: If the server encounters an error (5xx response).
            SIEConnectionError: If unable to connect to the server.
            ProvisioningError: If ``wait_for_capacity=False`` and the gateway
                returns ``503 PROVISIONING`` (scale-from-zero provisioning), or if provisioning
                retries exceed ``provision_timeout_s``.
            ModelLoadingError: If ``503`` ``MODEL_LOADING`` retries exceed
                ``provision_timeout_s`` during worker-side cold-loading of the
                target model, when the remaining budget is 50 ms or less, or at
                once when ``wait_for_capacity=False``.
            LoraLoadingError: If ``503`` ``LORA_LOADING`` retries exhaust the
                (short, fixed) retry budget. The waits stay within
                ``provision_timeout_s``. Note: this branch retries
                regardless of ``wait_for_capacity``.
            ResourceExhaustedError: If ``503`` ``RESOURCE_EXHAUSTED``
                retries exhaust ``max_oom_retries``, when the remaining
                ``provision_timeout_s`` is 50 ms or less, or at once when
                ``wait_for_capacity=False`` or ``max_oom_retries=0``.

        Example:
            >>> # Single item
            >>> result = client.encode("BAAI/bge-m3", {"text": "Hello"})
            >>> result["dense"]  # np.ndarray

            >>> # Batch
            >>> results = client.encode("BAAI/bge-m3", [{"text": "Hello"}, {"text": "World"}])
            >>> len(results)  # 2

            >>> # With GPU selection (for gateway)
            >>> result = client.encode("BAAI/bge-m3", {"text": "Hello"}, gpu="l4")

            >>> # Auto-wait for capacity during scale-up
            >>> result = client.encode(
            ...     "BAAI/bge-m3",
            ...     {"text": "Hello"},
            ...     gpu="l4",
            ...     wait_for_capacity=True,
            ...     provision_timeout_s=900,  # Wait up to 15 min
            ... )

            >>> # Query embedding with instruction (for E5, GTE-Qwen, etc.)
            >>> result = client.encode(
            ...     "Alibaba-NLP/gte-Qwen2-7B-instruct",
            ...     {"text": "What is ML?"},
            ...     instruction="Retrieve passages that answer the question",
            ...     is_query=True,
            ... )

            >>> # Multimodal (CLIP, SigLIP, etc.)
            >>> result = client.encode(
            ...     "openai/clip-vit-base-patch32",
            ...     {"images": ["photo.jpg"]},
            ... )
        """
        self._reset_retry_count()
        validate_encode_traceparent(traceparent)
        request_options: dict[str, Any] = {}
        if traceparent is not None:
            request_options["extensions"] = {"sie_encode_traceparent": traceparent}
        # Track if single item was passed
        single_item = not isinstance(items, list)
        items_list = [items] if single_item else items

        items_for_wire = [convert_encode_item_for_wire(item) for item in items_list]

        # Build request body
        request_body: dict[str, Any] = {"items": items_for_wire}

        # Resolve defaults and pool
        # The model is checked before a legacy pool can be created for it.
        request_path = f"/v1/encode/{model_path(model)}"
        pool_name, resolved_gpu = self._resolve_pool_and_gpu(gpu)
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
                response = self._client.post(
                    request_path,
                    content=body,
                    headers=headers,
                    timeout=request_timeout,
                    **_with_body_limit(
                        self._attempt_body_limit(start_time, timeout, final_attempt=final_attempt), request_options
                    ),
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
                        time.sleep(delay_s)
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
                        time.sleep(delay_s)
                        continue
                if isinstance(e, httpx.TimeoutException):
                    msg = transport_failure_message(
                        e, "POST", self._base_url, f"/v1/encode/{model}", summary="Request timed out"
                    )
                else:
                    msg = transport_failure_message(
                        e,
                        "POST",
                        self._base_url,
                        f"/v1/encode/{model}",
                        summary="Connection lost mid-request",
                        hint="The peer closed the connection before sending a complete response.",
                    )
                raise SIEConnectionError(msg) from e
            except httpx.TimeoutException as e:
                raise SIEConnectionError(read_timeout_message(e, "POST", self._base_url, f"/v1/encode/{model}")) from e
            except httpx.RequestError as e:
                raise SIEConnectionError(
                    transport_failure_message(e, "POST", self._base_url, f"/v1/encode/{model}")
                ) from e

            response = self._follow_modal_continuations(
                response,
                start_time=start_time,
                budget_s=timeout,
                final_attempt=final_attempt,
                accepted=None,
                accept=MSGPACK_CONTENT_TYPE,
                traceparent=traceparent,
            )

            # Short-circuit terminal load failures BEFORE engaging the
            # MODEL_LOADING retry budget. The server emits 502
            # MODEL_LOAD_FAILED for permanent classes (gated repos,
            # missing deps) — retrying would waste 15 minutes on a
            # known-bad configuration.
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
                time.sleep(delay)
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

    def list_models(self) -> list[ModelInfo]:
        """List available models with their capabilities.

        Returns:
            List of ModelInfo dicts with name, loaded status, inputs, outputs, and dims.

        Raises:
            SIEConnectionError: If unable to connect to the server.
            ServerError: If the server encounters an error.

        Example:
            >>> models = client.list_models()
            >>> for m in models:
            ...     print(f"{m['name']}: {m['outputs']}")
            bge-m3: ['dense', 'sparse', 'multivector']
        """
        self._reset_retry_count()
        try:
            response = self._get_with_repeat(
                self._client.get,
                "/v1/models",
                headers={"Accept": JSON_CONTENT_TYPE},  # Models endpoint returns JSON
            )
        except httpx.ConnectError as e:
            msg = transport_failure_message(e, "GET", self._base_url, "/v1/models", summary="Failed to connect")
            raise SIEConnectionError(msg) from e
        except httpx.TimeoutException as e:
            msg = transport_failure_message(e, "GET", self._base_url, "/v1/models", summary="Request timed out")
            raise SIEConnectionError(msg) from e
        except httpx.RequestError as e:
            raise SIEConnectionError(transport_failure_message(e, "GET", self._base_url, "/v1/models")) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)

        return parse_model_list(response)

    def system_one(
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
            >>> result = client.system_one(
            ...     "fastino/GLiNER2.5-Decide",
            ...     "I was charged twice. Please fix this ASAP.",
            ...     {"spam": {"type": "noul", "instructions": "Is this spam?"}},
            ... )
            >>> sorted(result["answers"]["spam"])
            ['answer', 'confidence', 'noul', 'type']
        """
        self._reset_retry_count()
        item, output_schema = system_one_request(state, questions)
        result = self.extract(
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
    def decisions(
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
    def decisions(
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

    def decisions(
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
            >>> batch = client.decisions(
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
        pool_name, resolved_gpu = self._resolve_pool_and_gpu(gpu)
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
                response = self._client.post(
                    "/v1/decisions",
                    content=body,
                    headers=headers,
                    timeout=request_timeout,
                    **_with_body_limit(self._attempt_body_limit(start_time, timeout, final_attempt=final_attempt)),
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
                        time.sleep(delay_s)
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
                        time.sleep(delay_s)
                        continue
                if isinstance(e, httpx.TimeoutException):
                    msg = transport_failure_message(
                        e, "POST", self._base_url, "/v1/decisions", summary="Request timed out"
                    )
                else:
                    msg = transport_failure_message(
                        e,
                        "POST",
                        self._base_url,
                        "/v1/decisions",
                        summary="Connection lost mid-request",
                        hint="The peer closed the connection before sending a complete response.",
                    )
                raise SIEConnectionError(msg) from e
            except httpx.TimeoutException as e:
                raise SIEConnectionError(read_timeout_message(e, "POST", self._base_url, "/v1/decisions")) from e
            except httpx.RequestError as e:
                raise SIEConnectionError(transport_failure_message(e, "POST", self._base_url, "/v1/decisions")) from e

            response = self._follow_modal_continuations(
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
                time.sleep(delay)
                if ladder.count_after_wait:
                    self._record_retry()
                continue

            # Handle errors
            if response.status_code >= HTTP_CLIENT_ERROR:
                handle_error(response)

            # Success - break out of retry loop
            break

        self._check_server_version(response)
        data = parse_terminal_json_object(response, owner="decisions")
        check_decisions_response(data, request_body, request=parse_request_metadata(response.headers))
        attach_request_metadata([data], response.headers, data)
        return cast("DecisionResult | DecisionBatchResult", data)

    def estimate(
        self,
        endpoint: str,
        request: Mapping[str, Any],
        *,
        timeout: float | None = None,
    ) -> CostEstimate:
        """Price a request WITHOUT running it (``POST /v1/estimate``).

        The gateway plans the request through the same reservation planner the
        metered path runs, against the same active rate book, and returns the
        plan instead of holding it: no dispatch, no reservation, no credits
        consumed. The quote is the CONSERVATIVE ceiling the live path would
        hold — settlement bills the authoritative counts against that plan and
        releases the rest, so the real charge is at most ``estimated_credits``.

        Args:
            endpoint: The exact target path, e.g. ``"/v1/encode/BAAI/bge-m3"``
                (native, model in the path) or ``"/v1/chat/completions"``
                (OpenAI-compatible, model in ``request["model"]``).
            request: The verbatim body you would send to ``endpoint``. Passed
                through untouched — a body the SDK reshaped would be a quote
                for a request you never send.
            timeout: Per-call timeout override in seconds.

        Returns:
            :class:`~sie_sdk.types.CostEstimate` with the planned per-dimension
            units, the applied rational rates, the credits, and the active rate
            book's version + digest.

        Raises:
            ValueError: If the envelope arguments are malformed client-side.
            EstimateUnroutableError: If the active book cannot price the
                request. This is the same verdict the real request would get —
                the message names the unpriced identity or the dimension the
                planner could not bound.
            RequestError: If the target body is invalid (4xx), with the same
                status/code the target route itself would return. In particular
                a ``404 MODEL_NOT_FOUND`` means this data plane does not serve
                the model at all — the estimate checks routability, not just
                priceability, so it never quotes a request that would 404.
            SIEConnectionError: If unable to connect to the server.
            ServerError: For other 5xx responses.

        Example:
            >>> quote = client.estimate(
            ...     "/v1/encode/BAAI/bge-m3",
            ...     {"items": [{"text": "Hello"}]},
            ... )
            >>> quote["estimated_credits"]
            1
            >>> quote["rate_book_version"]
            '2026-08-09-production-bootstrap-v3'
        """
        # Every other public method opens with this. Without it `estimate()`
        # inherits whatever `last_retry_count` / `last_model_revision` the
        # PREVIOUS call left on this thread, so a quote taken right after a
        # retried `encode()` reports that encode's retries as its own —
        # contradicting the properties' own "latest call in this thread".
        self._reset_retry_count()
        body = build_estimate_envelope(endpoint, request)
        try:
            response = self._client.post(
                ESTIMATE_PATH,
                json=body,
                headers={
                    "Accept": JSON_CONTENT_TYPE,
                    "Content-Type": JSON_CONTENT_TYPE,
                },
                timeout=timeout if timeout is not None else self._timeout,
            )
        except httpx.ConnectError as e:
            msg = transport_failure_message(e, "POST", self._base_url, ESTIMATE_PATH, summary="Failed to connect")
            raise SIEConnectionError(msg) from e
        except httpx.TimeoutException as e:
            msg = transport_failure_message(e, "POST", self._base_url, ESTIMATE_PATH, summary="Request timed out")
            raise SIEConnectionError(msg) from e
        except httpx.RequestError as e:
            raise SIEConnectionError(transport_failure_message(e, "POST", self._base_url, ESTIMATE_PATH)) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            raise_if_estimate_unroutable(response)
            handle_error(response)

        return parse_cost_estimate(parse_terminal_json_object(response, owner="estimate"))

    def recommend(
        self,
        task: str,
        *,
        target_language: str | None = None,
        timeout: float | None = None,
    ) -> Recommendation:
        """Ask which model to use for a task family (``POST /v1/recommend``).

        Read-only and non-billable: no dispatch, no reservation, no credits.
        The managed gateway answers from evidence compiled into the release it
        is running, so the recommendation and the ``/v1/catalog`` entry it
        names can never disagree.

        The answer always states its ``basis``. ``ranked`` means two or more of
        the family's choices were measured on the same benchmark, so the
        ordering rests on a comparison somebody ran. ``curated`` means evidence
        exists but no two choices share a benchmark, so the pick is the
        catalog's judgement and is labelled as such rather than dressed up as a
        measurement. ``no_evidence`` means the family cites nothing. Read it
        before trusting a pick — that is what it is for.

        Args:
            task: A catalog task family id, e.g. ``"rerank"``. A 404 names
                every id this release recommends for.
            target_language: Optional exact locale code of the language you
                want output in, e.g. ``"ja_JP"``. When the release compared
                the family's choices for that language, ``best`` is that
                language's winner and the answer adds ``target_language`` and
                ``language_evidence_ref``. Any other value, including another
                spelling such as ``"ja-JP"``, returns the answer you would get
                without it. Omit it for the language-independent answer.
            timeout: Per-call timeout override in seconds.

        Returns:
            :class:`~sie_sdk.types.Recommendation` with ``fast`` and/or
            ``best``, each carrying its alias, evidence refs, and
            ``evidence_guarded``. Both are optional: a pick names only a model
            this release can serve, so a family with nothing serveable answers
            200 with its evidence and no picks.

        Raises:
            RequestError: 400 for an empty or malformed ``task`` or a
                non-string ``target_language``; 404 when the task family is
                unknown to this release.
            SIEConnectionError: If unable to connect to the server.
            ServerError: For other 5xx responses.

        Example:
            >>> pick = client.recommend("rerank")
            >>> pick["best"]["alias"]
            'rerank-best'
            >>> pick["basis"]
            'ranked'
            >>> pick = client.recommend("translation", target_language="ja_JP")
            >>> pick["target_language"]
            'ja_JP'
        """
        # Same reason every other public method opens with this: without it the
        # call inherits the previous call's retry/revision state on this thread.
        self._reset_retry_count()
        try:
            response = self._client.post(
                RECOMMEND_PATH,
                json=build_recommend_body(task, target_language),
                headers={
                    "Accept": JSON_CONTENT_TYPE,
                    "Content-Type": JSON_CONTENT_TYPE,
                },
                timeout=timeout if timeout is not None else self._timeout,
            )
        except httpx.ConnectError as e:
            msg = transport_failure_message(e, "POST", self._base_url, RECOMMEND_PATH, summary="Failed to connect")
            raise SIEConnectionError(msg) from e
        except httpx.TimeoutException as e:
            msg = transport_failure_message(e, "POST", self._base_url, RECOMMEND_PATH, summary="Request timed out")
            raise SIEConnectionError(msg) from e
        except httpx.RequestError as e:
            raise SIEConnectionError(transport_failure_message(e, "POST", self._base_url, RECOMMEND_PATH)) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)

        return cast("Recommendation", parse_terminal_json_object(response, owner="recommendation"))

    def get_model(self, model: str) -> ModelInfo:
        """Get details for a specific model.

        Returns model metadata including dimensions, supported inputs/outputs,
        loaded status, and profiles. This is a lightweight call that reads
        from model config — it does not load the model or trigger inference.

        Args:
            model: Model name (e.g., "BAAI/bge-m3").

        Returns:
            ModelInfo dict with name, dims, inputs, outputs, loaded, etc.

        Raises:
            RequestError: If the model is not found (404).
            SIEConnectionError: If unable to connect to the server.
            ServerError: If the server encounters an error.

        Example:
            >>> info = client.get_model("BAAI/bge-m3")
            >>> info["dims"]["dense"]
            1024
        """
        self._reset_retry_count()
        try:
            response = self._get_with_repeat(
                self._client.get,
                f"/v1/models/{model_path(model)}",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except httpx.ConnectError as e:
            msg = transport_failure_message(
                e, "GET", self._base_url, f"/v1/models/{model}", summary="Failed to connect"
            )
            raise SIEConnectionError(msg) from e
        except httpx.TimeoutException as e:
            msg = transport_failure_message(
                e, "GET", self._base_url, f"/v1/models/{model}", summary="Request timed out"
            )
            raise SIEConnectionError(msg) from e
        except httpx.RequestError as e:
            raise SIEConnectionError(transport_failure_message(e, "GET", self._base_url, f"/v1/models/{model}")) from e

        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)

        return cast("ModelInfo", parse_terminal_json_object(response, owner="model"))

    def _detect_endpoint_type(self) -> Literal["cluster", "worker"]:
        """Detect whether base_url is a gateway (cluster) or worker endpoint."""
        try:
            response = self._get_with_repeat(
                self._client.get,
                "/health",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except httpx.HTTPError:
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

    def watch(
        self,
        *,
        mode: Literal["auto", "cluster", "worker"] = "auto",
    ) -> Iterator[StatusMessage]:
        """Stream real-time status updates from the server or gateway.

        Args:
            mode: "cluster" connects to /ws/cluster-status, "worker" to /ws/status.
                "auto" detects gateway vs worker via /health.

        Yields:
            StatusMessage updates (ClusterStatusMessage or WorkerStatusMessage).
        """
        self._reset_retry_count()
        from websockets.exceptions import InvalidStatus, WebSocketException
        from websockets.sync.client import connect

        if mode == "auto":
            detected = self._detect_endpoint_type()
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
                proxy_options: dict[str, Any] = {"proxy": None} if "proxy" in signature(connect).parameters else {}
                with connect(ws_url, additional_headers=self._websocket_headers(ws_url), **proxy_options) as ws:
                    for message in ws:
                        yield watch_message_data(message, self._base_url, ws_url)
                return
            except InvalidStatus as e:
                status = (
                    getattr(e, "status_code", None)
                    or getattr(e, "status", None)
                    or getattr(getattr(e, "response", None), "status_code", None)
                )
                raise RequestError(f"WebSocket connection failed: {status}") from e
            except WebSocketException as e:
                raise SIEConnectionError(
                    transport_failure_message(e, "GET", self._base_url, ws_url, summary="WebSocket error")
                ) from e
            except OSError as e:
                raise SIEConnectionError(
                    transport_failure_message(e, "GET", self._base_url, ws_url, summary="WebSocket error")
                ) from e

    def get_capacity(self, *, gpu: str | None = None) -> CapacityInfo:
        """Get current cluster capacity information.

        Queries the gateway's /health endpoint for cluster state. Useful for
        checking if specific GPU types are available before sending requests.

        Args:
            gpu: Optional filter to check specific GPU type availability.

        Returns:
            CapacityInfo with worker count, GPU types, and worker details.
            If gpu is specified, only workers with matching GPU are included.

        Raises:
            SIEConnectionError: If unable to connect to the server.
            ServerError: If the server encounters an error.
            RequestError: If the endpoint is not available (e.g., worker, not gateway).

        Example:
            >>> # Check cluster state
            >>> capacity = client.get_capacity()
            >>> print(f"Workers: {capacity['worker_count']}, GPUs: {capacity['live_gpu_types']}")
            Workers: 4, GPUs: ['l4', 'a100-80gb']

            >>> # Check if L4 GPUs are available
            >>> capacity = client.get_capacity(gpu="l4")
            >>> if capacity["worker_count"] > 0:
            ...     print("L4 workers available")
        """
        self._reset_retry_count()
        try:
            response = self._get_with_repeat(
                self._client.get,
                "/health",
                headers={"Accept": JSON_CONTENT_TYPE},
            )
        except httpx.ConnectError as e:
            msg = transport_failure_message(e, "GET", self._base_url, "/health", summary="Failed to connect")
            raise SIEConnectionError(msg) from e
        except httpx.TimeoutException as e:
            msg = transport_failure_message(e, "GET", self._base_url, "/health", summary="Request timed out")
            raise SIEConnectionError(msg) from e
        except httpx.RequestError as e:
            raise SIEConnectionError(transport_failure_message(e, "GET", self._base_url, "/health")) from e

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

    def wait_for_capacity(
        self,
        gpu: str,
        *,
        model: str | None = None,
        timeout_s: float | None = None,
        poll_interval_s: float = 5.0,
    ) -> CapacityInfo:
        """Wait for GPU capacity to become available.

        Polls the gateway until workers with the specified GPU type are online.
        This is useful for pre-warming the cluster before running benchmarks.

        Note: This triggers capacity requests by sending a warmup encode request
        with wait_for_capacity=True. If you just want to check capacity without
        triggering scale-up, use get_capacity() instead.

        Args:
            gpu: GPU type to wait for (e.g., "l4", "a100-80gb").
            model: Optional model to use for warmup request. If provided, sends
                a warmup encode request which may trigger model loading.
            timeout_s: Maximum time to wait for capacity. Default: 900s (15 min).
            poll_interval_s: How often to check capacity. Default: 5s.

        Returns:
            CapacityInfo once capacity is available.

        Raises:
            ProvisioningError: If timeout is exceeded waiting for capacity. A lost
                connection and a 429, 502, 503 or 504 reply do not end the wait.
            RequestError: If the server refuses the request (for example 401 or
                403), or the endpoint is a worker, not a gateway.
            ServerError: For other 5xx responses.

        Example:
            >>> # Wait for L4 capacity before running benchmarks
            >>> capacity = client.wait_for_capacity("l4", timeout_s=300)
            >>> print(f"Ready with {capacity['worker_count']} L4 workers")

            >>> # Wait and pre-load a model
            >>> capacity = client.wait_for_capacity("l4", model="BAAI/bge-m3")
        """
        self._reset_retry_count()
        timeout = timeout_s if timeout_s is not None else DEFAULT_PROVISION_TIMEOUT_S
        start_time = time.monotonic()

        # If model is specified, use encode with wait_for_capacity to trigger
        # both scale-up and model loading
        if model:
            self.encode(
                model,
                Item(text="warmup"),
                gpu=gpu,
                wait_for_capacity=True,
                provision_timeout_s=timeout,
            )
            # After successful encode, get capacity info
            return self.get_capacity(gpu=gpu)

        # Otherwise, poll capacity until workers are available
        while True:
            try:
                capacity = self.get_capacity(gpu=gpu)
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
            time.sleep(delay)

    def score(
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

        Sends query and items to the server, which encodes and computes scores
        (cross-encoder or MaxSim depending on the model).

        For client-side MaxSim with pre-encoded multivectors, use
        :func:`sie_sdk.scoring.maxsim` directly.

        Args:
            model: Model name to use for scoring (must support reranking).
            query: Query item (e.g., ``{"text": "query text"}``).
            items: List of items to score against the query.
            instruction: Optional instruction for instruction-tuned models.
            options: Runtime options dict. Can include "profile" to select a named profile.
            gpu: Target GPU type (e.g., "l4", "a100-80gb"). Routes request to workers
                with matching GPU.
            wait_for_capacity: When True (default), auto-retry transient "not
                enough capacity yet" responses under ``provision_timeout_s`` —
                ``503 PROVISIONING`` (scale-from-zero provisioning);
                ``504`` gateway result timeouts for idempotent queue paths;
                connection failures and connect/pool/write timeouts; and
                transient mid-flight transport errors (``RemoteProtocolError``,
                ``ReadError``, ``WriteError`` — peer severed the connection
                before a complete response arrived). Retries honour the
                server's ``Retry-After`` header when present. When False,
                these surface immediately as ``ProvisioningError`` /
                ``ServerError`` / ``SIEConnectionError``. A read timeout is
                never retried: the request was sent and the server may still
                be processing it, so it raises ``SIEConnectionError``.
                Note: ``503 LORA_LOADING`` is retried regardless of this flag —
                the worker has already accepted the request and is loading the
                adapter. ``503 MODEL_LOADING`` and ``503 RESOURCE_EXHAUSTED``
                follow this flag: when False they raise at once. Their budgets
                are documented under ``ModelLoadingError`` / ``LoraLoadingError`` /
                ``ResourceExhaustedError`` below; the
                ``RESOURCE_EXHAUSTED`` branch can be disabled by passing
                ``max_oom_retries=0``. The pre-dispatch admission signals
                ``429 RATE_LIMIT``, ``503 BILLING_CAPACITY_UNAVAILABLE``,
                ``503 QUEUE_FULL``, and ``503 QUEUE_UNAVAILABLE`` (queue
                backpressure) or ``503 KEY_STATE_UNAVAILABLE`` (API key not
                yet decided) with ``Retry-After`` are likewise retried
                regardless of this flag — no work has been published yet — honouring
                ``Retry-After`` and capped by ``provision_timeout_s``. On
                give-up they raise ``RateLimitError`` (429) or the server's
                terminal 503.
            provision_timeout_s: Maximum time to wait for capacity when wait_for_capacity=True.
                Default: 900 seconds (15 minutes).
            max_oom_retries: Public retry knob capping the number of
                ``503 RESOURCE_EXHAUSTED`` (server-side OOM) retries. Each
                retry uses bounded exponential backoff
                (``compute_oom_backoff``); a backoff longer than the remaining
                ``provision_timeout_s`` is clamped to it and followed by one
                final attempt. ``RESOURCE_EXHAUSTED`` retries run only when
                ``wait_for_capacity`` is True; set
                ``max_oom_retries=0`` to disable them entirely.
                Default: ``RESOURCE_EXHAUSTED_MAX_RETRIES`` (3).

        Returns:
            ScoreResult containing the model name, query_id, and sorted scores.
            Scores are sorted by relevance (descending), with rank 0 being most relevant.

        Raises:
            RequestError: If the request is invalid (4xx response).
            ServerError: If the server encounters an error (5xx response).
            SIEConnectionError: If unable to connect to the server.
            ProvisioningError: If ``wait_for_capacity=False`` and the gateway
                returns ``503 PROVISIONING`` (scale-from-zero provisioning), or if provisioning
                retries exceed ``provision_timeout_s``.
            ModelLoadingError: If ``503`` ``MODEL_LOADING`` retries exceed
                ``provision_timeout_s`` during worker-side cold-loading of the
                target model, when the remaining budget is 50 ms or less, or at
                once when ``wait_for_capacity=False``.
            LoraLoadingError: If ``503`` ``LORA_LOADING`` retries exhaust the
                (short, fixed) retry budget. The waits stay within
                ``provision_timeout_s``. Note: this branch retries
                regardless of ``wait_for_capacity``.
            ResourceExhaustedError: If ``503`` ``RESOURCE_EXHAUSTED``
                retries exhaust ``max_oom_retries``, when the remaining
                ``provision_timeout_s`` is 50 ms or less, or at once when
                ``wait_for_capacity=False`` or ``max_oom_retries=0``.

        Example:
            >>> result = client.score(
            ...     "BAAI/bge-reranker-v2-m3",
            ...     query={"text": "What is machine learning?"},
            ...     items=[{"text": "ML is AI..."}, {"text": "Python is..."}],
            ... )
        """
        self._reset_retry_count()
        # Resolve defaults and pool
        # The model is checked before a legacy pool can be created for it.
        request_path = f"/v1/score/{model_path(model)}"
        pool_name, resolved_gpu = self._resolve_pool_and_gpu(gpu)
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
                response = self._client.post(
                    request_path,
                    content=body,
                    headers=headers,
                    timeout=request_timeout,
                    **_with_body_limit(self._attempt_body_limit(start_time, timeout, final_attempt=final_attempt)),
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
                        time.sleep(delay_s)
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
                        time.sleep(delay_s)
                        continue
                if isinstance(e, httpx.TimeoutException):
                    msg = transport_failure_message(
                        e, "POST", self._base_url, f"/v1/score/{model}", summary="Request timed out"
                    )
                else:
                    msg = transport_failure_message(
                        e,
                        "POST",
                        self._base_url,
                        f"/v1/score/{model}",
                        summary="Connection lost mid-request",
                        hint="The peer closed the connection before sending a complete response.",
                    )
                raise SIEConnectionError(msg) from e
            except httpx.TimeoutException as e:
                raise SIEConnectionError(read_timeout_message(e, "POST", self._base_url, f"/v1/score/{model}")) from e
            except httpx.RequestError as e:
                raise SIEConnectionError(
                    transport_failure_message(e, "POST", self._base_url, f"/v1/score/{model}")
                ) from e

            response = self._follow_modal_continuations(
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
                time.sleep(delay)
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
        response_data = parse_terminal_msgpack_object(response, owner="score")

        # Build ScoreResult
        request_metadata = parse_request_metadata(response.headers)
        result = parse_score_result(response_data, request=request_metadata, status_code=response.status_code)
        validate_batch_result_count(
            result["scores"], items_for_wire, model, operation="score", request=request_metadata
        )
        attach_request_metadata([result], response.headers, response_data)
        return result

    def generate(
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
        """Generate text from a prompt (walking-skeleton SDK surface).

        This method returns the aggregated outcome: the worker streams
        chunks to the gateway, the gateway aggregates, and the SDK
        returns the assembled result plus SIE-native timing metadata
        (``ttft_ms``, ``tpot_ms``, ``attempt_id``). To consume chunks as
        they arrive, use :meth:`stream_generate` instead.

        Args:
            model: Model name. HF-style IDs such as
                ``"Qwen/Qwen3-4B-Instruct-2507"`` are normalized to the
                gateway's SIE-safe path id
                ``"Qwen__Qwen3-4B-Instruct-2507"`` for this endpoint.
            prompt: Raw continuation input for text-only requests, passed
                unchanged without a chat template. Served template settings
                such as ``enable_thinking`` and ``guardian_config`` do not
                apply to raw input. Use :meth:`chat_completions` with messages
                for chat, instruction-based structured output, and guard checks.
            max_new_tokens: Hard cap on output tokens.
            images: Optional native image inputs. When present, the worker
                renders one user turn containing the images and ``prompt``
                through the model's own chat template before generation.
            temperature: Sampling temperature override. Omit to use the
                selected model profile's default.
            top_p: Nucleus sampling cutoff override. Omit to use the selected
                model profile's default.
            stop: Optional list of stop strings.
            frequency_penalty: OpenAI-compatible frequency penalty in ``[-2, 2]``.
            presence_penalty: OpenAI-compatible presence penalty in ``[-2, 2]``.
            grammar: Optional native structured-output grammar. Set exactly
                one of ``json_schema``, ``regex``, or ``ebnf``.
            seed: Optional signed 64-bit per-request sampling seed. Exact
                reproducibility depends on the active generation backend and
                deployment configuration.
            logit_bias: Optional token-id-to-bias map.
            routing_key: Optional stable request routing key.
            prompt_cache_key: Optional prompt cache affinity key.
            safety_identifier: Optional opaque privacy-preserving safety id.
            lora_adapter: Optional served LoRA adapter name.
            options: Governed generation runtime options. Client defaults are
                shallow-merged below per-call values, and explicit typed
                sampler arguments win. Select non-default profiles through the
                ``model:profile`` identity rather than ``options.profile``.
            gpu: Target GPU type / pool spec; see ``encode``.
            wait_for_capacity: Auto-retry 503 PROVISIONING responses
                under ``provision_timeout_s``. See ``encode``. Unlike the
                idempotent encode/score/extract paths, a ``504`` gateway
                timeout is NOT retried here: generation is non-idempotent
                and a 504 is a post-publish timeout, so retrying could
                double-bill an inference. A ``504`` is surfaced as a
                terminal :class:`ServerError`. Pass ``False`` to surface
                pre-execution provisioning responses without retrying them.
                ``503 MODEL_LOADING`` and ``503 RESOURCE_EXHAUSTED`` follow this
                flag too, as in encode/score/extract: when False they raise at
                once. The pre-dispatch admission signals ``429 RATE_LIMIT``,
                ``503 BILLING_CAPACITY_UNAVAILABLE``, ``503 QUEUE_FULL``, and
                ``503 QUEUE_UNAVAILABLE`` or ``503 KEY_STATE_UNAVAILABLE``
                with ``Retry-After`` are also retried regardless of this
                flag — they reject the request before any generation is
                published, so retrying cannot double-bill — honouring
                ``Retry-After`` and capped by ``provision_timeout_s``; on
                give-up they raise ``RateLimitError`` (429) or the server's
                terminal 503.
            provision_timeout_s: Maximum time to wait for capacity. A wait
                that reaches it is followed by one final attempt with the
                client's own timeouts. After any capacity wait, a result the
                server redirects that attempt to is fetched with GET even
                once the budget is spent. The call can then run past
                ``provision_timeout_s`` by about the connect timeout, one
                read timeout for the request and one more shared by all
                result fetches. Uploads, headers and interim ``1xx``
                responses are limited only per write or per read.
            max_oom_retries: Maximum number of worker-side
                ``503 RESOURCE_EXHAUSTED`` retries.
            read_timeout_s: Seconds to wait for the complete response once
                the request is sent. Defaults to the client's
                ``read_timeout_s``, capped by the remaining
                ``provision_timeout_s``; an explicit value is used as given.
                Set it to at least the model profile's ``overall_timeout_s``
                for long generations. A read timeout is never retried.

        Returns:
            :class:`GenerateResult` with text, usage, finish_reason, and
            timing metadata.

        Raises:
            ServerError: On a ``504`` gateway timeout (post-publish, not
                retried) or other 5xx responses.
        """
        self._reset_retry_count()
        resolved_grammar = validate_generate_grammar(grammar) if grammar is not None else None
        # The model is checked before a legacy pool can be created for it.
        safe_model = model.replace("/", "__")
        request_path = f"/v1/generate/{model_path(safe_model)}"
        pool_name, resolved_gpu = self._resolve_pool_and_gpu(gpu)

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
                response = self._client.post(
                    request_path,
                    content=body,
                    headers=headers,
                    timeout=request_timeout,
                    **_with_body_limit(
                        self._attempt_body_limit(start_time, timeout, read_timeout_s, final_attempt=final_attempt)
                    ),
                )
            except _CONNECT_PHASE_ERRORS as e:
                # A connect-phase failure happens *before* the request is
                # sent, so no generation could have started — safe to retry.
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
                        time.sleep(delay_s)
                        continue
                msg = transport_failure_message(
                    e, "POST", self._base_url, f"/v1/generate/{safe_model}", summary="Failed to connect"
                )
                raise SIEConnectionError(msg) from e
            except _MID_FLIGHT_TRANSPORT_ERRORS as e:
                # Unlike the idempotent encode/score/extract paths, generation
                # is NOT idempotent and carries no dedup key. By the time these
                # mid-flight errors fire (read/write timeout, peer reset) the
                # request body has already been sent and the worker may be — or
                # have finished — generating. Retrying would issue a *second*
                # billable generation with a different completion, so surface
                # the error instead of silently re-running.
                if isinstance(e, httpx.TimeoutException):
                    msg = transport_failure_message(
                        e, "POST", self._base_url, f"/v1/generate/{safe_model}", summary="Request timed out"
                    )
                else:
                    msg = transport_failure_message(
                        e,
                        "POST",
                        self._base_url,
                        f"/v1/generate/{safe_model}",
                        summary="Connection lost mid-request",
                        hint="The peer closed the connection before sending a complete response.",
                    )
                raise SIEConnectionError(msg) from e
            except httpx.RequestError as e:
                raise SIEConnectionError(
                    transport_failure_message(e, "POST", self._base_url, f"/v1/generate/{safe_model}")
                ) from e

            response = self._follow_modal_continuations(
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
                time.sleep(delay)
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

    def responses(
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
        """Create one non-streaming OpenAI-compatible Responses result.

        The gateway serves Responses statelessly as a translation onto chat
        completions: send the whole conversation in ``input`` every turn,
        including earlier ``output`` items and the tool results that answer
        them. Stored responses, background mode and hosted tools are not
        supported. For streaming use :meth:`stream_responses`.

        Generation is non-idempotent. Only explicit pre-execution 503
        PROVISIONING / MODEL_LOADING / RESOURCE_EXHAUSTED responses,
        pre-dispatch admission rejections (see :meth:`generate`) and
        connect-before-send failures are retried. Mid-flight transport errors,
        read timeouts and post-publish 504 responses are terminal so a retry
        cannot double-bill or create a second completion.

        Args:
            model: Model name to use for generation.
            input: Raw prompt string or typed input items: messages (text and,
                on user messages, base64 ``data:`` image parts), function and
                custom tool calls, and their outputs.
            instructions: Optional system text placed before any leading
                system or developer messages.
            max_output_tokens: Optional hard cap on output tokens.
            temperature: Optional sampling temperature override.
            top_p: Optional nucleus sampling cutoff override.
            seed: Optional signed 64-bit per-request sampling seed.
            tools: Optional function and custom tool definitions.
            tool_choice: Optional ``"auto"``, ``"none"``, ``"required"``, or a
                named declared tool.
            parallel_tool_calls: Optional parallel tool calls toggle.
            reasoning: Optional reasoning configuration; ``effort`` is checked
                against the model's advertised reasoning efforts.
            text: Optional output configuration; ``format`` selects text,
                JSON object, or JSON Schema output.
            metadata: Optional string key/value metadata.
            prompt_cache_key: Optional prompt cache affinity key.
            user: Optional end-user identifier.
            safety_identifier: Optional opaque privacy-preserving safety id.
            gpu: Target GPU type or pool spec; see :meth:`encode`.
            wait_for_capacity: Auto-retry ``503 PROVISIONING`` responses
                under ``provision_timeout_s``. ``503 MODEL_LOADING`` and
                ``503 RESOURCE_EXHAUSTED`` follow this flag too: when False
                they raise at once.
            provision_timeout_s: Maximum time to wait for capacity.
            max_oom_retries: Maximum number of worker-side
                ``503 RESOURCE_EXHAUSTED`` retries.
            read_timeout_s: Seconds to wait for the complete response once
                the request is sent; see :meth:`generate`.

        Returns:
            A typed :class:`ResponseResult`.

        Raises:
            ProvisioningError: If capacity is unavailable and waiting is
                disabled, or the provisioning timeout is exceeded.
            ModelLoadingError: If worker-side model-loading retries time out.
            ResourceExhaustedError: If worker-side OOM retries are exhausted.
            ServerError: On post-publish ``504`` or other server errors.
            SIEConnectionError: If the request cannot be sent safely or the
                connection fails after sending.
        """
        self._reset_retry_count()
        pool_name, resolved_gpu = self._resolve_pool_and_gpu(gpu)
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
                response = self._client.post(
                    "/v1/responses",
                    content=body,
                    headers=headers,
                    timeout=self._attempt_timeout(remaining, read_timeout_s, final_attempt=final_attempt),
                    **_with_body_limit(
                        self._attempt_body_limit(start_time, timeout, read_timeout_s, final_attempt=final_attempt)
                    ),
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
                        time.sleep(delay_s)
                        continue
                msg = transport_failure_message(e, "POST", self._base_url, "/v1/responses", summary="Failed to connect")
                raise SIEConnectionError(msg) from e
            except _MID_FLIGHT_TRANSPORT_ERRORS as e:
                msg = transport_failure_message(
                    e, "POST", self._base_url, "/v1/responses", summary="Connection lost mid-request"
                )
                raise SIEConnectionError(msg) from e
            except httpx.RequestError as e:
                raise SIEConnectionError(transport_failure_message(e, "POST", self._base_url, "/v1/responses")) from e

            response = self._follow_modal_continuations(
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
            time.sleep(delay)
            after_capacity_wait = True

        self._check_server_version(response)
        data = parse_terminal_json_object(response, owner="Responses")
        attach_request_metadata([data], response.headers, data)
        return cast("ResponseResult", data)

    def stream_responses(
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
    ) -> Iterator[ResponseStreamEvent]:
        """Streaming OpenAI-compatible Responses result.

        Takes the request fields of :meth:`responses` and yields
        :class:`ResponseStreamEvent` events in ``sequence_number`` order:
        ``response.created`` and ``response.in_progress``, then output item,
        content part, text delta and tool call argument events, and finally
        ``response.completed`` or ``response.incomplete`` carrying the whole
        result with ``usage``. A ``response.failed`` event or an error event
        raises :class:`ServerError` with the failure code instead of being
        yielded, and :class:`SIEConnectionError` is raised if the stream ends
        before a terminal event. Breaking out of the iterator early closes the
        stream so the worker stops generating. Capacity retries before the
        first event match :meth:`stream_chat_completions`.
        """
        self._reset_retry_count()
        pool_name, resolved_gpu = self._resolve_pool_and_gpu(gpu)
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
        yield from self._stream_sse_chunks(
            "/v1/responses",
            body,
            headers,
            model=model,
            resolved_gpu=resolved_gpu,
            wait_for_capacity=wait_for_capacity,
            provision_timeout_s=provision_timeout_s,
            max_oom_retries=max_oom_retries,
        )

    def chat_completions(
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

        Mirrors the subset of OpenAI's ``chat.completions.create`` the gateway
        honours. For token streaming use :meth:`stream_chat_completions`.
        Generation is non-idempotent, so — like :meth:`generate` — only
        pre-execution capacity signals and pre-dispatch admission rejections
        are retried; a 504 (post-publish) surfaces as :class:`ServerError`.
        ``read_timeout_s`` sets how long to wait for the complete response
        once the request is sent; see :meth:`generate`.

        Typed kwargs cover the full gateway-supported field set (see
        :func:`build_chat_body` for the canonical list); ``extra_body`` is
        still merged last for forward-compat fields the typed surface does
        not name yet.
        """
        self._reset_retry_count()
        pool_name, resolved_gpu = self._resolve_pool_and_gpu(gpu)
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
                response = self._client.post(
                    "/v1/chat/completions",
                    content=body,
                    headers=headers,
                    timeout=self._attempt_timeout(remaining, read_timeout_s, final_attempt=final_attempt),
                    **_with_body_limit(
                        self._attempt_body_limit(start_time, timeout, read_timeout_s, final_attempt=final_attempt)
                    ),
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
                        time.sleep(delay_s)
                        continue
                msg = transport_failure_message(
                    e, "POST", self._base_url, "/v1/chat/completions", summary="Failed to connect"
                )
                raise SIEConnectionError(msg) from e
            except _MID_FLIGHT_TRANSPORT_ERRORS as e:
                # Non-idempotent: a mid-flight failure may have already started
                # a generation, so surface it instead of silently re-running.
                msg = transport_failure_message(
                    e, "POST", self._base_url, "/v1/chat/completions", summary="Connection lost mid-request"
                )
                raise SIEConnectionError(msg) from e
            except httpx.RequestError as e:
                raise SIEConnectionError(
                    transport_failure_message(e, "POST", self._base_url, "/v1/chat/completions")
                ) from e

            response = self._follow_modal_continuations(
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
            time.sleep(delay)
            after_capacity_wait = True

        self._check_server_version(response)
        data = parse_terminal_json_object(response, owner="chat completion")
        attach_request_metadata([data], response.headers, data)
        return cast("ChatCompletion", data)

    def stream_chat_completions(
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
    ) -> Iterator[ChatCompletionChunk]:
        """Streaming OpenAI-compatible chat completion.

        Yields :class:`ChatCompletionChunk` events. Pass
        ``stream_options={"include_usage": True}`` to receive a final
        usage-only chunk (``choices: []``) before the stream ends. Raises
        :class:`ServerError` if the gateway emits a mid-stream error chunk, or
        :class:`SIEConnectionError` if the response ends before completion;
        breaking out of the iterator early closes the stream so the worker
        stops generating.

        ``best_of`` is intentionally not exposed on the streaming surface —
        the gateway rejects ``best_of`` together with ``stream: true``.
        """
        self._reset_retry_count()
        pool_name, resolved_gpu = self._resolve_pool_and_gpu(gpu)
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
        yield from self._stream_sse_chunks(
            "/v1/chat/completions",
            body,
            headers,
            model=model,
            resolved_gpu=resolved_gpu,
            wait_for_capacity=wait_for_capacity,
            provision_timeout_s=provision_timeout_s,
            max_oom_retries=max_oom_retries,
        )

    def stream_generate(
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
    ) -> Iterator[GenerateChunk]:
        """Streaming SIE-native generation (``/v1/generate/{model}``).

        Yields :class:`GenerateChunk` events; the terminal chunk carries
        ``done: true`` plus ``usage`` / ``ttft_ms``. Error semantics match
        :meth:`stream_chat_completions`.

        Successful terminal chunks may carry the optional complete pair
        ``execution_identity_sha256`` / ``execution_binding_sha256``.
        These worker-origin digests are distinct from the catalog weights
        revision and :attr:`last_model_revision`; gateway SSE omits the
        ``X-SIE-Model-Revision`` header.

        Text-only prompts are raw continuation input, as in :meth:`generate`.
        Use :meth:`stream_chat_completions` to apply the served chat template.
        """
        self._reset_retry_count()
        resolved_grammar = validate_generate_grammar(grammar) if grammar is not None else None
        # The model is checked before a legacy pool can be created for it.
        safe_model = model.replace("/", "__")
        request_path = f"/v1/generate/{model_path(safe_model)}"
        pool_name, resolved_gpu = self._resolve_pool_and_gpu(gpu)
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
        yield from self._stream_sse_chunks(
            request_path,
            body,
            headers,
            model=model,
            resolved_gpu=resolved_gpu,
            wait_for_capacity=wait_for_capacity,
            provision_timeout_s=provision_timeout_s,
            max_oom_retries=max_oom_retries,
        )

    def _stream_sse_chunks(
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
    ) -> Iterator[Any]:
        """Open an SSE stream (with pre-stream provisioning retry) and yield chunks.

        Shared by :meth:`stream_chat_completions`, :meth:`stream_responses`
        and :meth:`stream_generate`.
        Pre-execution capacity errors are retried when they arrive either as
        an HTTP 503 or as the first SSE event. Once a chunk has been yielded a
        failure is terminal (non-idempotent). Yielding inside the ``with``
        keeps the stream open while the caller consumes it; an early ``break``
        tears the context down and the worker sees the disconnect.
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
            # The budget limits only the wait for a connection. An open stream
            # has the client's own timeout for each read, however long it runs.
            stream_timeout = self._attempt_timeout(remaining, final_attempt=final_attempt)
            stream_timeout.read = stream_timeout.write = self._timeout
            try:
                with self._client.stream(
                    "POST",
                    url,
                    content=body,
                    headers=headers,
                    timeout=stream_timeout,
                ) as response:
                    if response.status_code != 200:
                        # Buffer the body so the decision helper can read the
                        # error code, then either sleep-retry or raise.
                        response.read()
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
                        self._record_retry()
                    else:
                        self._check_server_version(response)
                        yielded_chunk = False
                        chat_choices = None
                        if url == "/v1/chat/completions":
                            chat_choices = json.loads(body).get("n")
                            if chat_choices is None:
                                chat_choices = 1
                        completion = SSECompletion(chat_choices=chat_choices, responses=url == "/v1/responses")
                        for payload in iter_sse_payloads(iter_text_lines(response.iter_bytes()), completion=completion):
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
                                        # json.dumps escapes a lone surrogate in
                                        # the server's text, which httpx's own
                                        # UTF-8 encoding of json= cannot carry.
                                        capacity_response = httpx.Response(
                                            HTTP_SERVICE_UNAVAILABLE,
                                            content=json.dumps(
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
                                            headers=error_headers or None,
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
                                        self._record_retry()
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
                        time.sleep(delay_s)
                        continue
                msg = transport_failure_message(e, "POST", self._base_url, url, summary="Failed to connect")
                raise SIEConnectionError(msg) from e
            except _MID_FLIGHT_TRANSPORT_ERRORS as e:
                # Mid-stream/connection failure: non-idempotent, do not retry.
                msg = transport_failure_message(e, "POST", self._base_url, url, summary="Connection lost during stream")
                raise SIEConnectionError(msg) from e
            except httpx.RequestError as e:
                raise SIEConnectionError(transport_failure_message(e, "POST", self._base_url, url)) from e
            # Reached only on the non-200 pre-stream retry path.
            if retry_delay is not None:
                time.sleep(retry_delay)
                after_capacity_wait = True

    # Use overload for proper type hints when single item vs list
    @overload
    def extract(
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
    def extract(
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

    def extract(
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
        """Extract entities or structured data from items.

        Args:
            model: Model name to use for extraction (e.g., "urchade/gliner_multi-v2.1").
            items: Single Item or list of Items to extract from.
            labels: Entity types to extract (e.g., ["person", "organization"]).
            output_schema: JSON schema for structured extraction output.
            instruction: Optional instruction for extraction.
            options: Runtime options dict. Can include "profile" to select a named profile.
            gpu: Target GPU type (e.g., "l4", "a100-80gb"). Routes request to workers
                with matching GPU.
            wait_for_capacity: When True (default), auto-retry transient "not
                enough capacity yet" responses under ``provision_timeout_s`` —
                ``503 PROVISIONING`` (scale-from-zero provisioning);
                ``504`` gateway result timeouts for idempotent queue paths;
                connection failures and connect/pool/write timeouts; and
                transient mid-flight transport errors (``RemoteProtocolError``,
                ``ReadError``, ``WriteError`` — peer severed the connection
                before a complete response arrived). Retries honour the
                server's ``Retry-After`` header when present. When False,
                these surface immediately as ``ProvisioningError`` /
                ``ServerError`` / ``SIEConnectionError``. A read timeout is
                never retried: the request was sent and the server may still
                be processing it, so it raises ``SIEConnectionError``.
                Note: ``503 LORA_LOADING`` is retried regardless of this flag —
                the worker has already accepted the request and is loading the
                adapter. ``503 MODEL_LOADING`` and ``503 RESOURCE_EXHAUSTED``
                follow this flag: when False they raise at once. Their budgets
                are documented under ``ModelLoadingError`` / ``LoraLoadingError`` /
                ``ResourceExhaustedError`` below; the
                ``RESOURCE_EXHAUSTED`` branch can be disabled by passing
                ``max_oom_retries=0``. The pre-dispatch admission signals
                ``429 RATE_LIMIT``, ``503 BILLING_CAPACITY_UNAVAILABLE``,
                ``503 QUEUE_FULL``, and ``503 QUEUE_UNAVAILABLE`` (queue
                backpressure) or ``503 KEY_STATE_UNAVAILABLE`` (API key not
                yet decided) with ``Retry-After`` are likewise retried
                regardless of this flag — no work has been published yet — honouring
                ``Retry-After`` and capped by ``provision_timeout_s``. On
                give-up they raise ``RateLimitError`` (429) or the server's
                terminal 503.
            provision_timeout_s: Maximum time to wait for capacity when wait_for_capacity=True.
                Default: 900 seconds (15 minutes).
            max_oom_retries: Public retry knob capping the number of
                ``503 RESOURCE_EXHAUSTED`` (server-side OOM) retries. Each
                retry uses bounded exponential backoff
                (``compute_oom_backoff``); a backoff longer than the remaining
                ``provision_timeout_s`` is clamped to it and followed by one
                final attempt. ``RESOURCE_EXHAUSTED`` retries run only when
                ``wait_for_capacity`` is True; set
                ``max_oom_retries=0`` to disable them entirely.
                Default: ``RESOURCE_EXHAUSTED_MAX_RETRIES`` (3).

        Returns:
            ExtractResult if single item was passed, list[ExtractResult] if list was passed.
            Each result contains entities (list of EntityResult) and optional data dict.

        Raises:
            RequestError: If the request is invalid (4xx response).
            ServerError: If the server encounters an error (5xx response).
            SIEConnectionError: If unable to connect to the server.
            ProvisioningError: If ``wait_for_capacity=False`` and the gateway
                returns ``503 PROVISIONING`` (scale-from-zero provisioning), or if provisioning
                retries exceed ``provision_timeout_s``.
            ModelLoadingError: If ``503`` ``MODEL_LOADING`` retries exceed
                ``provision_timeout_s`` during worker-side cold-loading of the
                target model, when the remaining budget is 50 ms or less, or at
                once when ``wait_for_capacity=False``.
            LoraLoadingError: If ``503`` ``LORA_LOADING`` retries exhaust the
                (short, fixed) retry budget. The waits stay within
                ``provision_timeout_s``. Note: this branch retries
                regardless of ``wait_for_capacity``.
            ResourceExhaustedError: If ``503`` ``RESOURCE_EXHAUSTED``
                retries exhaust ``max_oom_retries``, when the remaining
                ``provision_timeout_s`` is 50 ms or less, or at once when
                ``wait_for_capacity=False`` or ``max_oom_retries=0``.

        Example:
            >>> # Single item
            >>> result = client.extract(
            ...     "urchade/gliner_multi-v2.1",
            ...     {"text": "Apple was founded by Steve Jobs."},
            ...     labels=["person", "organization"],
            ... )
            >>> for entity in result["entities"]:
            ...     print(f"{entity['text']} ({entity['label']})")
            Apple (organization)
            Steve Jobs (person)

            >>> # Batch
            >>> results = client.extract(
            ...     "urchade/gliner_multi-v2.1",
            ...     [{"text": "Tesla CEO Elon Musk..."}, {"text": "Google's Sundar Pichai..."}],
            ...     labels=["person", "organization"],
            ... )
        """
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
        pool_name, resolved_gpu = self._resolve_pool_and_gpu(gpu)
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
                response = self._client.post(
                    request_path,
                    content=body,
                    headers=headers,
                    timeout=request_timeout,
                    **_with_body_limit(self._attempt_body_limit(start_time, timeout, final_attempt=final_attempt)),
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
                        time.sleep(delay_s)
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
                        time.sleep(delay_s)
                        continue
                if isinstance(e, httpx.TimeoutException):
                    msg = transport_failure_message(
                        e, "POST", self._base_url, f"/v1/extract/{model}", summary="Request timed out"
                    )
                else:
                    msg = transport_failure_message(
                        e,
                        "POST",
                        self._base_url,
                        f"/v1/extract/{model}",
                        summary="Connection lost mid-request",
                        hint="The peer closed the connection before sending a complete response.",
                    )
                raise SIEConnectionError(msg) from e
            except httpx.TimeoutException as e:
                raise SIEConnectionError(read_timeout_message(e, "POST", self._base_url, f"/v1/extract/{model}")) from e
            except httpx.RequestError as e:
                raise SIEConnectionError(
                    transport_failure_message(e, "POST", self._base_url, f"/v1/extract/{model}")
                ) from e

            response = self._follow_modal_continuations(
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
                time.sleep(delay)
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
        response_data = parse_terminal_msgpack_object(response, owner="extract")

        # Parse results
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

        # Return single result if single item was passed
        return results[0] if single_item else results


# ---------------------------------------------------------------------------
# Jobs namespace — reuses the client's transport and bearer auth on the keyed
# gateway (`/v1/jobs`).
# ---------------------------------------------------------------------------


class _SyncNamespace:
    """Shared JSON transport for the sync namespaces."""

    def __init__(self, client: SIEClient) -> None:
        self._c = client

    def _request_json(self, method: str, url: str, *, listing: bool = False) -> Any:
        """One JSON request over the client's httpx transport (bearer auth reused)."""
        response = self._send_json(method, url, content=None, timeout_s=self._c._timeout)
        return self._read_json(response, method=method, listing=listing)

    def _submit_json(self, url: str, json_body: Any) -> Any:
        """``POST`` new work, sending it again while the gateway refuses it as busy.

        :func:`submit_retry_delay` decides what is retried. Each attempt has the
        whole submit timeout, because a shorter one could give up on a submit the
        server accepts. No retry starts later than one submit timeout after the
        first attempt.
        """
        # Serialized once, so a caller that changes its items or metadata during
        # a wait does not change the job.
        content = dump_json(json_body).encode("utf-8")
        timeout_s = max(self._c._timeout, SUBMIT_TIMEOUT_FLOOR_S)
        start_time = time.monotonic()
        while True:
            response = self._send_json("POST", url, content=content, timeout_s=timeout_s)
            delay = submit_retry_delay(response, start_time=start_time, timeout=timeout_s)
            if delay is None:
                return self._read_json(response)
            time.sleep(delay)
            # A wait can end late, for example when the computer slept.
            if time.monotonic() - start_time > timeout_s:
                return self._read_json(response)
            self._c._record_retry()

    def _send_json(self, method: str, url: str, *, content: bytes | None, timeout_s: float) -> httpx.Response:
        headers = {"Accept": JSON_CONTENT_TYPE, "Content-Type": JSON_CONTENT_TYPE}
        send = partial(self._c._client.request, method, url, content=content, headers=headers, timeout=timeout_s)
        try:
            response = self._c._get_with_repeat(send) if method == "GET" else send()
        except httpx.ConnectError as e:
            msg = transport_failure_message(e, method, self._c._base_url, url, summary="Failed to connect")
            raise SIEConnectionError(msg) from e
        except httpx.TimeoutException as e:
            msg = transport_failure_message(e, method, self._c._base_url, url, summary="Request timed out")
            raise SIEConnectionError(msg) from e
        except httpx.RequestError as e:
            raise SIEConnectionError(transport_failure_message(e, method, self._c._base_url, url)) from e
        return response

    def _read_json(self, response: httpx.Response, *, method: str = "POST", listing: bool = False) -> Any:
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


class _SyncJobs(_SyncNamespace):
    """The batch class — ``POST/GET /v1/jobs`` on the keyed gateway.

    ``submit``/``get``/``results`` bind to the shipped ``/v1/jobs`` contract;
    ``list``/``cancel`` bind to the additive ``GET /v1/jobs`` /
    ``POST /v1/jobs/{id}/cancel`` completion of that REST surface (``/v1``
    additive-only — the shipped E2E is the ``sie.process`` submit/get/results
    path).
    """

    def submit(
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
        """Submit a batch job (``POST /v1/jobs``).

        ``source`` is inline items: a list, or a bare string = one text item. A
        bare string that contains ``://`` is refused; pass such text in a list.
        ``sink`` is ``"return"`` (default); read the results with
        :meth:`results`. Jobs are immediate: omit ``when`` or pass ``"now"``;
        schedule/watch are not yet part of the public jobs schema.
        ``options`` is one job-level operation map applied uniformly to every
        item (operation matrix: score → ``options["query"]``, extract →
        ``options["labels"]`` / ``options["output_schema"]``, generate →
        sampling such as ``max_new_tokens``), forwarded as-is.

        The job is sent again, after the ``Retry-After`` wait, only when the
        gateway refuses it before accepting it: ``503 QUEUE_UNAVAILABLE`` or
        ``503 KEY_STATE_UNAVAILABLE`` with a usable ``Retry-After``. Retries
        start within one submit timeout (the client's read timeout, at least
        120 s) of the first attempt; after that the refusal is raised as a
        :class:`ServerError`. A timeout, a lost connection and every other error
        are raised at once, because the job may already exist.
        """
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
        return self._submit_json("/v1/jobs", body)

    def get(self, job_id: str) -> JobStatus:
        """Fetch a job's public status doc (``GET /v1/jobs/{id}``)."""
        self._c._reset_retry_count()
        return self._request_json("GET", f"/v1/jobs/{path_segment(job_id, 'job id')}")

    def list(self) -> Sequence[JobStatus]:
        """List the org's jobs (``GET /v1/jobs``; scoped to the key's org)."""
        self._c._reset_retry_count()
        data = self._request_json("GET", "/v1/jobs", listing=True)
        if isinstance(data, dict):
            return data.get("data", [])
        return data if isinstance(data, list) else []

    def cancel(self, job_id: str) -> JobStatus:
        """Cancel a job (``POST /v1/jobs/{id}/cancel``); the hold's remainder releases."""
        self._c._reset_retry_count()
        return self._request_json("POST", f"/v1/jobs/{path_segment(job_id, 'job id')}/cancel")

    def results(self, job_id: str) -> JobResults:
        """Retrieve a terminal job's chunk refs and decode the per-item results.

        Reads every chunk that published a TTL'd payload-store ref (an
        http(s) URL) and unpacks the msgpack ``WorkResult`` array;
        dense embeddings decode to numpy arrays (like :meth:`encode`). A
        ``failed`` chunk still carries a ref with its SUCCESSFUL siblings (which
        are billed) plus the per-item failures, so those refs are read too — only
        chunks with no ref at all are skipped. Each item's ``success`` and
        ``error`` distinguish the two.

        Raises:
            RequestError: With code ``job_not_terminal`` when the job has not
                reached a terminal state — decoding one then would return a
                partial subset indistinguishable from a partial-failure subset.

        Warns:
            UserWarning: Neutrally, when fewer items are retrieved than
                ``total_items`` (the returned set is incomplete) — without
                asserting a cause. Separately, and distinctly, when a chunk ref's
                bytes could not be decoded (a decode fault), so a garbage ref is
                not conflated with a genuinely-unpublished chunk.
        """
        self._c._reset_retry_count()
        refreshes = 0
        while True:
            job = self.get(job_id)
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
                    raw = self._read_ref(ref)
                    try:
                        items.extend(decode_chunk_bytes(raw))
                    except MalformedChunkError:
                        # Garbage bytes are a DECODE fault, not proof of failed
                        # publication/billing — confine it and flag it distinctly
                        # rather than folding it into the neutral incompleteness
                        # warning below.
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
                # Neutral: state only what is known (fewer items decoded than the
                # job's item count). Do NOT assert a cause — the shortfall may be
                # an unpublished chunk OR an undecodable ref, and this call cannot
                # prove billing from the status doc.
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

    def wait(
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
        carrying the status doc's ``outcome``/``error_code`` so the failure is
        actionable without re-reading the doc. The default is unchanged and
        back-compatible: every terminal is returned as-is.

        A lost connection and a 429, 502, 503 or 504 reply to one poll do not
        end the wait, unless the next poll would come after ``timeout_s``.
        Every other error does.
        """
        self._c._reset_retry_count()
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                job = self.get(job_id)
            except SIEError as e:
                delay = poll_retry_delay(e, poll_s=poll_s, remaining=deadline - time.monotonic())
                if delay is None:
                    raise
                time.sleep(delay)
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
            time.sleep(poll_s)

    def _read_ref(self, ref: str) -> bytes:
        """Retrieve a chunk's payload-store ref, again after a passing failure (see :meth:`_fetch_ref`)."""
        retries = 0
        while True:
            try:
                return self._fetch_ref(ref)
            except SIEError as e:
                if retries >= JOB_RESULT_REF_MAX_RETRIES or not is_transient_poll_error(e):
                    raise
                delay = compute_oom_backoff(getattr(e, "retry_after", None), retries, base_delay=1.0)
            self._c._record_retry()
            time.sleep(delay)
            retries += 1

    def _fetch_ref(self, ref: str) -> bytes:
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
        headers = {"Accept": "application/octet-stream"}
        if self._c._base_url_headers and request_under_base_url(self._c._base_url, ref):
            headers.update(self._c._base_url_headers)
        response = None
        try:
            response = httpx.get(
                ref,
                headers=headers,
                timeout=self._c._client.timeout,
                follow_redirects=False,
            )
        except (httpx.InvalidURL, UnicodeError):
            # A URL the check above let through. Its error quotes the ref, so
            # the refusal is raised below, without it as the context.
            pass
        except httpx.RequestError as e:
            raise SIEConnectionError(transport_failure_message(e, "GET", self._c._base_url, None)) from e
        if response is None:
            msg = "cannot retrieve a payload-store ref that is not a valid URL"
            raise RequestError(msg, code="bad_ref", status_code=400)
        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)
        raise_if_not_success(response, owner="payload-store ref")
        return response.content


# ---------------------------------------------------------------------------
# Files + batches namespaces — the OpenAI-compatible file/batch
# surface on the keyed gateway. Method names/args mirror `openai.files` /
# `openai.batches` so switching an OpenAI-batch caller to the SDK is mechanical.
# ---------------------------------------------------------------------------


class _SyncFiles(_SyncNamespace):
    """OpenAI-compatible Files API — ``POST/GET /v1/files`` on the keyed gateway.

    Mirrors ``openai.files``: :meth:`upload` (aliased :meth:`create` for a
    byte-for-byte ``openai`` → ``sie_sdk`` swap), :meth:`retrieve`,
    :meth:`content` (raw bytes), and :meth:`delete`. Bytes live in the gateway's
    file store the batch path reads/writes; ``purpose="batch"`` is the only
    purpose the store serves today. :meth:`delete` is the additive OpenAI-parity
    completion of the surface (served when the delete-on-complete seam lands).
    """

    def upload(
        self,
        file: str | Path | bytes | bytearray | IO[bytes],
        *,
        purpose: str = "batch",
        filename: str | None = None,
    ) -> File:
        """Upload a file (``POST /v1/files``); returns the created File object.

        ``file`` is a filesystem path, raw bytes, or a binary file-like object
        (the same inputs OpenAI's ``files.create(file=...)`` accepts);
        ``purpose`` is ``"batch"`` (the only purpose the mode-B store serves).
        """
        self._c._reset_retry_count()
        content, name = resolve_upload(file, filename)
        query = urlencode({"purpose": purpose, "filename": name})
        headers = {"Accept": JSON_CONTENT_TYPE, "Content-Type": "application/jsonl"}
        try:
            response = self._c._client.post(
                f"/v1/files?{query}",
                content=content,
                headers=headers,
                timeout=max(self._c._timeout, 120.0),
            )
        except httpx.ConnectError as e:
            msg = transport_failure_message(
                e, "POST", self._c._base_url, f"/v1/files?{query}", summary="Failed to connect"
            )
            raise SIEConnectionError(msg) from e
        except httpx.TimeoutException as e:
            msg = transport_failure_message(
                e, "POST", self._c._base_url, f"/v1/files?{query}", summary="Request timed out"
            )
            raise SIEConnectionError(msg) from e
        except httpx.RequestError as e:
            raise SIEConnectionError(
                transport_failure_message(e, "POST", self._c._base_url, f"/v1/files?{query}")
            ) from e
        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)
        self._c._check_server_version(response)
        return cast("File", parse_terminal_json_object(response, owner="file"))

    def create(
        self,
        *,
        file: str | Path | bytes | bytearray | IO[bytes],
        purpose: str = "batch",
    ) -> File:
        """OpenAI-exact alias for :meth:`upload` (``files.create(file=, purpose=)``)."""
        self._c._reset_retry_count()
        return self.upload(file, purpose=purpose)

    def retrieve(self, file_id: str) -> File:
        """Fetch a file's metadata (``GET /v1/files/{id}``)."""
        self._c._reset_retry_count()
        return self._request_json("GET", f"/v1/files/{path_segment(file_id, 'file id')}")

    def list(
        self,
        *,
        after: str | None = None,
        limit: int | None = None,
        order: Literal["asc", "desc"] | None = None,
        purpose: str | None = None,
    ) -> Sequence[File]:
        """List the org's live files with OpenAI cursor/filter arguments."""
        self._c._reset_retry_count()
        return self.list_page(after=after, limit=limit, order=order, purpose=purpose).get("data", [])

    def list_page(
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
        data = self._request_json("GET", path, listing=True)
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

    def content(self, file_id: str) -> bytes:
        """Download a file's raw bytes (``GET /v1/files/{id}/content``)."""
        self._c._reset_retry_count()
        try:
            response = self._c._get_with_repeat(
                self._c._client.get,
                f"/v1/files/{path_segment(file_id, 'file id')}/content",
                headers={"Accept": "application/jsonl"},
            )
        except httpx.ConnectError as e:
            msg = transport_failure_message(
                e, "GET", self._c._base_url, f"/v1/files/{file_id}/content", summary="Failed to connect"
            )
            raise SIEConnectionError(msg) from e
        except httpx.TimeoutException as e:
            msg = transport_failure_message(
                e, "GET", self._c._base_url, f"/v1/files/{file_id}/content", summary="Request timed out"
            )
            raise SIEConnectionError(msg) from e
        except httpx.RequestError as e:
            raise SIEConnectionError(
                transport_failure_message(e, "GET", self._c._base_url, f"/v1/files/{file_id}/content")
            ) from e
        if response.status_code >= HTTP_CLIENT_ERROR:
            handle_error(response)
        raise_if_not_success(response, owner="file content")
        return response.content

    def delete(self, file_id: str) -> FileDeleted:
        """Delete a file (``DELETE /v1/files/{id}``; additive OpenAI-parity surface)."""
        self._c._reset_retry_count()
        return self._request_json("DELETE", f"/v1/files/{path_segment(file_id, 'file id')}")


class _SyncBatches(_SyncNamespace):
    """OpenAI-compatible Batch API — ``POST/GET /v1/batches`` on the keyed gateway.

    Mirrors ``openai.batches``: :meth:`create`, :meth:`retrieve`, :meth:`list`,
    :meth:`cancel`. A batch is a job over an uploaded file's JSONL lines run
    on the batch lane (same ``spawn_encode_job`` engine as
    ``/v1/jobs``). :meth:`list` / :meth:`cancel` are the additive OpenAI-parity
    completion of the surface (served when the batch store hardens; the shipped path is
    create → retrieve → download the output file via ``client.files.content``).
    """

    def create(
        self,
        *,
        input_file_id: str,
        endpoint: str = "/v1/embeddings",
        completion_window: str = "24h",
        metadata: dict[str, Any] | None = None,
    ) -> Batch:
        """Create a batch (``POST /v1/batches``); returns the Batch object.

        ``input_file_id`` is a ``file-…`` id from :meth:`SIEClient.files.upload`
        with ``purpose="batch"``; ``endpoint`` is ``/v1/embeddings`` (the only
        endpoint the encode-only jobs POC serves).

        A refusal is retried as for :meth:`SIEClient.jobs.submit`.
        """
        self._c._reset_retry_count()
        body: dict[str, Any] = {
            "input_file_id": input_file_id,
            "endpoint": endpoint,
            "completion_window": completion_window,
        }
        if metadata is not None:
            body["metadata"] = metadata
        return self._submit_json("/v1/batches", body)

    def retrieve(self, batch_id: str) -> Batch:
        """Fetch a batch's status (``GET /v1/batches/{id}``)."""
        self._c._reset_retry_count()
        return self._request_json("GET", f"/v1/batches/{path_segment(batch_id, 'batch id')}")

    def list(self, *, after: str | None = None, limit: int | None = None) -> Sequence[Batch]:
        """List the org's batches while preserving the historical sequence return."""
        self._c._reset_retry_count()
        return self.list_page(after=after, limit=limit).get("data", [])

    def list_page(self, *, after: str | None = None, limit: int | None = None) -> BatchList:
        """Return one batch cursor page, including pagination metadata."""
        self._c._reset_retry_count()
        params = {key: value for key, value in {"after": after, "limit": limit}.items() if value is not None}
        path = f"/v1/batches?{urlencode(params)}" if params else "/v1/batches"
        data = self._request_json("GET", path, listing=True)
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

    def cancel(self, batch_id: str) -> Batch:
        """Cancel a batch (``POST /v1/batches/{id}/cancel``; additive OpenAI-parity)."""
        self._c._reset_retry_count()
        return self._request_json("POST", f"/v1/batches/{path_segment(batch_id, 'batch id')}/cancel")
