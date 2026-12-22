"""HTTP rules shared by the remote adapters.

The upstream is outside this deployment, so its answer is untrusted. A body is
read uncompressed under a size cap and a deadline. A failed call becomes fixed
text: the status, a known error code and ``Retry-After`` are read only to
decide whether the same request may succeed later, and nothing else the
upstream sent is kept.

A failure the same request may survive raises :class:`UpstreamUnavailableError`:
the model is not ready upstream (``MODEL_LOADING``, ``PROVISIONING``,
``LORA_LOADING``), the upstream is busy (429, ``QUEUE_FULL``,
``RESOURCE_EXHAUSTED``, ``BILLING_CAPACITY_UNAVAILABLE``, or
``QUEUE_UNAVAILABLE`` with a ``Retry-After``), or it is unavailable (no
connection, a timeout, a dropped response, another 5xx). A 501, a 505 and the
codes ``MODEL_LOAD_FAILED``, ``ACCOUNT_STATE_UNAVAILABLE`` and
``COLD_START_RATE_LIMITED`` are final. A refused input raises
:class:`InputTooLongError` or :class:`InvalidInputError`. A generation call,
streamed or buffered, carries the caller's input and sampling, so there a 400
or 422 without a known code is a refused input too, and is logged because a
configured default the upstream refuses looks the same. Everything else is a
:class:`RemoteUpstreamError`.

Every failure names its class for the caller as an ``upstream_reason`` from
:data:`~sie_server.adapters.errors.UpstreamFailureReason`, whether or not a
retry may succeed: a missing credential, a 401 or a bare 403, a 402, a 404, a
408 or 5xx, a 429, another 4xx (a 403 with a known code names the account's
or the upstream's state, not the credential), an answer this server cannot
accept, or the retryable kinds above. An upstream that is itself an SIE server
names the class of its own upstream's failure in a ``reason``, which is kept,
and a final class there makes the failure final here too.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from sie_sdk._msgpack import unpackb

from sie_server.adapters._generation_base import (
    GenerationCapacityError,
    GenerationDrainingError,
    GenerationError,
    GenerationRateLimitedError,
    GenerationUpstreamError,
)
from sie_server.adapters.errors import (
    RETRY_AFTER_MAX_S,
    RETRY_AFTER_MIN_S,
    InputTooLongError,
    UpstreamFailureReason,
    UpstreamRefusal,
    UpstreamRefusedError,
    UpstreamUnavailableError,
    known_upstream_failure_reason,
)
from sie_server.adapters.remote._limits import upstream_limiter
from sie_server.config.upstreams import UpstreamCredentialError, upstream_for_serving
from sie_server.core.upstream_client import UpstreamRedirectRefusedError
from sie_server.core.upstream_deadline import DEADLINE_EXTENSION
from sie_server.types.inputs import InvalidInputError

logger = logging.getLogger(__name__)

DEFAULT_RETRY_AFTER_S = 5
_ERROR_BODY_MAX_BYTES = 64 << 10
_NOT_READY_CODES = frozenset({"MODEL_LOADING", "PROVISIONING", "LORA_LOADING"})
_BUSY_CODES = frozenset({"QUEUE_FULL", "RESOURCE_EXHAUSTED", "BILLING_CAPACITY_UNAVAILABLE"})
_BUSY_WITH_RETRY_AFTER_CODES = frozenset({"QUEUE_UNAVAILABLE", "transport_failure"})
_TERMINAL_CODES = frozenset({"MODEL_LOAD_FAILED", "ACCOUNT_STATE_UNAVAILABLE", "COLD_START_RATE_LIMITED"})
_TERMINAL_SERVER_STATUSES = frozenset({501, 505})
_RATE_LIMITED_MESSAGES: dict[UpstreamRefusal, str] = {
    "rate_cap": "the request rate cap for the upstream is reached, please retry",
    "concurrency_cap": "the concurrency cap for the upstream is reached, please retry",
}
_KNOWN_ERROR_CODES = (
    _NOT_READY_CODES
    | _BUSY_CODES
    | _BUSY_WITH_RETRY_AFTER_CODES
    | _TERMINAL_CODES
    | frozenset(
        {
            "ACCOUNT_PENDING_REVIEW",
            "ACCOUNT_SUSPENDED",
            "GATEWAY_TIMEOUT",
            "INFERENCE_ERROR",
            "INPUT_TOO_LONG",
            "INSUFFICIENT_CREDITS",
            "INTERNAL_ERROR",
            "INVALID_INPUT",
            "KEY_SPEND_LIMIT_EXCEEDED",
            "MODEL_NOT_FOUND",
            "MODEL_NOT_LOADED",
            "RATE_LIMIT",
            "THIRD_PARTY_REGION_UNAVAILABLE",
            "THIRD_PARTY_RUNTIME_UNLISTED",
            "THIRD_PARTY_SERVING_DISABLED",
        }
    )
)
_STATUS_REASONS: dict[int, UpstreamFailureReason] = {
    401: "upstream_credential_rejected",
    402: "upstream_payment_required",
    403: "upstream_credential_rejected",
    404: "upstream_model_not_found",
    408: "upstream_unavailable",
    429: "upstream_busy",
}
_RETRYABLE_REASONS = frozenset({"upstream_busy", "upstream_not_ready", "upstream_unavailable"})


class RemoteUpstreamError(RuntimeError):
    """The upstream call failed in a way a retry would not fix, or its answer broke the profile's contract.

    The message is operator-side detail. ``upstream_reason`` is the class of
    failure a caller may see.
    """

    def __init__(self, message: str, *, upstream_reason: UpstreamFailureReason = "upstream_invalid_response") -> None:
        super().__init__(message)
        self.upstream_reason: UpstreamFailureReason = upstream_reason


def send_bounded(
    client: httpx.Client,
    request: httpx.Request,
    *,
    upstream: str,
    max_bytes: int,
    deadline_s: float,
) -> bytes:
    """Send ``request`` to ``upstream`` and return the body of a successful answer.

    The call goes through the upstream's limiter, which may refuse it without
    sending (see :mod:`sie_server.adapters.remote._limits`). Raises
    :class:`UpstreamUnavailableError` when the same request may succeed later,
    :class:`InputTooLongError` or :class:`InvalidInputError` when the upstream
    refused the input, and :class:`RemoteUpstreamError` otherwise.
    """
    with upstream_limiter(upstream).call():
        return _send(client, request, upstream=upstream, max_bytes=max_bytes, deadline=time.monotonic() + deadline_s)


def _send(client: httpx.Client, request: httpx.Request, *, upstream: str, max_bytes: int, deadline: float) -> bytes:
    request.extensions[DEADLINE_EXTENSION] = deadline
    try:
        response = client.send(request, stream=True)
    except UpstreamCredentialError:
        raise RemoteUpstreamError(
            "the upstream credential is unavailable", upstream_reason="upstream_credential_unavailable"
        ) from None
    except httpx.HTTPError as exc:
        raise failure_for_transport_error(exc, upstream=upstream) from None
    try:
        if response.status_code >= 400:
            error_body = _read_error_body(response, deadline)
            raise failure_for_status(
                response.status_code,
                upstream_error_code(response.headers, error_body),
                parse_retry_after(response.headers.get("retry-after")),
                upstream=upstream,
                reason=upstream_error_reason(response.headers, error_body),
            )
        if _is_compressed(response):
            raise RemoteUpstreamError("upstream sent a compressed body, which is refused")
        return _read_body(response, upstream=upstream, max_bytes=max_bytes, deadline=deadline)
    except httpx.HTTPError as exc:
        raise failure_for_transport_error(exc, upstream=upstream) from None
    finally:
        response.close()


def failure_for_status(
    status: int,
    code: str | None,
    retry_after_s: int | None,
    *,
    upstream: str,
    caller_request: bool = False,
    reason: UpstreamFailureReason | None = None,
) -> Exception:
    """The failure an upstream error status amounts to, given its known error code, wait and reason.

    ``caller_request`` says the call forwarded the caller's own request, so a
    400 or 422 without a known code refused that request. ``reason`` is the
    class an SIE upstream named for its own upstream's failure.
    """
    reply = " ".join(str(part) for part in (status, code, reason) if part)
    answered = f"answered {reply}"
    wait = retry_after_s if retry_after_s is not None else DEFAULT_RETRY_AFTER_S
    final_reason = reason or _status_reason(status, code)
    if code in _TERMINAL_CODES or status in _TERMINAL_SERVER_STATUSES:
        return RemoteUpstreamError(f"upstream {answered}", upstream_reason=final_reason)
    if status == 429:
        return UpstreamUnavailableError(upstream, "busy", retry_after_s=wait, reason=answered)
    if status >= 500:
        if reason is not None and reason not in _RETRYABLE_REASONS:
            return RemoteUpstreamError(f"upstream {answered}", upstream_reason=reason)
        if code in _NOT_READY_CODES:
            return UpstreamUnavailableError(upstream, "not_ready", retry_after_s=wait, reason=answered)
        if code in _BUSY_CODES or (code in _BUSY_WITH_RETRY_AFTER_CODES and retry_after_s is not None):
            return UpstreamUnavailableError(upstream, "busy", retry_after_s=wait, reason=answered)
        return UpstreamUnavailableError(upstream, "unavailable", retry_after_s=wait, reason=answered)
    if code == "INPUT_TOO_LONG":
        return InputTooLongError(f"the upstream refused the input as too long ({status} INPUT_TOO_LONG)")
    if status in {400, 422} and (code == "INVALID_INPUT" or (caller_request and code is None)):
        return InvalidInputError(f"the upstream refused the input ({reply})")
    return RemoteUpstreamError(f"upstream {answered}", upstream_reason=final_reason)


def _status_reason(status: int, code: str | None) -> UpstreamFailureReason:
    if status == 403 and code is not None:
        return "upstream_refused"
    return _STATUS_REASONS.get(status, "upstream_unavailable" if status >= 500 else "upstream_refused")


def in_band_failure(error: Any, *, instead_of: str) -> RemoteUpstreamError:
    """The failure an error object an upstream sent in place of ``instead_of`` amounts to.

    It is final. Its class is the ``reason`` an SIE upstream names, else the
    one of the HTTP status a numeric ``code`` names, else ``upstream_unavailable``.
    """
    reason = known_upstream_failure_reason(error.get("reason")) if isinstance(error, dict) else None
    status = _status_code(error.get("code")) if isinstance(error, dict) else None
    if reason is None:
        reason = "upstream_unavailable" if status is None else _status_reason(status, None)
    sent = "an error" if status is None else f"error {status}"
    return RemoteUpstreamError(f"upstream sent {sent} instead of {instead_of}", upstream_reason=reason)


def _status_code(value: object) -> int | None:
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        significant = value.lstrip("0")
        value = int(significant) if len(significant) == 3 else None
    return value if isinstance(value, int) and not isinstance(value, bool) and 400 <= value <= 599 else None


def failure_for_transport_error(exc: httpx.HTTPError, *, upstream: str) -> Exception:
    """The failure a client-side error amounts to: retryable unless the request itself was at fault."""
    if isinstance(exc, UpstreamRedirectRefusedError):
        return RemoteUpstreamError("upstream answered with a redirect, which is refused")
    failed = f"request failed ({type(exc).__name__})"
    if isinstance(exc, httpx.TransportError) and not isinstance(
        exc, httpx.UnsupportedProtocol | httpx.LocalProtocolError
    ):
        return UpstreamUnavailableError(
            upstream,
            "unavailable",
            retry_after_s=DEFAULT_RETRY_AFTER_S,
            reason=failed,
        )
    return RemoteUpstreamError(f"upstream {failed}", upstream_reason="upstream_unavailable")


@asynccontextmanager
async def open_stream(
    client: httpx.AsyncClient, request: httpx.Request, *, upstream: str, error_body_timeout_s: float
) -> AsyncIterator[httpx.Response]:
    """Send ``request`` to ``upstream`` and hold its streamed answer open for the block.

    The call goes through the upstream's limiter, whose slot is held until the
    block ends. The answer is a success with an uncompressed body, which the
    block reads. Failures raise as :func:`send_bounded` describes, including a
    connection lost while the block reads. The request carries the caller's
    input, so a 400 or 422 without a known code also raises
    :class:`InvalidInputError`. A refused input is logged with the status.
    Leaving the block closes the answer, which cancels work still running
    upstream.
    """
    upstream_for_serving(upstream)
    with upstream_limiter(upstream).call():
        try:
            timeouts = {**client.timeout.as_dict(), **request.extensions.get("timeout", {})}
            # Include pool/connect/write allowances as well as the effective
            # read override; acquire headers once under a finite envelope.
            header_timeout = (
                sum(value for value in timeouts.values() if value is not None) if timeouts["read"] is not None else None
            )
            async with asyncio.timeout(header_timeout):
                response = await client.send(request, stream=True)
        except TimeoutError:
            raise failure_for_transport_error(
                httpx.ReadTimeout("upstream response headers exceeded the deadline"), upstream=upstream
            ) from None
        except UpstreamCredentialError:
            raise RemoteUpstreamError(
                "the upstream credential is unavailable", upstream_reason="upstream_credential_unavailable"
            ) from None
        except httpx.HTTPError as exc:
            raise failure_for_transport_error(exc, upstream=upstream) from None
        try:
            if response.status_code >= 400:
                error_body = await _read_error_body_async(response, timeout_s=error_body_timeout_s)
                failure = failure_for_status(
                    response.status_code,
                    upstream_error_code(response.headers, error_body),
                    parse_retry_after(response.headers.get("retry-after")),
                    upstream=upstream,
                    caller_request=True,
                    reason=upstream_error_reason(response.headers, error_body),
                )
                if isinstance(failure, InputTooLongError | InvalidInputError):
                    logger.warning("upstream %r refused a generation request: %s", upstream, failure)
                raise failure
            if _is_compressed(response):
                raise RemoteUpstreamError("upstream sent a compressed body, which is refused")
            yield response
        except httpx.HTTPError as exc:
            raise failure_for_transport_error(exc, upstream=upstream) from None
        finally:
            await response.aclose()


async def sse_data(response: httpx.Response, *, max_event_bytes: int, max_total_bytes: int) -> AsyncIterator[bytes]:
    """Read bounded SSE events, scanning new bytes once and dispatching CR immediately."""
    pending = bytearray()
    data: list[bytes] = []
    event_bytes = received = 0
    skip_lf = False
    async for chunk in response.aiter_raw():
        received += len(chunk)
        if received > max_total_bytes:
            raise RemoteUpstreamError("upstream stream exceeds the size limit")
        start = 0
        if skip_lf and chunk:
            start = int(chunk[0] == 10)
            skip_lf = False
        origin = start
        for ending in re.finditer(rb"\r\n?|\n", chunk[origin:]):
            end = origin + ending.start()
            # CRLF is one line ending, including when split across chunks.
            pending.extend(chunk[start:end])
            event_bytes += len(pending) + 1
            if event_bytes > max_event_bytes:
                raise RemoteUpstreamError("upstream sent an event over the size limit")
            line = bytes(pending)
            pending.clear()
            next_start = origin + ending.end()
            start = next_start
            skip_lf = next_start == len(chunk) and chunk[next_start - 1] == 13
            if not line:
                if data:
                    yield b"\n".join(data)
                data, event_bytes = [], 0
            else:
                field, _, value = line.partition(b":")
                if field == b"data":
                    data.append(value.removeprefix(b" "))
        pending.extend(chunk[start:])
        if event_bytes + len(pending) > max_event_bytes:
            raise RemoteUpstreamError("upstream sent an event over the size limit")


def generation_error(error: UpstreamUnavailableError | RemoteUpstreamError) -> GenerationError:
    """Map an upstream failure to the generation error that carries its reason.

    A call this server's rate or concurrency cap refused becomes a retryable
    429 with its wait. Any other failure the same request may survive becomes
    a retryable 503 with its wait. Any other becomes a
    :class:`GenerationUpstreamError`, whose message stays operator-side.
    """
    reason = error.upstream_reason
    if isinstance(error, RemoteUpstreamError):
        return GenerationUpstreamError(str(error), upstream_reason=reason)
    if isinstance(error, UpstreamRefusedError) and error.rate_limited:
        return GenerationRateLimitedError(
            _RATE_LIMITED_MESSAGES[error.refusal], retry_after_s=error.retry_after_s, upstream_reason=reason
        )
    if error.kind == "not_ready":
        return GenerationDrainingError(
            "the upstream is not ready, please retry", retry_after_s=error.retry_after_s, upstream_reason=reason
        )
    return GenerationCapacityError(
        f"the upstream is {error.kind}, please retry", retry_after_s=error.retry_after_s, upstream_reason=reason
    )


def upstream_error_code(headers: httpx.Headers, body: bytes) -> str | None:
    """The upstream's error code when it is one this server knows, else ``None``.

    Read from ``X-SIE-Error-Code`` first, then from the ``error`` or ``detail``
    object of a JSON or msgpack body, as the SDKs read it.
    """
    from_header = _known_code(headers.get("x-sie-error-code"))
    if from_header is not None:
        return from_header
    return _known_code(_error_envelope(headers, body).get("code"))


def upstream_error_reason(headers: httpx.Headers, body: bytes) -> UpstreamFailureReason | None:
    """The ``reason`` an SIE upstream names in its error, when it is a known class, else ``None``."""
    return known_upstream_failure_reason(_error_envelope(headers, body).get("reason"))


def _error_envelope(headers: httpx.Headers, body: bytes) -> dict[str, object]:
    if not body:
        return {}
    try:
        if "msgpack" in headers.get("content-type", "").lower():
            decoded = unpackb(body, numeric_arrays=False)
        else:
            decoded = json.loads(body)
    except Exception:  # noqa: BLE001 - untrusted bytes; an unreadable body carries no code
        return {}
    if not isinstance(decoded, dict):
        return {}
    for key in ("error", "detail"):
        envelope = decoded.get(key)
        if isinstance(envelope, dict):
            return envelope
    return {}


def parse_retry_after(value: str | None) -> int | None:
    """Whole seconds to wait from a ``Retry-After`` value, clamped to the bounded range.

    Accepts delay seconds or an HTTP date; a date in the past means the
    shortest wait. ``None`` when the value is absent or unusable.
    """
    text = (value or "").strip()
    if not text:
        return None
    try:
        seconds: float | None = float(text)
    except ValueError:
        seconds = _seconds_until(text)
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return None
    return min(RETRY_AFTER_MAX_S, max(RETRY_AFTER_MIN_S, math.ceil(seconds)))


def _seconds_until(http_date: str) -> float | None:
    try:
        when = parsedate_to_datetime(http_date)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _known_code(value: object) -> str | None:
    if value == "provisioning":
        return "PROVISIONING"
    return value if isinstance(value, str) and value in _KNOWN_ERROR_CODES else None


def _is_compressed(response: httpx.Response) -> bool:
    return response.headers.get("content-encoding", "identity").strip().lower() not in {"", "identity"}


def _read_body(response: httpx.Response, *, upstream: str, max_bytes: int, deadline: float) -> bytes:
    chunks: list[bytes] = []
    size = 0
    for chunk in response.iter_raw():
        size += len(chunk)
        if size > max_bytes:
            raise RemoteUpstreamError("upstream response exceeds the size limit")
        if time.monotonic() > deadline:
            raise UpstreamUnavailableError(
                upstream,
                "unavailable",
                retry_after_s=DEFAULT_RETRY_AFTER_S,
                reason="the response exceeded the deadline",
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_error_body_async(response: httpx.Response, *, timeout_s: float) -> bytes:
    if _is_compressed(response):
        return b""
    chunks: list[bytes] = []
    size = 0
    try:
        async with asyncio.timeout(timeout_s):
            async for chunk in response.aiter_raw():
                size += len(chunk)
                if size > _ERROR_BODY_MAX_BYTES:
                    return b""
                chunks.append(chunk)
    except (httpx.HTTPError, TimeoutError):
        return b""
    return b"".join(chunks)


def _read_error_body(response: httpx.Response, deadline: float) -> bytes:
    if _is_compressed(response):
        return b""
    chunks: list[bytes] = []
    size = 0
    try:
        for chunk in response.iter_raw():
            size += len(chunk)
            if size > _ERROR_BODY_MAX_BYTES or time.monotonic() > deadline:
                return b""
            chunks.append(chunk)
    except httpx.HTTPError:
        return b""
    return b"".join(chunks)
