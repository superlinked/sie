"""Retry decisions and result parsing shared by the sync and async clients.

Nothing here sleeps, reads a clock or does I/O. Each client measures elapsed
time, sends requests and sleeps with its own transport, so the waits stay
where callers and tests expect them.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from sie_sdk.types import GenerateResult, GenerationUsage, RequestMetadata, parse_credits_decimal

from . import _shared
from ._shared import (
    _coerce_token_count,
    _HttpResponse,
    cached_prompt_tokens_from_usage,
    get_error_param,
    get_retry_after,
    parse_request_metadata,
    reasoning_tokens_from_usage,
    settled_charge_from_usage,
)
from .errors import RequestError, ResourceExhaustedError

if TYPE_CHECKING:
    from datetime import datetime

logger = logging.getLogger(__name__)


def parse_generate_result(
    data: dict[str, Any],
    *,
    request: RequestMetadata | None = None,
) -> GenerateResult:
    """Build a :class:`GenerateResult` from the gateway's JSON envelope.

    The gateway shape (streaming): ``{model, text, finish_reason, usage,
    attempt_id, ttft_ms?, tpot_ms?}``. Tolerant of extra fields for
    forward compatibility with future surface extensions. ``model`` and
    ``text`` are required strings; a missing or null value is surfaced
    as :class:`RequestError` so silent data loss does not look like an
    empty completion.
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


def _resource_exhausted(
    response: _HttpResponse, *, oom_retries: int, model: str, now: datetime
) -> ResourceExhaustedError:
    msg = f"Server resource exhausted after {oom_retries} retry attempt(s) for model '{model}'"
    return ResourceExhaustedError(
        msg,
        model=model,
        retries=oom_retries,
        param=get_error_param(response),
        request=parse_request_metadata(response.headers),
        retry_after=get_retry_after(response, now=now),
    )


def next_oom_retry_delay(
    response: _HttpResponse,
    *,
    elapsed: float,
    oom_retries: int,
    max_oom_retries: int,
    timeout: float,
    model: str,
    now: datetime,
) -> float:
    """Return the wait before the next ``RESOURCE_EXHAUSTED`` retry.

    Raises ``ResourceExhaustedError`` when the retry or ``provision_timeout_s``
    budget is spent. ``oom_retries`` counts completed retries, so
    ``compute_oom_backoff(attempt=oom_retries)`` is the delay before the
    next attempt; without ``Retry-After`` the sequence is 5, 10, 20, then
    30 s capped. ``now`` is the caller's timezone-aware current time, which
    an HTTP-date ``Retry-After`` is measured against. Distinct from MODEL_LOADING: the model is already resident,
    the request just lost the race for compute resources.
    """
    if oom_retries >= max_oom_retries or elapsed >= timeout:
        raise _resource_exhausted(response, oom_retries=oom_retries, model=model, now=now)
    delay = _shared.compute_oom_backoff(get_retry_after(response, now=now), oom_retries)
    remaining = timeout - elapsed
    # A backoff that consumes the rest of the budget would leave no room for
    # the retried request and let the caller's loop raise a ProvisioningError
    # that hides the real failure. Surface the capacity exhaustion now.
    if delay >= remaining:
        logger.warning(
            "Server resource exhausted; remaining budget %.1fs < next backoff %.1fs (attempt %d/%d, elapsed: %.1fs, timeout: %.1fs)",
            remaining,
            delay,
            oom_retries + 1,
            max_oom_retries,
            elapsed,
            timeout,
        )
        raise _resource_exhausted(response, oom_retries=oom_retries, model=model, now=now)
    # The first retry logs at WARNING so a caller at the default log level
    # sees that the SDK is retrying. Later retries stay at INFO.
    log_fn = logger.warning if oom_retries == 0 else logger.info
    log_fn(
        "Server resource exhausted, retrying in %.1fs (attempt %d/%d, elapsed: %.1fs, timeout: %.1fs)",
        delay,
        oom_retries + 1,
        max_oom_retries,
        elapsed,
        timeout,
    )
    return delay
