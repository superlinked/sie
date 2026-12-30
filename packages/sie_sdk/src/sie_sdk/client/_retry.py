"""Retry decisions and result parsing shared by the sync and async clients.

Nothing here sleeps or does I/O, and nothing here imports a clock. Each client
sends requests and sleeps with its own transport, and passes in its own
monotonic clock or the elapsed time, so the waits and clock reads stay where
callers and tests expect them.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sie_sdk.client._lora import LORA_UNSET, lora_selection
from sie_sdk.types import GenerateResult, GenerationUsage, RequestMetadata, parse_credits_decimal

from . import _shared
from ._shared import (
    HTTP_GATEWAY_TIMEOUT,
    HTTP_SERVICE_UNAVAILABLE,
    LORA_LOADING_DEFAULT_DELAY_S,
    LORA_LOADING_ERROR_CODE,
    LORA_LOADING_MAX_RETRIES,
    MODEL_LOADING_DEFAULT_DELAY_S,
    MODEL_LOADING_ERROR_CODE,
    PROVISIONING_ERROR_CODE,
    RESOURCE_EXHAUSTED_ERROR_CODE,
    _coerce_token_count,
    _HttpResponse,
    cached_prompt_tokens_from_usage,
    get_error_code,
    get_error_param,
    get_retry_after,
    parse_request_metadata,
    reasoning_tokens_from_usage,
    retry_after_or_default,
    settled_charge_from_usage,
)
from .errors import (
    LoraLoadingError,
    ModelLoadingError,
    ProvisioningError,
    RequestError,
    ResourceExhaustedError,
    ServerError,
)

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
    msg = f"Server resource exhausted after {oom_retries} retry attempt(s) for model '{_shared.safe_label(model)}'"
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
    wait_for_capacity: bool,
) -> float:
    """Return the wait before the next ``RESOURCE_EXHAUSTED`` retry.

    Raises ``ResourceExhaustedError`` at once when the caller does not wait
    for capacity, when the retries are spent, or when no more than
    ``CAPACITY_FINAL_ATTEMPT_MIN_S`` of ``provision_timeout_s`` is left. A
    longer wait is clamped to the remaining budget, and the caller makes one
    final attempt after it. ``oom_retries`` counts completed retries, so
    ``compute_oom_backoff(attempt=oom_retries)`` is the delay before the
    next attempt; without ``Retry-After`` the sequence is 5, 10, 20, then
    30 s capped. ``now`` is the caller's timezone-aware current time, which
    an HTTP-date ``Retry-After`` is measured against. Distinct from MODEL_LOADING: the model is already resident,
    the request just lost the race for compute resources.
    """
    if not wait_for_capacity or oom_retries >= max_oom_retries:
        raise _resource_exhausted(response, oom_retries=oom_retries, model=model, now=now)
    backoff = _shared.compute_oom_backoff(get_retry_after(response, now=now), oom_retries)
    remaining = timeout - elapsed
    delay = _shared.capacity_retry_delay(backoff, remaining)
    if delay is None:
        logger.warning(
            "Server resource exhausted; remaining budget %.3fs leaves no room for a final attempt (attempt %d/%d, elapsed: %.1fs, timeout: %.1fs)",
            remaining,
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


def _model_loading_delay(
    response: _HttpResponse,
    *,
    monotonic: Callable[[], float],
    start_time: float,
    timeout: float,
    model: str,
    wait_for_capacity: bool,
    now: datetime,
) -> tuple[float, float]:
    """Return the MODEL_LOADING wait and the elapsed time, or raise.

    Raises at once when the caller does not wait for capacity, or when no
    more than ``CAPACITY_FINAL_ATTEMPT_MIN_S`` of the budget is left. A longer
    wait is clamped to the remaining budget, and one final attempt follows.
    """
    if not wait_for_capacity:
        raise _shared.model_loading_not_waited(response, model=model)
    elapsed = monotonic() - start_time
    wanted = retry_after_or_default(get_retry_after(response, now=now), MODEL_LOADING_DEFAULT_DELAY_S)
    delay = _shared.capacity_retry_delay(wanted, timeout - elapsed)
    if delay is None:
        msg = f"Model loading timeout after {elapsed:.1f}s for '{_shared.safe_label(model)}'"
        raise ModelLoadingError(msg, model=model, request=parse_request_metadata(response.headers))
    return delay, elapsed


def _lora_loading_error(
    response: _HttpResponse, message: str, *, model: str, options: Mapping[str, Any] | None
) -> LoraLoadingError:
    selected_lora = lora_selection(options)
    lora_name = None if selected_lora is LORA_UNSET else selected_lora
    return LoraLoadingError(
        message,
        lora=str(lora_name) if lora_name else None,
        model=model,
        request=parse_request_metadata(response.headers),
    )


@dataclass
class IdempotentRetryState:
    """What an idempotent call carries from one attempt to the next."""

    start_time: float
    timeout: float
    lora_retries: int = 0
    oom_retries: int = 0
    # The last wait was for capacity and may have used up the budget. The next
    # attempt is still sent, so that a refusal is raised with its own metadata.
    after_capacity_wait: bool = False
    # The wait just decided is a RESOURCE_EXHAUSTED backoff. The caller counts
    # it as a retry only once the wait has finished, so an interrupted wait
    # does not count. Every other wait is counted before it starts.
    count_after_wait: bool = False


def next_idempotent_retry_delay(
    response: _HttpResponse,
    state: IdempotentRetryState,
    *,
    monotonic: Callable[[], float],
    model: str,
    gpu: str | None,
    options: Mapping[str, Any] | None,
    wait_for_capacity: bool,
    max_oom_retries: int,
    now: datetime,
) -> float | None:
    """Decide the next step of encode, score or extract after a response.

    Returns the wait before the next attempt, or ``None`` when the response is
    not retried and the caller raises its error or reads its result. Raises the
    typed error when a retryable response has used up its budget, or when the
    server says not to retry an error. ``state`` is
    updated for the next attempt. ``monotonic`` is the caller's clock and is
    read only by the rungs that measure elapsed time. ``now`` is the caller's
    timezone-aware current time, which an HTTP-date ``Retry-After`` is
    measured against.
    """
    timeout = state.timeout
    state.count_after_wait = False
    if _shared.must_not_be_retried(response):
        if response.status_code == HTTP_SERVICE_UNAVAILABLE and get_error_code(response) == LORA_LOADING_ERROR_CODE:
            msg = f"A LoRA for '{_shared.safe_label(model)}' was still loading; the server says not to retry"
            raise _lora_loading_error(response, msg, model=model, options=options)
        _shared.raise_final_error(response, model=model, gpu=gpu, oom_retries=state.oom_retries)
    if response.status_code == HTTP_SERVICE_UNAVAILABLE:
        error_code = get_error_code(response)
        if error_code == PROVISIONING_ERROR_CODE:
            delay = _shared.provisioning_retry_delay(
                response, gpu=gpu, wait_for_capacity=wait_for_capacity, start_time=state.start_time, timeout=timeout
            )
            logger.debug("Provisioning in progress, retrying in %.1fs (timeout: %.1fs)", delay, timeout)
            state.after_capacity_wait = True
            return delay

        if error_code == LORA_LOADING_ERROR_CODE:
            elapsed = monotonic() - state.start_time
            if elapsed >= timeout:
                msg = f"Provision timeout ({timeout:.1f}s) exceeded while a LoRA for '{_shared.safe_label(model)}' was loading"
                raise ProvisioningError(msg, gpu=gpu, request=parse_request_metadata(response.headers))
            state.lora_retries += 1
            if state.lora_retries > LORA_LOADING_MAX_RETRIES:
                msg = f"LoRA loading timeout after {state.lora_retries} retries"
                raise _lora_loading_error(response, msg, model=model, options=options)
            retry_after = get_retry_after(response, now=now)
            delay = min(retry_after_or_default(retry_after, LORA_LOADING_DEFAULT_DELAY_S), timeout - elapsed)
            logger.debug(
                "LoRA loading, retrying in %.1fs (attempt %d/%d)", delay, state.lora_retries, LORA_LOADING_MAX_RETRIES
            )
            state.after_capacity_wait = True
            return delay

        if error_code == MODEL_LOADING_ERROR_CODE:
            delay, elapsed = _model_loading_delay(
                response,
                monotonic=monotonic,
                start_time=state.start_time,
                timeout=timeout,
                model=model,
                wait_for_capacity=wait_for_capacity,
                now=now,
            )
            logger.info(
                "Model loading in progress, retrying in %.1fs (elapsed: %.1fs, timeout: %.1fs)",
                delay,
                elapsed,
                timeout,
            )
            state.after_capacity_wait = True
            return delay

        if error_code == RESOURCE_EXHAUSTED_ERROR_CODE:
            delay = next_oom_retry_delay(
                response,
                elapsed=monotonic() - state.start_time,
                oom_retries=state.oom_retries,
                max_oom_retries=max_oom_retries,
                timeout=timeout,
                model=model,
                now=now,
                wait_for_capacity=wait_for_capacity,
            )
            state.oom_retries += 1
            state.after_capacity_wait = True
            state.count_after_wait = True
            return delay

    # A rejection before any work was published: 429 RATE_LIMIT or a retryable
    # 503 the rungs above did not match. 402 and 403 stay terminal.
    delay = _shared.admission_retry_delay(response, start_time=state.start_time, timeout=timeout)
    if delay is not None:
        logger.info(
            "Admission backpressure (HTTP %d), retrying in %.1fs (timeout: %.1fs)",
            response.status_code,
            delay,
            timeout,
        )
        state.after_capacity_wait = True
        return delay

    # A 504 means the work was published but no result arrived in time. These
    # calls are idempotent, so a caller that waits for capacity sends it again.
    if response.status_code == HTTP_GATEWAY_TIMEOUT and wait_for_capacity:
        elapsed = monotonic() - state.start_time
        if elapsed < timeout:
            retry_after = get_retry_after(response, now=now)
            delay = min(retry_after_or_default(retry_after, MODEL_LOADING_DEFAULT_DELAY_S), timeout - elapsed)
            logger.info(
                "Gateway timeout (504), retrying in %.1fs (elapsed: %.1fs, timeout: %.1fs)",
                delay,
                elapsed,
                timeout,
            )
            return delay
    return None


@dataclass
class GenerationRetryState:
    """What a buffered generation carries from one attempt to the next."""

    start_time: float
    timeout: float
    oom_retries: int = 0
    # The last wait was for capacity and may have used up the budget. The next
    # attempt is still sent, so that a refusal is raised with its own metadata.
    after_capacity_wait: bool = False
    # As in IdempotentRetryState: a RESOURCE_EXHAUSTED wait is counted as a
    # retry once it has finished.
    count_after_wait: bool = False


def next_generation_retry_delay(
    response: _HttpResponse,
    state: GenerationRetryState,
    *,
    monotonic: Callable[[], float],
    model: str,
    gpu: str | None,
    wait_for_capacity: bool,
    max_oom_retries: int,
    now: datetime,
) -> float | None:
    """Decide the next step of a buffered generation after a response.

    Generation is not idempotent, so only a response that proves no generation
    started is retried. Returns the wait before the next attempt, or ``None``
    when the response is not retried and the caller raises its error or reads
    its result. Raises the typed error when a retryable response has used up
    its budget or the server says not to retry an error, and raises on a 504.
    ``state`` is updated for the next attempt.
    ``monotonic`` is the caller's clock and is read only by the rungs that
    measure elapsed time. ``now`` is the caller's timezone-aware current
    time, which an HTTP-date ``Retry-After`` is measured against.
    """
    timeout = state.timeout
    state.count_after_wait = False
    # A 504 is final as it is, with a message of its own below.
    if response.status_code != HTTP_GATEWAY_TIMEOUT and _shared.must_not_be_retried(response):
        _shared.raise_final_error(response, model=model, gpu=gpu, oom_retries=state.oom_retries)
    if response.status_code == HTTP_SERVICE_UNAVAILABLE:
        error_code = get_error_code(response)
        if error_code == PROVISIONING_ERROR_CODE:
            delay = _shared.provisioning_retry_delay(
                response, gpu=gpu, wait_for_capacity=wait_for_capacity, start_time=state.start_time, timeout=timeout
            )
            state.after_capacity_wait = True
            return delay

        if error_code == MODEL_LOADING_ERROR_CODE:
            delay, _ = _model_loading_delay(
                response,
                monotonic=monotonic,
                start_time=state.start_time,
                timeout=timeout,
                model=model,
                wait_for_capacity=wait_for_capacity,
                now=now,
            )
            state.after_capacity_wait = True
            return delay

        if error_code == RESOURCE_EXHAUSTED_ERROR_CODE:
            delay = next_oom_retry_delay(
                response,
                elapsed=monotonic() - state.start_time,
                oom_retries=state.oom_retries,
                max_oom_retries=max_oom_retries,
                timeout=timeout,
                model=model,
                now=now,
                wait_for_capacity=wait_for_capacity,
            )
            state.oom_retries += 1
            state.after_capacity_wait = True
            state.count_after_wait = True
            return delay

    # A rejection before any work was published: 429 RATE_LIMIT or a retryable
    # 503 the rungs above did not match. 402 and 403 stay terminal.
    delay = _shared.admission_retry_delay(response, start_time=state.start_time, timeout=timeout)
    if delay is not None:
        logger.info(
            "Admission backpressure (HTTP %d), retrying in %.1fs (timeout: %.1fs)",
            response.status_code,
            delay,
            timeout,
        )
        state.after_capacity_wait = True
        return delay

    # A 504 means the work was published and a worker may already be
    # generating. Sending it again could run and bill a second generation.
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
            retry_after=get_retry_after(response, now=now),
        )
    return None
