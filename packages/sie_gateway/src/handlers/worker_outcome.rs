//! What a client sees for a worker's terminal error code, keyed by surface.
//!
//! A buffered response carries an HTTP status, an OpenAI `error.type` and a
//! retry hint. A streamed chunk carries only the `error.type`, from the same
//! table as the buffered response. On the OpenAI-compatible routes both carry
//! OpenAI's `error.code` for an input over the context window
//! ([`worker_error_openai_code`]), and an output-cap refusal as an invalid
//! request on `max_tokens` ([`worker_error_openai_code_and_param`]). The
//! native generate route keeps its own body ([`worker_error_native_type`]).
//! The unary routes classify a batch whose failed items share one code
//! ([`unary_retryable_error_code`], [`unary_terminal_client_error`],
//! [`unary_client_error_code`]).

use axum::http::StatusCode;

use super::retry_after::RetryAfter;
use crate::http_error::{code as err_code, openai_code as oai_code, openai_type as oai_type};
use crate::queue::streaming::{MODEL_LOAD_FAILED_ERROR_CODE, WORKER_OUTPUT_CAP_PARAM};

pub(super) const MODEL_LOADING_RETRY_AFTER: &str = RetryAfter::DEFAULT.model_loading;
pub(super) const MODEL_LOADING_ERROR_CODE: &str = "MODEL_LOADING";
/// Sealed cold-start wake quota refused (#2426): the org exceeded its
/// cold-starts-per-hour ceiling, so the dispatcher declined to buy a wake.
/// A deliberate quota refusal, surfaced as 429 — terminal, and deliberately
/// absent from the retryable lists: an hourly quota must not invite SDK
/// auto-retry storms the way MODEL_LOADING's short Retry-After does.
pub(super) const COLD_START_RATE_LIMITED_ERROR_CODE: &str = "COLD_START_RATE_LIMITED";
/// Server-side OOM recovery exhausted. Workers stamp this on
/// ``WorkResult.error_code`` when the per-batch ``cache_clear → evict_lru
/// → split_batch`` strategy still runs out of GPU memory; the gateway
/// translates it into HTTP 503 + ``Retry-After`` so the SDK auto-retries
/// with bounded exponential backoff. The worker is **not** marked
/// unhealthy — it lost an allocation race, it isn't broken.
pub(super) const RESOURCE_EXHAUSTED_ERROR_CODE: &str = "RESOURCE_EXHAUSTED";
pub(super) const RESOURCE_EXHAUSTED_RETRY_AFTER: &str = RetryAfter::DEFAULT.resource_exhausted;
/// Worker is loading a LoRA adapter on demand. The SDK retries this with
/// the same ``provision_timeout_s`` budget it uses for ``MODEL_LOADING``;
/// see ``sie_sdk.client._shared.LORA_LOADING_*``.
pub(super) const LORA_LOADING_ERROR_CODE: &str = "LORA_LOADING";
pub(super) const LORA_LOADING_RETRY_AFTER: &str = RetryAfter::DEFAULT.lora_loading;
/// A worker could not serve the item now, for example because a remote
/// profile's upstream is busy, unreachable or rate capped. Retryable, with the
/// worker's ``retry_after_s`` when it gave one.
pub(super) const QUEUE_FULL_ERROR_CODE: &str = "QUEUE_FULL";
pub(super) const QUEUE_FULL_RETRY_AFTER: &str = RetryAfter::DEFAULT.queue_full;
/// `Retry-After` for a `rate_limit_exceeded` worker error without a usable
/// worker hint. A remote worker whose own rate or concurrency cap for its
/// upstream is reached sends the limiter's wait instead.
pub(super) const RATE_LIMIT_EXCEEDED_RETRY_AFTER: &str = "1";
/// Worker-side input exceeds the model's context window (for example a label
/// set that does not fit). Caller-fixable, so it maps to 400 like
/// ``INVALID_INPUT``; see ``sie_server.adapters.errors.InputTooLongError``.
pub(super) const INPUT_TOO_LONG_ERROR_CODE: &str = "INPUT_TOO_LONG";
pub(super) const PAYLOAD_TOO_LARGE_ERROR_CODE: &str = err_code::PAYLOAD_TOO_LARGE;
/// A worker refused an item's input. [`worker_error_http_status`] has no row
/// for it, so each route that answers it names its own status.
pub(super) const INVALID_INPUT_ERROR_CODE: &str = "INVALID_INPUT";

/// HTTP status mapping for a worker-emitted terminal error code.
///
/// Shared between ``/v1/generate/{model}`` and ``/v1/chat/completions``
/// so the wire status is identical regardless of which entrypoint
/// surfaced the failure.
pub(crate) fn worker_error_http_status(code: &str) -> StatusCode {
    match code {
        "invalid_request" | "unsupported_field" => StatusCode::BAD_REQUEST,
        "context_exceeded" | INPUT_TOO_LONG_ERROR_CODE => StatusCode::BAD_REQUEST,
        PAYLOAD_TOO_LARGE_ERROR_CODE => StatusCode::PAYLOAD_TOO_LARGE,
        RESOURCE_EXHAUSTED_ERROR_CODE
        | MODEL_LOADING_ERROR_CODE
        | LORA_LOADING_ERROR_CODE
        | QUEUE_FULL_ERROR_CODE => StatusCode::SERVICE_UNAVAILABLE,
        MODEL_LOAD_FAILED_ERROR_CODE => StatusCode::BAD_GATEWAY,
        "transport_failure" => StatusCode::SERVICE_UNAVAILABLE,
        "cancelled" => StatusCode::REQUEST_TIMEOUT,
        "rate_limit_exceeded" => StatusCode::TOO_MANY_REQUESTS,
        COLD_START_RATE_LIMITED_ERROR_CODE => StatusCode::TOO_MANY_REQUESTS,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

/// OpenAI ``error.type`` mapping for a worker-emitted terminal error
/// code. Pairs with :func:`worker_error_http_status`.
pub(crate) fn worker_error_openai_type(code: &str) -> &'static str {
    match code {
        "invalid_request" | "unsupported_field" | PAYLOAD_TOO_LARGE_ERROR_CODE => {
            oai_type::INVALID_REQUEST
        }
        // OpenAI types a context-length refusal as an invalid request.
        "context_exceeded" | INPUT_TOO_LONG_ERROR_CODE => oai_type::INVALID_REQUEST,
        "rate_limit_exceeded" => oai_type::RATE_LIMIT,
        COLD_START_RATE_LIMITED_ERROR_CODE => oai_type::RATE_LIMIT,
        _ => oai_type::SERVER_ERROR,
    }
}

/// The `error.code` an OpenAI-compatible route sends for a worker code.
///
/// OpenAI names an input over the context window `context_length_exceeded`,
/// and OpenAI clients find that name in the error. The SIE code then travels
/// in `X-SIE-Error-Code`, which the SIE SDKs read before the body. Every other
/// code is sent as it is.
pub(crate) fn worker_error_openai_code(code: &str) -> &str {
    match code {
        "context_exceeded" | INPUT_TOO_LONG_ERROR_CODE => oai_code::CONTEXT_LENGTH_EXCEEDED,
        _ => code,
    }
}

/// The `error.code` and `param` an OpenAI-compatible route sends for a worker
/// code and its client-safe parameter.
///
/// A worker refuses a request over the model's output cap with
/// `context_exceeded` and the parameter `max_new_tokens`. That is not an input
/// over the context window, and a client that trims the prompt on
/// `context_length_exceeded` would trim it for nothing. It is sent as an
/// invalid request on `max_tokens`, as the route's own output-cap check sends
/// it. Every other code takes [`worker_error_openai_code`] and keeps its
/// parameter.
pub(crate) fn worker_error_openai_code_and_param<'a>(
    code: &'static str,
    param: Option<&'a str>,
) -> (&'static str, Option<&'a str>) {
    if code == oai_code::CONTEXT_EXCEEDED && param == Some(WORKER_OUTPUT_CAP_PARAM) {
        return (oai_code::INVALID_REQUEST, Some("max_tokens"));
    }
    (worker_error_openai_code(code), param)
}

/// The `error.type` the native generate route sends for a worker code. Its
/// body keeps the SIE code in `error.code` and, for an input over the context
/// window, the type `context_length_exceeded` it has always sent.
pub(crate) fn worker_error_native_type(code: &str) -> &'static str {
    match code {
        "context_exceeded" | INPUT_TOO_LONG_ERROR_CODE => NATIVE_CONTEXT_LENGTH_TYPE,
        _ => worker_error_openai_type(code),
    }
}

/// The native generate route's `error.type` for an input over the context
/// window.
const NATIVE_CONTEXT_LENGTH_TYPE: &str = "context_length_exceeded";

/// Retry semantics for a transient worker-emitted error code: the
/// `Retry-After` header value (seconds, as a string) paired with the
/// canonical SIE error code, or `None` when the code is not a known
/// retryable signal.
///
/// Single source of truth shared by the streaming (OpenAI-envelope) and unary
/// (SIE-native [`super::proxy::build_retryable_error_response`]) paths — the two surfaces
/// render the error body differently but agree on the retry semantics. Pairs
/// with [`worker_error_http_status`] / [`worker_error_openai_type`].
pub(crate) fn worker_error_retry_after(
    code: &str,
    worker_retry_after_s: Option<u16>,
) -> Option<(String, &'static str)> {
    let worker_hint = || {
        worker_retry_after_s
            .filter(|value| (1..=60).contains(value))
            .map(|value| value.to_string())
    };
    match code {
        RESOURCE_EXHAUSTED_ERROR_CODE => Some((
            worker_hint().unwrap_or_else(|| RESOURCE_EXHAUSTED_RETRY_AFTER.to_string()),
            RESOURCE_EXHAUSTED_ERROR_CODE,
        )),
        QUEUE_FULL_ERROR_CODE => Some((
            worker_hint().unwrap_or_else(|| QUEUE_FULL_RETRY_AFTER.to_string()),
            QUEUE_FULL_ERROR_CODE,
        )),
        MODEL_LOADING_ERROR_CODE => Some((
            worker_hint().unwrap_or_else(|| MODEL_LOADING_RETRY_AFTER.to_string()),
            MODEL_LOADING_ERROR_CODE,
        )),
        LORA_LOADING_ERROR_CODE => Some((
            worker_hint().unwrap_or_else(|| LORA_LOADING_RETRY_AFTER.to_string()),
            LORA_LOADING_ERROR_CODE,
        )),
        oai_code::RATE_LIMIT_EXCEEDED => Some((
            worker_hint().unwrap_or_else(|| RATE_LIMIT_EXCEEDED_RETRY_AFTER.to_string()),
            err_code::RATE_LIMIT,
        )),
        _ => None,
    }
}

/// The unary routes (encode, score, extract) answer a batch whose failed
/// items all carry one of these codes with a retryable `503`, and its hint
/// from [`worker_error_retry_after`]. `rate_limit_exceeded` is retryable on
/// the generation routes only, and fails a unary batch as a `500`. The set
/// mirrors the SDK's auto-retry table, see ``sie_sdk.client._shared``.
pub(crate) fn unary_retryable_error_code(code: &str) -> Option<&'static str> {
    match code {
        RESOURCE_EXHAUSTED_ERROR_CODE => Some(RESOURCE_EXHAUSTED_ERROR_CODE),
        MODEL_LOADING_ERROR_CODE => Some(MODEL_LOADING_ERROR_CODE),
        LORA_LOADING_ERROR_CODE => Some(LORA_LOADING_ERROR_CODE),
        QUEUE_FULL_ERROR_CODE => Some(QUEUE_FULL_ERROR_CODE),
        _ => None,
    }
}

/// The caller-fixable codes the unary routes answer with the worker
/// contract's terminal body, and its status. The status is
/// [`worker_error_http_status`]'s, except for `INVALID_INPUT`, which that
/// table has no row for.
pub(crate) fn unary_terminal_client_error(code: &str) -> Option<(StatusCode, &'static str)> {
    let canonical = match code {
        INVALID_INPUT_ERROR_CODE => {
            return Some((StatusCode::BAD_REQUEST, INVALID_INPUT_ERROR_CODE));
        }
        INPUT_TOO_LONG_ERROR_CODE => INPUT_TOO_LONG_ERROR_CODE,
        PAYLOAD_TOO_LARGE_ERROR_CODE => PAYLOAD_TOO_LARGE_ERROR_CODE,
        COLD_START_RATE_LIMITED_ERROR_CODE => COLD_START_RATE_LIMITED_ERROR_CODE,
        _ => return None,
    };
    Some((worker_error_http_status(canonical), canonical))
}

/// The codes the unary routes answer with an `INVALID_REQUEST` body, at the
/// status [`worker_error_http_status`] gives them.
pub(crate) fn unary_client_error_code(code: &str) -> Option<&'static str> {
    match code {
        "invalid_request" => Some("invalid_request"),
        "unsupported_field" => Some("unsupported_field"),
        _ => None,
    }
}

/// Map a SIE-native ``finish_reason`` onto the OpenAI vocabulary.
///
/// SIE-native values include ``stop``, ``length``, ``error``,
/// ``cancelled``. OpenAI accepts ``stop`` | ``length`` | ``tool_calls``
/// | ``content_filter`` | ``function_call``. Unknown SIE values map to
/// ``stop`` so SDKs that strictly validate the enum still parse the
/// response.
pub(crate) fn map_chat_finish_reason(sie: &str) -> &'static str {
    match sie {
        "length" => "length",
        // ``tool_calls`` is a first-class OpenAI finish reason emitted
        // when the model produced a tool-call delta stream; pass it
        // through unchanged so SDKs route to their function-calling
        // branch.
        "tool_calls" => "tool_calls",
        // ``content_filter`` and ``function_call`` are valid OpenAI
        // finish reasons the worker can emit (see
        // ``queue::streaming::is_known_finish_reason``). Pass them
        // through so a safety-stopped completion is not silently
        // reported as a clean ``stop``.
        "content_filter" => "content_filter",
        "function_call" => "function_call",
        // ``stop``, ``cancelled``, ``error`` all collapse to ``stop`` —
        // OpenAI does not have a distinct error/cancelled finish
        // reason on the success body; non-success outcomes never reach
        // this branch.
        _ => "stop",
    }
}
