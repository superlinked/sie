use axum::body::{to_bytes, Body};
use axum::extract::{Request, State};
use axum::http::{Extensions, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine;
use dashmap::DashMap;
use percent_encoding::{percent_decode_str, utf8_percent_encode, NON_ALPHANUMERIC};
use rmp_serde;
use serde_json::{json, Map, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, error, info, warn, Instrument};

use crate::config::timeout_from_secs;
use crate::endpoint::InferenceEndpoint;
use crate::http_error::{
    code as err_code, embeddings_error, json_detail, json_detail_merge, json_openai_error,
    openai_code as oai_code, openai_type as oai_type, GatewayOwnedFault,
};
use crate::observability::metrics as telemetry;
use crate::queue::dispatch::{
    DispatchDurability, DispatchError, PendingDispatchKind, WorkDispatcher, WorkDispatcherExt,
};
use crate::queue::lane_admission::LaneKey;
use crate::queue::publisher;
use crate::queue::streaming::{
    client_safe_worker_error_code, client_safe_worker_error_message,
    client_safe_worker_error_param, is_lower_sha256, UpstreamFailureReason,
    MODEL_LOAD_FAILED_ERROR_CODE, MODEL_LOAD_FAILED_PUBLIC_MESSAGE,
};

use crate::server::{
    AppState, GenerationRequestIntent, GenerationRoutePolicy, GovernedGenerationRoute,
    ModelAccessPolicy, RemoteRouteReason,
};
use crate::state::demand_tracker::PhysicalLane;
use crate::state::model_registry::{ModelRegistry, ResolveError};
use crate::state::pool_manager::{normalize_pool_name, PoolManager, DEFAULT_POOL_NAME};
use crate::state::worker_registry::{QueueRoute, WorkerRegistry};
use crate::types::model::{
    reasoning_effort_malformed_message, FallbackTrigger, REASONING_EFFORT_VALUES,
};
use crate::types::AuditEntry;

use crate::middleware::auth::request_token_id;

use super::model_suggestions::{
    not_found_hint, unknown_model_extra, unknown_model_message, NotFoundHint,
};
use super::serving_disclosure::{
    remote_forbidden, DeferredFallbackFinish, FallbackAttempt, ServingDisclosure,
    UnansweredBeforeDeadline,
};

#[allow(unused_imports)]
pub use crate::handlers::responses::responses_dispatch_inputs;

const GATEWAY_VERSION: &str = env!("CARGO_PKG_VERSION");

/// The ONE ingress bound every JSON body-bearing route accepts.
///
/// 16 MiB: enough headroom for multimodal content parts (base64 images) while
/// closing the trivial OOM-under-concurrency vector the legacy 256 MiB cap left
/// open. `/v1/encode`, `/v1/score`, `/v1/embeddings`, `/v1/chat/completions`,
/// `/v1/completions` and `/v1/responses` all derive from it; only the two
/// routes that carry inline native MEDIA (`generate`'s images, `extract`'s
/// audio) raise it, and they say why below.
///
/// `pub` and singular on purpose: a gate, a probe, or a second surface that
/// buffers a body on a route's behalf must pin to the route's own number.
/// Smaller and it denies legitimate traffic the route would have served; larger
/// and it is a way around the rail. Both mistakes have shipped here before.
pub const MAX_JSON_BODY_BYTES: usize = 16 * 1024 * 1024;

const MAX_PROXY_BODY: usize = MAX_JSON_BODY_BYTES;
// Native generate accepts bounded inline images. A 16 MiB decoded image grows
// to ~21.4 MiB in base64; leave room for the prompt and JSON envelope while
// still bounding aggregate request memory at ingress.
const MAX_GENERATE_BODY: usize = 24 * 1024 * 1024;
const MAX_GENERATE_IMAGES: usize = 16;
const MAX_GENERATE_IMAGE_BYTES: usize = 16 * 1024 * 1024;
const MAX_GENERATE_IMAGE_BASE64_CHARS: usize = 4 * MAX_GENERATE_IMAGE_BYTES.div_ceil(3);
// The audio preprocessor accepts 24 MiB of encoded media. Base64 expands that
// to exactly 32 MiB; leave bounded room for the surrounding native JSON item.
const MAX_EXTRACT_BODY: usize = 34 * 1024 * 1024;

/// The ingress body cap for ONE native queue endpoint (`encode` / `score` /
/// `extract` / `generate`).
///
/// Public so a surface that carries a native body without being the native
/// route — the managed cost-estimate dry run's `{endpoint, request}` envelope
/// (#2435) — bounds that body at the SAME number the route itself does. The
/// caps are abuse rails on planner/ingress work; a second surface that accepts
/// a larger body than the route it prices is a way around the rail.
pub fn native_request_body_limit(endpoint: &str) -> usize {
    match endpoint {
        "generate" => MAX_GENERATE_BODY,
        "extract" => MAX_EXTRACT_BODY,
        _ => MAX_PROXY_BODY,
    }
}

/// The ingress body cap for ONE OpenAI-compatible route.
///
/// Public for the same reason as [`native_request_body_limit`], and separate
/// from it because the compat generation routes do NOT take the 24 MiB native
/// `generate` cap: inline chat media (base64 `image_url` / `video_url` data URIs)
/// rides inside this shared [`MAX_JSON_BODY_BYTES`] bound, which is therefore
/// also the effective per-request media ceiling. An estimate that bounded a chat
/// body at the native number would accept 1.5x what the route it prices
/// accepts — the exact way around the rail this helper exists to prevent
/// (#2435).
pub fn compat_request_body_limit(_path: &str) -> usize {
    MAX_JSON_BODY_BYTES
}

/// The bound on an inner NATIVE response an OpenAI-compatible wrapper must
/// buffer whole before it can reshape it.
///
/// # Why it is separate from the request cap
///
/// This bound used to be `compat_request_body_limit("/v1/embeddings")`. Reusing
/// a REQUEST cap for a RESPONSE is wrong regardless of the number: `/v1/embeddings`
/// is the one compat surface whose reply is an *amplification* of its request —
/// N short texts in, N × `dim` floats out — so the two quantities are unrelated,
/// and a future change to the ingress cap would silently move this bound.
/// Owning the constant separately is the actual fix; the value below is a second,
/// independent decision.
///
/// # Why the value is 16 MiB, and why it is CHOSEN rather than derived
///
/// An earlier revision of this constant set 64 MiB and claimed it was "anchored"
/// to `queue::publisher::MAX_RESULT_CHUNK_RESERVED_BYTES_PER_REQUEST`. That was
/// wrong twice over, and the corrected reasoning is recorded here so it is not
/// re-derived the same way:
///
/// 1. That constant bounds a RESERVATION, not a payload. `result_chunk_reservation_bytes`
///    computes `payload × 3 + 4 KiB` and checks the PRODUCT against the 64 MiB
///    limit, so the payload it authorises is ~21.3 MiB, not 64 MiB.
/// 2. The rail is not even on this path. Embedding item results are ~4 KiB, far
///    under `PAYLOAD_OFFLOAD_THRESHOLD` (just under 1 MiB), so they never chunk. The
///    per-request number is also only safe because of a process-wide budget that
///    has no analogue here — nothing counts the compat wrapper's allocation.
///
/// There is no honest derivation available, because **no bound both admits every
/// reply this surface can produce AND fits the container.** At the queue maximum
/// (`MAX_QUEUE_REQUEST_ITEMS` = 4096) a float reply is ~90 MB at 1024 dims and
/// ~224 MB at 2560 dims (`Qwen/Qwen3-Embedding-4B`, shipped on this very surface
/// in `beta-launch-v1.yaml`). The handler holds roughly four copies at once (the
/// buffer, the parsed tree, the projected `data`, and the re-serialised body).
/// Four ~224 MB copies total ~896 MB, or about 1 GB for one request; concurrent
/// requests can therefore drive the process into several gigabytes. So this is
/// a CHOSEN bound with a stated rationale, not a derived one.
///
/// The choice is to hold today's effective bound exactly. 16 MiB is what the
/// surface enforces in production right now, so it is provably non-breaking in
/// BOTH directions: it refuses nothing that is served today, and it raises
/// per-request heap by nothing. Raising it would trade a clean, diagnosable 413
/// for an OOM kill that can also destroy unrelated concurrent requests —
/// strictly worse than the refusal it removes.
///
/// # What this deliberately does NOT fix
///
/// The 256-item ingress cap on `/v1/embeddings` prevents known-undeliverable
/// large batches from reaching this post-dispatch rail. This cap remains the
/// fail-closed backstop for output amplification, unexpected model dimensions,
/// and any future response-shape growth.
const MAX_COMPAT_RESPONSE_BODY: usize = 16 * 1024 * 1024;

/// Outcome of buffering an inner native response under
/// [`MAX_COMPAT_RESPONSE_BODY`].
///
/// The two failure arms are deliberately distinct because they earn different
/// caller-facing verdicts — but note that both are GATEWAY-OWNED faults for
/// billing: the worker has already run and reported its units by the time this
/// runs, and the customer receives no embeddings either way.
#[derive(Debug)]
pub(crate) enum CompatResponseBody {
    Buffered(axum::body::Bytes),
    /// The reply exceeded [`MAX_COMPAT_RESPONSE_BODY`]. Carries the observed
    /// length when the body announced one, so the caller can scale their batch
    /// by a known factor instead of guessing.
    TooLarge {
        observed: Option<u64>,
    },
    /// The body could not be read at all — a genuine stream failure, NOT a size
    /// condition.
    Unreadable,
}

/// Buffer an inner native response, classifying over-cap separately from
/// unreadable.
///
/// # Why this is not simply `to_bytes(body, CAP + 1)` and a length comparison
///
/// That was the first attempt and it was inoperative (#2617). `axum::body::to_bytes`
/// IS `Limited::new(body, limit).collect()`, and `Limited` yields
/// `LengthLimitError` the moment a frame would push the running total past the
/// limit — it does not collect the body and then check. So `Ok` can never carry
/// a length ABOVE the limit, and a `len() > CAP` guard over a `CAP + 1` limit
/// matches at exactly ONE size: `CAP + 1`. Every genuinely oversized reply took
/// the error arm and returned the opaque 500 the change existed to replace.
/// `compat_response_cap_classifies_sizes_past_the_boundary` pins `CAP + 2` and a
/// 4× oversize precisely because the old shape passed a `CAP`/`CAP + 1` test
/// while the branch was dead.
///
/// Two stages, so every body shape lands correctly:
///
/// 1. **Size hint first.** An in-process reply (which is what `proxy_request`
///    returns — a complete `Vec<u8>`) announces its exact length, so an oversized
///    body is refused WITHOUT allocating it. That is the whole point of checking
///    first: buffering 90 MB in order to discard it is the memory spike this cap
///    exists to prevent.
/// 2. **Downcast the limit error.** For a body that announces nothing, buffer to
///    the cap and recover the distinction from the error's source chain. This is
///    why `http-body-util` is a direct dependency.
pub(crate) async fn buffer_compat_response_body(body: Body) -> CompatResponseBody {
    use hyper::body::Body as _;

    // `lower()` is a guaranteed minimum, so exceeding the cap here is proof, not
    // an estimate. Unknown-length bodies report 0 and fall through to stage 2.
    let announced = body.size_hint().lower();
    if announced > MAX_COMPAT_RESPONSE_BODY as u64 {
        return CompatResponseBody::TooLarge {
            observed: Some(announced),
        };
    }
    match to_bytes(body, MAX_COMPAT_RESPONSE_BODY).await {
        Ok(bytes) => CompatResponseBody::Buffered(bytes),
        Err(error) if is_length_limit_error(&error) => {
            CompatResponseBody::TooLarge { observed: None }
        }
        Err(_) => CompatResponseBody::Unreadable,
    }
}

/// A terminal `/v1/embeddings` error for a POST-DISPATCH failure, marked as
/// gateway-owned so a metered composition releases the hold.
///
/// The worker already ran and the meter already holds its units by the time any
/// caller of this runs (the dispatcher records authoritative units *before*
/// fulfilling the result channel). Without the marker, the managed edge falls
/// through to `settle_planned_request`, which bills every recorded dispatch
/// regardless of the response status — so the customer pays in full for a
/// response carrying zero embeddings. That is the defect class of #2641, and it
/// is what [`GatewayOwnedFault`]'s own doc names: "a response body larger than
/// the read bound".
///
/// The status is the CALLER's verdict (retry or don't); the marker is the
/// BILLING verdict (charge or don't). A terminal 4xx and a gateway-owned fault
/// are not in tension: the caller must change their request, and they still owe
/// nothing for the batch that produced no output.
fn compat_translation_fault(
    stage: &'static str,
    status: StatusCode,
    code: &str,
    param: Option<&str>,
    message: String,
) -> Response {
    GatewayOwnedFault::new(stage)
        .mark((status, Json(embeddings_error(code, param, message))).into_response())
}

/// The code of a slot whose result the gateway received and could not decode.
const RESULT_DECODE_FAILED_ERROR_CODE: &str = "RESULT_DECODE_FAILED";

/// The first input that the worker failed in a native reply whose items keep
/// their slots: its index and the item's `error`. A result that the gateway
/// could not decode is not one, because the worker answered that input.
pub(crate) fn failed_input(items: &[Value]) -> Option<(usize, &Map<String, Value>)> {
    items.iter().enumerate().find_map(|(index, item)| {
        let error = item.get("error")?.as_object()?;
        let code = error.get("code").and_then(Value::as_str);
        (code != Some(RESULT_DECODE_FAILED_ERROR_CODE)).then_some((index, error))
    })
}

/// The OpenAI error for the input `param` that the worker failed, from the
/// item's `error`. It never carries [`GatewayOwnedFault`]. The worker produced
/// no result for this input, so no complete result goes undelivered.
///
/// A code that the worker asks to retry keeps its retryable status and
/// `Retry-After`. Any other failure is a terminal `400 invalid_request_error`,
/// which OpenAI clients do not retry. The message repeats the worker's own only
/// for a refused input or a retryable code, and never the input text.
pub(crate) fn failed_input_response(param: &str, error: &Map<String, Value>) -> Response {
    let code = error
        .get("code")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let reason = error
        .get("message")
        .and_then(Value::as_str)
        .filter(|message| !message.is_empty());
    let hint = error
        .get("retry_after_s")
        .and_then(Value::as_u64)
        .and_then(|seconds| u16::try_from(seconds).ok());
    let mut response = match worker_error_retry_after(code, hint) {
        Some((retry_after, canonical)) => {
            let reason = reason.unwrap_or("the model cannot serve it now, retry later");
            let message = format!("{param} was not processed: {reason}");
            let body = embeddings_error(canonical, Some(param), message);
            let mut response = (worker_error_http_status(code), Json(body)).into_response();
            if let Ok(value) = HeaderValue::from_str(&retry_after) {
                response
                    .headers_mut()
                    .insert(HeaderName::from_static("retry-after"), value);
            }
            response
        }
        None => {
            let refused = matches!(code, INVALID_INPUT_ERROR_CODE | INPUT_TOO_LONG_ERROR_CODE);
            let reason = reason
                .filter(|_| refused)
                .unwrap_or("the model could not process this input");
            let message = format!("{param} was not processed: {reason}");
            let (kind, mapped) = crate::http_error::openai_error_from_detail_code(code);
            let mapped = if kind == oai_type::INVALID_REQUEST {
                mapped
            } else {
                oai_code::INVALID_REQUEST
            };
            let body = json_openai_error(message, oai_type::INVALID_REQUEST, Some(param), mapped);
            (StatusCode::BAD_REQUEST, Json(body)).into_response()
        }
    };
    if let Some(value) = Some(code)
        .filter(|code| !code.is_empty())
        .and_then(|code| HeaderValue::from_str(code).ok())
    {
        response
            .headers_mut()
            .insert(HeaderName::from_static("x-sie-error-code"), value);
    }
    response
}

/// Is this `axum::Error` the length-limit condition rather than a broken stream?
///
/// `to_bytes` boxes `LengthLimitError` behind `axum::Error`, so the discriminator
/// is only reachable by walking the source chain. Matching on the Display string
/// would work today and rot silently on any upstream wording change; the downcast
/// cannot.
///
/// `pub` so the managed composition's own `to_bytes` call sites reuse this exact
/// discriminator rather than restating the downcast — the same reason the size
/// bounds themselves are imported rather than copied.
pub fn is_length_limit_error(error: &axum::Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = source {
        if current
            .downcast_ref::<http_body_util::LengthLimitError>()
            .is_some()
        {
            return true;
        }
        source = std::error::Error::source(current);
    }
    false
}

pub(crate) fn request_body_error(
    error: &axum::Error,
    limit: usize,
) -> (StatusCode, &'static str, String) {
    if is_length_limit_error(error) {
        (
            StatusCode::PAYLOAD_TOO_LARGE,
            err_code::PAYLOAD_TOO_LARGE,
            format!("Request body too large (max {limit} bytes)"),
        )
    } else {
        (
            StatusCode::BAD_REQUEST,
            err_code::INVALID_REQUEST,
            "Failed to read request body".to_string(),
        )
    }
}

/// The largest [`native_request_body_limit`] across every native endpoint —
/// the bound an envelope that can carry ANY of them must buffer to.
///
/// `dead_code`-allowed because the `sie-gateway` BINARY compiles this module
/// tree independently of the library (see the note in `lib.rs`), and only the
/// downstream composition crate reads this constant.
#[allow(dead_code)]
pub const MAX_NATIVE_REQUEST_BODY: usize = {
    let generate_or_proxy = if MAX_GENERATE_BODY > MAX_PROXY_BODY {
        MAX_GENERATE_BODY
    } else {
        MAX_PROXY_BODY
    };
    if MAX_EXTRACT_BODY > generate_or_proxy {
        MAX_EXTRACT_BODY
    } else {
        generate_or_proxy
    }
};
static GATEWAY_VERSION_MINOR: std::sync::LazyLock<u32> =
    std::sync::LazyLock::new(|| env!("CARGO_PKG_VERSION_MINOR").parse().unwrap_or(0));

/// Compute a stable, non-secret OpenAI `system_fingerprint` for a response.
///
/// OpenAI's contract is that `system_fingerprint` changes when the backend
/// config changes, so a client can detect that the determinism guarantee may
/// have shifted. This gateway-side derivation keys it on the served `model`
/// plus the gateway build version: stable for a fixed deployment, and it
/// changes when the model or the gateway (deployed in lockstep with the
/// worker engine bundle) changes. Per-request sampler params (`seed`,
/// `temperature`) are deliberately excluded — those are the caller's input,
/// not the backend's config.
///
/// Follow-up (worker-side, see `t3-determinism-seed-system-fingerprint`): fold
/// the worker's pinned engine versions + runtime config (carried on the result
/// envelope) into this hash for a finer-grained fingerprint. Replacing the
/// previous always-`null` value is backward compatible (a non-null string is
/// equally valid per OpenAI's nullable schema).
pub(crate) fn system_fingerprint(model: &str) -> String {
    let mut input = String::with_capacity(model.len() + 1 + GATEWAY_VERSION.len());
    input.push_str(model);
    input.push('\u{0}');
    input.push_str(GATEWAY_VERSION);
    format!("fp_{:016x}", xxhash_rust::xxh3::xxh3_64(input.as_bytes()))
}

/// The `Retry-After` hints (seconds, as the wire strings stamped directly onto
/// retryable capacity responses) the gateway returns for each cold-load /
/// provisioning condition. One typed home for what were six loose constants,
/// and the seam a future PR populates from config to make these an operator
/// dial without a rebuild (see #1574). The named `*_RETRY_AFTER` constants
/// below are thin aliases over [`RetryAfter::DEFAULT`], so existing call sites
/// are unchanged.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RetryAfter {
    pub provisioning: &'static str,
    pub backpressure: &'static str,
    pub gateway_timeout: &'static str,
    pub model_loading: &'static str,
    pub resource_exhausted: &'static str,
    pub lora_loading: &'static str,
    pub queue_full: &'static str,
}

impl RetryAfter {
    /// Compile-time defaults. `provisioning` is the longer pre-execution
    /// capacity-miss hint (kept within the range common OpenAI SDKs honor);
    /// the rest are short transient-retry hints.
    pub const DEFAULT: RetryAfter = RetryAfter {
        provisioning: "60",
        backpressure: "5",
        gateway_timeout: "5",
        model_loading: "5",
        resource_exhausted: "5",
        lora_loading: "5",
        queue_full: "5",
    };
}

/// Provisioning is a retryable pre-execution capacity miss, not an accepted
/// asynchronous job. Keep the Retry-After hint within the range common OpenAI
/// SDKs honor directly.
pub(crate) const PROVISIONING_RETRY_AFTER: &str = RetryAfter::DEFAULT.provisioning;
/// [`PROVISIONING_RETRY_AFTER`] in whole seconds: what a lane counts as when
/// the transport gives no estimate for it.
const PROVISIONING_RETRY_AFTER_DEFAULT_S: u64 = 60;
/// Bounds, in whole seconds, on a transport's `Retry-After` estimate for a
/// provisioning answer ([`WorkDispatcher::provisioning_retry_after`]). The
/// floor is the gateway's short transient-retry hint. The ceiling depends on
/// the [`RouteKind`]. On a native route it is 300 seconds, well inside the
/// 15-minute default provisioning budget of the Python and TypeScript SDKs,
/// so that one hint cannot use up that budget. On a compatibility route it is
/// the 60 seconds up to which the OpenAI clients honor `Retry-After`. Above
/// that they ignore it and retry on their own short backoff.
const PROVISIONING_RETRY_AFTER_MIN_S: u64 = 5;
const NATIVE_PROVISIONING_RETRY_AFTER_MAX_S: u64 = 300;
const COMPATIBILITY_PROVISIONING_RETRY_AFTER_MAX_S: u64 = 60;
const BACKPRESSURE_RETRY_AFTER: &str = RetryAfter::DEFAULT.backpressure;
const GATEWAY_TIMEOUT_RETRY_AFTER: &str = RetryAfter::DEFAULT.gateway_timeout;
const MODEL_LOADING_RETRY_AFTER: &str = RetryAfter::DEFAULT.model_loading;
const MODEL_LOADING_ERROR_CODE: &str = "MODEL_LOADING";
/// Sealed cold-start wake quota refused (#2426): the org exceeded its
/// cold-starts-per-hour ceiling, so the dispatcher declined to buy a wake.
/// A deliberate quota refusal, surfaced as 429 — terminal, and deliberately
/// absent from the retryable lists: an hourly quota must not invite SDK
/// auto-retry storms the way MODEL_LOADING's short Retry-After does.
const COLD_START_RATE_LIMITED_ERROR_CODE: &str = "COLD_START_RATE_LIMITED";
/// Server-side OOM recovery exhausted. Workers stamp this on
/// ``WorkResult.error_code`` when the per-batch ``cache_clear → evict_lru
/// → split_batch`` strategy still runs out of GPU memory; the gateway
/// translates it into HTTP 503 + ``Retry-After`` so the SDK auto-retries
/// with bounded exponential backoff. The worker is **not** marked
/// unhealthy — it lost an allocation race, it isn't broken.
const RESOURCE_EXHAUSTED_ERROR_CODE: &str = "RESOURCE_EXHAUSTED";
const RESOURCE_EXHAUSTED_RETRY_AFTER: &str = RetryAfter::DEFAULT.resource_exhausted;
/// Worker is loading a LoRA adapter on demand. The SDK retries this with
/// the same ``provision_timeout_s`` budget it uses for ``MODEL_LOADING``;
/// see ``sie_sdk.client._shared.LORA_LOADING_*``.
const LORA_LOADING_ERROR_CODE: &str = "LORA_LOADING";
const LORA_LOADING_RETRY_AFTER: &str = RetryAfter::DEFAULT.lora_loading;
/// A worker could not serve the item now, for example because a remote
/// profile's upstream is busy, unreachable or rate capped. Retryable, with the
/// worker's ``retry_after_s`` when it gave one.
const QUEUE_FULL_ERROR_CODE: &str = "QUEUE_FULL";
const QUEUE_FULL_RETRY_AFTER: &str = RetryAfter::DEFAULT.queue_full;
/// `Retry-After` for a `rate_limit_exceeded` worker error without a usable
/// worker hint. A remote worker whose own rate or concurrency cap for its
/// upstream is reached sends the limiter's wait instead.
const RATE_LIMIT_EXCEEDED_RETRY_AFTER: &str = "1";
/// The code a remote worker answers when its numerical admission check
/// refuses an admitted item before calling the upstream.
const INFERENCE_ERROR_ERROR_CODE: &str = "INFERENCE_ERROR";
const INVALID_INPUT_ERROR_CODE: &str = "INVALID_INPUT";
/// Worker-side input exceeds the model's context window (for example a label
/// set that does not fit). Caller-fixable, so it maps to 400 like
/// ``INVALID_INPUT``; see ``sie_server.adapters.errors.InputTooLongError``.
const INPUT_TOO_LONG_ERROR_CODE: &str = "INPUT_TOO_LONG";
const PAYLOAD_TOO_LARGE_ERROR_CODE: &str = err_code::PAYLOAD_TOO_LARGE;

/// Fallback `max_tokens` applied to a chat-completions request that
/// omits both `max_completion_tokens` and `max_tokens`.
///
/// OpenAI treats `max_tokens` as optional (the server picks a default),
/// so an OpenAI-compatible surface must not 400 when it is absent —
/// generic clients (Open WebUI, the `openai` SDK with no explicit cap)
/// routinely omit it. We default rather than reject. Operators can
/// override the value via `SIE_GATEWAY_DEFAULT_MAX_TOKENS`; see
/// [`default_max_tokens`].
const DEFAULT_MAX_TOKENS: u64 = 1024;

/// Resolve the chat-completions `max_tokens` default.
///
/// Reads `SIE_GATEWAY_DEFAULT_MAX_TOKENS` and falls back to
/// [`DEFAULT_MAX_TOKENS`] when the env var is unset or unparseable.
/// Centralised so the handler and its tests agree on one source of
/// truth (the test asserts the no-token path resolves to this value
/// rather than hard-coding the literal).
fn default_max_tokens() -> u64 {
    std::env::var("SIE_GATEWAY_DEFAULT_MAX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_MAX_TOKENS)
}

/// Track which SDK minor versions we've already warned about (to warn once per minor).
/// ``DashSet`` rather than ``Mutex<HashSet>`` so the version-skew path
/// doesn't acquire a Mutex on every request — mirrors the lock-free
/// pattern used by ``SDK_VERSION_CACHE`` immediately below.
static SDK_WARNED_MINORS: std::sync::LazyLock<dashmap::DashSet<u32>> =
    std::sync::LazyLock::new(dashmap::DashSet::new);
/// Hard cap on `SDK_WARNED_MINORS` so a caller walking unique minor
/// versions in `X-SIE-SDK-Version` cannot grow the set without bound.
/// Real deployments see a handful of client minor versions; 1024
/// matches `SDK_VERSION_CACHE_CAP`.
const SDK_WARNED_MINORS_CAP: usize = 1024;

/// Per-unique-SDK-version cache of the parsed minor-version number.
///
/// Every inference request runs through [`check_sdk_version`] which
/// previously allocated a fresh `Vec<&str>` via `split('.')` and ran
/// a `u32::parse` every call. A gateway sees at most a handful of
/// unique SDK version strings over its lifetime (one per client
/// release), so a DashMap keyed by the raw header value folds the
/// parse work down to a single lookup on the hot path. `Option<u32>`
/// caches "unparseable" so malformed headers don't re-parse either.
///
/// **Hard size cap.** `X-SIE-SDK-Version` is caller-supplied, so a
/// buggy or hostile client could otherwise walk the key space with
/// unique strings on every request. Once `SDK_VERSION_CACHE_CAP`
/// entries are populated we stop memoising and fall back to
/// parse-on-every-request (which is what `main` did before this
/// optimisation existed, so the worst case is still bounded).
/// 1024 entries is well above the real client-release count and
/// well below any memory worry — `Arc<str>` + `Option<u32>` costs
/// ~32 B per entry plus the version string itself.
static SDK_VERSION_CACHE: std::sync::LazyLock<DashMap<Arc<str>, Option<u32>>> =
    std::sync::LazyLock::new(DashMap::new);
const SDK_VERSION_CACHE_CAP: usize = 1024;

#[allow(dead_code)]
static HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
];

#[allow(dead_code)]
fn is_hop_by_hop(name: &str) -> bool {
    HOP_BY_HOP_HEADERS
        .iter()
        .any(|h| h.eq_ignore_ascii_case(name))
}

#[derive(Debug, PartialEq, Eq)]
enum EnginePinParse {
    None,
    Some(String),
    Unknown(String),
    InvalidUtf8,
}

fn parse_engine_pin(headers: &HeaderMap) -> EnginePinParse {
    let Some(raw) = headers.get("x-sie-engine") else {
        return EnginePinParse::None;
    };
    let s = match raw.to_str() {
        Ok(s) => s,
        Err(_) => return EnginePinParse::InvalidUtf8,
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return EnginePinParse::None;
    }
    use crate::types::bundle::KNOWN_ENGINES;
    let normalised = trimmed.to_ascii_lowercase();
    if KNOWN_ENGINES.contains(&normalised.as_str()) {
        EnginePinParse::Some(normalised)
    } else {
        EnginePinParse::Unknown(trimmed.to_string())
    }
}

/// Outcome of resolving the JetStream pool to publish work for a request.
#[derive(Debug, PartialEq, Eq)]
enum PoolResolution {
    /// A healthy worker is registered and this is the pool to publish to.
    Route(QueueRoute),
    /// Caller pinned a logical pool that is not present in the pool manager.
    PoolNotFound(String),
    /// No healthy worker matches the requested `(pool, machine_profile,
    /// bundle)` lane — the caller should emit the surface-specific
    /// provisioning response and record pending demand so KEDA scales up.
    Provisioning,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProvisioningSurface {
    Native,
    OpenAiCompat,
}

/// The kind of route a request arrived on, which sets the ceiling on a
/// transport's provisioning `Retry-After` estimate. Distinct from
/// [`ProvisioningSurface`], the error envelope: native `/v1/generate`
/// answers in the OpenAI envelope but is a native route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RouteKind {
    /// `/v1/encode`, `/v1/score`, `/v1/extract` and `/v1/generate`.
    Native,
    /// The OpenAI-compatible routes and the other compatibility routes
    /// (`/v1/rerank`, `/v2/rerank`), including those that wrap a native route.
    Compatibility,
}

/// Marks the inner native request of a compatibility route. The gateway
/// creates it; a caller cannot supply it.
#[derive(Clone, Copy)]
pub(crate) struct CompatibilityRoute;

/// The source of the LoRA that the request's alias selected, which its caller
/// need not know and `/v1/models` does not list. No answer repeats it.
#[derive(Clone)]
pub(crate) struct AliasLoraSource(pub(crate) String);

/// Marks an inner extract whose items answer one request together: a failed
/// item answers in its slot as its error, instead of being dropped from a 200
/// or deciding the request here, so the caller weighs every item's outcome.
#[derive(Clone, Copy)]
pub(crate) struct WholeBatch;

/// A request's route kind: a compatibility route when its wrapper marked it
/// with [`CompatibilityRoute`], a native route otherwise.
fn route_kind(extensions: &Extensions) -> RouteKind {
    if extensions.get::<CompatibilityRoute>().is_some() {
        RouteKind::Compatibility
    } else {
        RouteKind::Native
    }
}

/// Result of `resolve_effective_pool` — bundles the routing decision
/// with a flag telling the caller whether the registry had an exact
/// `(bundle, machine_profile)` worker match.
///
/// The gateway records pending demand (for KEDA auto-scale) whenever
/// the caller expressed a machine-profile preference but the exact tuple has no
/// healthy worker. By reporting `exact_gpu_match` here we can fold
/// that probe into the same registry load the routing decision already
/// does, instead of doing a separate route lookup on the hot path.
#[derive(Debug, PartialEq, Eq)]
struct PoolLookup {
    resolution: PoolResolution,
    /// Logical pool whose spec/status should be used for admission decisions.
    admission_pool: String,
    /// Physical queue pool label for pending-demand metrics/KEDA.
    demand_pool: String,
    /// `true` iff a healthy worker with a non-empty pool name and
    /// machine-profile existed for the exact `(bundle, gpu)` tuple at
    /// lookup time.
    ///
    /// Always `false` when `gpu.is_empty()` (no exact tuple to match).
    /// Caller-pinned pools still probe the registry when a GPU is
    /// present so demand tracking can avoid spurious scale-up signals.
    exact_gpu_match: bool,
    /// Concrete machine-profile labels that should receive pending demand
    /// even when the caller did not send `X-SIE-MACHINE-PROFILE`.
    ///
    /// KEDA queries are exact `pool/profile/bundle` matches, so recording
    /// `machine_profile=""` cannot scale a specific lane. When the caller
    /// pins a GPU we record that one profile; when a cold gpu-agnostic
    /// request cannot name one, we fan demand across every profile the pool
    /// can provision so each candidate cold lane can scale from zero (a
    /// capable one comes up and serves; the others reap on scale-down).
    /// Empty when a healthy worker already exists or no profile is known.
    pending_demand_profiles: Vec<String>,
}

/// Strict allowlist for caller-supplied pool names (`[A-Za-z0-9_-]`).
///
/// The pool flows verbatim into the JetStream work subject
/// `sie.work.{pool}.{machine_profile}.{bundle}.{model}` (see
/// `queue::publisher::work_subject`).
/// `model` / `worker_id` are scrubbed via `normalize_model_id`, but the
/// pool was not — a pool containing `.`, `*`, `>`, or whitespace would
/// produce an illegal / re-tokenised subject (subject injection). Unlike
/// the model scrub (which degrades wonky chars to deterministic
/// underscores), silently mangling the pool would mis-route the request
/// to a *different* pool's subject, so we REJECT (OpenAI-shaped 400)
/// rather than mangle. Length is bounded so an absurd pool can't bloat
/// the subject or a downstream metric label.
fn is_valid_pool_name(pool: &str) -> bool {
    !pool.is_empty()
        && pool.len() <= 128
        && !pool.eq_ignore_ascii_case("_default")
        && pool
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
}

async fn apply_model_pool_default(
    requested_pool: &mut String,
    model_pool: Option<&str>,
    pool_manager: Option<&PoolManager>,
) -> Result<(), String> {
    let model_pool = model_pool.and_then(|pool| {
        let pool = pool.trim();
        if pool.is_empty() || pool.eq_ignore_ascii_case(DEFAULT_POOL_NAME) {
            None
        } else {
            Some(normalize_pool_name(pool))
        }
    });
    let Some(model_pool) = model_pool else {
        if requested_pool.is_empty() {
            *requested_pool = DEFAULT_POOL_NAME.to_string();
        }
        return Ok(());
    };
    if requested_pool.is_empty() {
        *requested_pool = model_pool.clone();
        return Ok(());
    }
    if *requested_pool == model_pool {
        return Ok(());
    }
    if let Some(manager) = pool_manager {
        if manager
            .queue_pool_for_pool(requested_pool)
            .await
            .is_some_and(|queue_pool| queue_pool == model_pool)
        {
            return Ok(());
        }
    }
    Err(format!(
        "Model is assigned to pool '{model_pool}', but request targeted pool '{requested_pool}'"
    ))
}

/// Pure decision logic for the scale-from-zero branch of `proxy_request`.
/// Kept as a free function so it can be unit-tested without standing up
/// an `AppState` / `WorkPublisher`.
///
/// Rules:
/// - If the caller pinned a pool via `X-SIE-Pool` and supplied a GPU,
///   route only when a healthy worker exists in that exact lane. Otherwise
///   return `Provisioning` and record pending demand for the pinned lane. If
///   they pinned only a pool, use the pool's provisionable profiles for
///   pending-demand fan-out, probing a concrete cold lane only when the pool
///   has exactly one profile.
/// - Otherwise look up a healthy default-pool worker for `(bundle, gpu)`.
///   The worker must also report the gateway's expected bundle config hash.
///   If GPU was specified and the exact tuple has no worker, return
///   provisioning for that cold lane; the gateway must not silently route to
///   another machine profile.
/// - If nothing resolves, return `Provisioning` so the caller can emit
///   provisioning response — regardless of whether the caller sent
///   `X-SIE-MACHINE-PROFILE`. Before the fix this branch only fired when
///   `gpu` was non-empty, which turned a normal cold start into a queue
///   timeout for default-routing clients.
#[cfg(test)]
async fn resolve_effective_pool(
    registry: &WorkerRegistry,
    pool_manager: Option<&PoolManager>,
    bundle: &str,
    gpu: &str,
    pool_name: &str,
    bundle_config_hash: &str,
) -> PoolLookup {
    resolve_effective_pool_for_model(
        registry,
        pool_manager,
        bundle,
        gpu,
        pool_name,
        bundle_config_hash,
        "",
    )
    .await
}

/// [`resolve_effective_pool`] for one model: a lane in which a worker that
/// reports the expected hash cannot serve `model` is not eligible (see
/// [`WorkerRegistry::resolve_queue_route_for_model`]).
async fn resolve_effective_pool_for_model(
    registry: &WorkerRegistry,
    pool_manager: Option<&PoolManager>,
    bundle: &str,
    gpu: &str,
    pool_name: &str,
    bundle_config_hash: &str,
    model: &str,
) -> PoolLookup {
    let resolve_route = |gpu: &str, pool: &str| {
        let lookup =
            registry.resolve_queue_route_for_model(bundle, gpu, pool, bundle_config_hash, model);
        if lookup.excluded_unsupported {
            telemetry::record_unsupported_model_route_exclusion();
        }
        lookup.route
    };
    if !pool_name.is_empty() {
        let normalized_pool = normalize_pool_name(pool_name);
        let Some(queue_pool) = queue_pool_for_request(pool_manager, pool_name).await else {
            return PoolLookup {
                resolution: PoolResolution::PoolNotFound(normalized_pool.clone()),
                admission_pool: normalized_pool,
                demand_pool: DEFAULT_POOL_NAME.to_string(),
                exact_gpu_match: false,
                pending_demand_profiles: Vec::new(),
            };
        };
        // Caller-pinned cold demand may only name profiles from the resolved
        // pool catalog. A syntactically valid caller header is not evidence
        // that a KEDA target exists.
        if gpu.is_empty() {
            let profiles = demand_profiles_for_pool(pool_manager, pool_name).await;
            // Probe the exact cold lane when the pool has a single profile;
            // otherwise probe profile-agnostically and let demand fan out.
            let lookup_gpu = if profiles.len() == 1 {
                profiles[0].as_str()
            } else {
                ""
            };
            let route = resolve_route(lookup_gpu, &queue_pool);
            let pending_demand_profiles = if route.is_none() {
                profiles
            } else {
                Vec::new()
            };
            return PoolLookup {
                resolution: match route {
                    Some(route) => PoolResolution::Route(route),
                    None => PoolResolution::Provisioning,
                },
                admission_pool: normalize_pool_name(pool_name),
                demand_pool: queue_pool,
                exact_gpu_match: false,
                pending_demand_profiles,
            };
        }

        let profiles = demand_profiles_for_pool(pool_manager, pool_name).await;
        let configured_profile = profiles
            .into_iter()
            .find(|profile| profile.eq_ignore_ascii_case(gpu));
        let route = resolve_route(gpu, &queue_pool);
        let exact_gpu_match = route.is_some();
        return PoolLookup {
            resolution: match route {
                Some(route) => PoolResolution::Route(route),
                None => PoolResolution::Provisioning,
            },
            admission_pool: normalize_pool_name(pool_name),
            demand_pool: queue_pool,
            exact_gpu_match,
            pending_demand_profiles: if exact_gpu_match {
                Vec::new()
            } else {
                configured_profile.into_iter().collect()
            },
        };
    }

    // Primary lookup. Folds the "was the exact tuple routable?"
    // question into the same registry load we use to pick a pool.
    let primary = resolve_route(gpu, DEFAULT_POOL_NAME);
    let exact_gpu_match = !gpu.is_empty() && primary.is_some();

    let resolution = match primary {
        Some(route) => PoolResolution::Route(route),
        None => PoolResolution::Provisioning,
    };
    let pending_demand_profiles = if !gpu.is_empty() && !exact_gpu_match {
        demand_profiles_for_pool(pool_manager, DEFAULT_POOL_NAME)
            .await
            .into_iter()
            .find(|profile| profile.eq_ignore_ascii_case(gpu))
            .into_iter()
            .collect()
    } else if matches!(resolution, PoolResolution::Provisioning) {
        demand_profiles_for_pool(pool_manager, DEFAULT_POOL_NAME).await
    } else {
        Vec::new()
    };
    PoolLookup {
        resolution,
        admission_pool: DEFAULT_POOL_NAME.to_string(),
        demand_pool: DEFAULT_POOL_NAME.to_string(),
        exact_gpu_match,
        pending_demand_profiles,
    }
}

async fn queue_pool_for_request(
    pool_manager: Option<&PoolManager>,
    pool_name: &str,
) -> Option<String> {
    let normalized = normalize_pool_name(pool_name);
    if normalized.is_empty() {
        return Some(DEFAULT_POOL_NAME.to_string());
    }
    let Some(manager) = pool_manager else {
        return Some(normalized);
    };
    manager.queue_pool_for_pool(&normalized).await
}

fn catalog_execution_hash_is_ready(bundle_config_hash: &str, uses_catalog_scope: bool) -> bool {
    !uses_catalog_scope || !bundle_config_hash.is_empty()
}

async fn demand_profiles_for_pool(
    pool_manager: Option<&PoolManager>,
    pool_name: &str,
) -> Vec<String> {
    match pool_manager {
        Some(manager) => manager.demand_profiles_for_pool(pool_name).await,
        None => Vec::new(),
    }
}

/// The message of a `503 PROVISIONING` answer. It names the model as the
/// caller sent it, never what routing resolved it to: machine profiles,
/// bundles and alias targets are deployment detail.
fn provisioning_message(requested_model: &str) -> String {
    format!(
        "Capacity for model '{requested_model}' is starting. Retry after the number of seconds in Retry-After."
    )
}

/// A transport's provisioning estimate in whole seconds, rounded up and
/// clamped to the provisioning `Retry-After` bounds of `route`.
fn bounded_provisioning_retry_after_s(estimate: Duration, route: RouteKind) -> u64 {
    let ceiling = match route {
        RouteKind::Native => NATIVE_PROVISIONING_RETRY_AFTER_MAX_S,
        RouteKind::Compatibility => COMPATIBILITY_PROVISIONING_RETRY_AFTER_MAX_S,
    };
    estimate
        .as_secs()
        .saturating_add(u64::from(estimate.subsec_nanos() > 0))
        .clamp(PROVISIONING_RETRY_AFTER_MIN_S, ceiling)
}

/// What the `Retry-After` of a `503 PROVISIONING` answer is estimated from:
/// the lanes the answer is about, each a lane's pool target as
/// [`lane_wake_target`] builds it, and the kind of route it answers. The
/// answer carries it in its extensions, so an answer held through a remote
/// attempt is estimated again when it is restored.
#[derive(Clone)]
pub(crate) struct ProvisioningEstimate {
    dispatcher: Option<Arc<dyn WorkDispatcher>>,
    targets: Vec<publisher::PublishTarget>,
    route: RouteKind,
}

impl ProvisioningEstimate {
    pub(crate) fn new(
        state: &AppState,
        targets: Vec<publisher::PublishTarget>,
        route: RouteKind,
    ) -> Self {
        Self {
            dispatcher: state.work_publisher.clone(),
            targets,
            route,
        }
    }

    /// The soonest estimate the transport now gives for any of the lanes,
    /// bounded by [`bounded_provisioning_retry_after_s`]. A lane without an
    /// estimate counts as the 60-second default, and so does an answer about
    /// no lane.
    pub(crate) fn retry_after(&self) -> HeaderValue {
        let seconds = self
            .dispatcher
            .as_deref()
            .and_then(|dispatcher| {
                self.targets
                    .iter()
                    .map(|target| {
                        dispatcher
                            .provisioning_retry_after(target)
                            .map_or(PROVISIONING_RETRY_AFTER_DEFAULT_S, |estimate| {
                                bounded_provisioning_retry_after_s(estimate, self.route)
                            })
                    })
                    .min()
            })
            .unwrap_or(PROVISIONING_RETRY_AFTER_DEFAULT_S);
        HeaderValue::from(seconds)
    }
}

fn add_provisioning_headers(resp: &mut Response, retry_after: HeaderValue) {
    resp.headers_mut()
        .insert(HeaderName::from_static("retry-after"), retry_after);
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-server-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
}

fn record_provisioning_response(surface: ProvisioningSurface, status: StatusCode) {
    let (surface_label, telemetry_surface) = match surface {
        ProvisioningSurface::Native => ("native", telemetry::ProvisioningSurface::Native),
        ProvisioningSurface::OpenAiCompat => ("openai", telemetry::ProvisioningSurface::OpenAi),
    };
    info!(
        surface = surface_label,
        http_status = status.as_u16(),
        "no queue worker available, returning provisioning response",
    );
    telemetry::record_provisioning_response(telemetry_surface, status.as_u16());
}

/// Record metrics for a failed publish attempt and, for backpressure, also
/// record pending demand so KEDA scales the saturated lane.
///
/// `backpressure` means a worker exists but its lane is saturated, so the
/// lane is exactly the one to scale up. Unlike the no-worker path (which
/// records demand upstream in `resolve_routing`), nothing else signals
/// demand for an already-provisioned-but-saturated lane — without this a
/// backpressure spike returns 503 but never triggers a scale-up, so KEDA
/// stays flat while the pool stays hot. See #1568.
///
/// Returns the `Retry-After` value the caller should surface (`None` for a
/// generic publish failure). The `no consumers` case is handled by the
/// caller — it needs a provisioning response / surface-specific retry.
///
/// A broker-side rejection at the stream's `max_messages` cap counts as
/// backpressure too. With `DiscardPolicy::New` (see `ensure_stream`) a full
/// work stream refuses the publish with JetStream's "maximum messages
/// exceeded" instead of silently dropping the oldest queued item, and that
/// rejection means the same thing as the gateway-local gate: the lane is
/// saturated and is exactly the one to scale up.
pub(crate) fn record_publish_failure(
    state: &AppState,
    physical_lane: &PhysicalLane,
    err_lower: &str,
) -> Option<&'static str> {
    if err_lower.contains("backpressure") || err_lower.contains("maximum messages exceeded") {
        telemetry::record_rejected_request(
            state.demand_tracker.as_ref(),
            physical_lane,
            "backpressure",
        );
        state.demand_tracker.record(physical_lane);
        Some(BACKPRESSURE_RETRY_AFTER)
    } else {
        None
    }
}

const DISPATCH_FAILURE_CLEANUP_TIMEOUT: Duration = Duration::from_secs(5);

struct DispatchHandoffGuard {
    demand_tracker: Arc<crate::state::demand_tracker::DemandTracker>,
    physical_lane: PhysicalLane,
    handoff: crate::state::demand_tracker::DispatchHandoff,
    finished: bool,
}

impl DispatchHandoffGuard {
    fn new(
        demand_tracker: Arc<crate::state::demand_tracker::DemandTracker>,
        physical_lane: PhysicalLane,
    ) -> Option<Self> {
        demand_tracker
            .begin_dispatch_handoff(&physical_lane)
            .map(|handoff| Self {
                demand_tracker,
                physical_lane,
                handoff,
                finished: false,
            })
    }

    fn finish(mut self, durable: bool) {
        self.demand_tracker
            .finish_dispatch_handoff(&self.physical_lane, self.handoff, durable);
        self.finished = true;
    }
}

impl Drop for DispatchHandoffGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.demand_tracker
                .finish_dispatch_handoff(&self.physical_lane, self.handoff, false);
        }
    }
}

/// Bridge one submitted request from transient exact-lane demand to the
/// transport's durable backlog without adding broker RTT to successful HTTP
/// responses.
///
/// Exactly one bounded task owns the ACK future(s). It records request-scoped
/// KEDA demand before it starts, clears only its own lease on success, retains
/// a 120-second failure marker on error/abort, and notifies the request driver
/// so a late rejection becomes a prompt typed transport failure instead of a
/// full result timeout. Failure cleanup is best-effort and separately bounded.
pub(crate) fn monitor_dispatch_durability(
    demand_tracker: Arc<crate::state::demand_tracker::DemandTracker>,
    physical_lane: PhysicalLane,
    durability: DispatchDurability,
    work_publisher: Arc<dyn WorkDispatcher>,
    request_id: String,
    kind: PendingDispatchKind,
) -> tokio::sync::oneshot::Receiver<Result<(), String>> {
    let handoff = DispatchHandoffGuard::new(Arc::clone(&demand_tracker), physical_lane.clone());
    let (completion_tx, completion_rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let result = durability.wait().await;
        if let Some(handoff) = handoff {
            handoff.finish(result.is_ok());
        }

        if let Err(error) = &result {
            telemetry::record_rejected_request(
                demand_tracker.as_ref(),
                &physical_lane,
                "publish_ack_failed",
            );
            warn!(
                request_id = %request_id,
                lane = %physical_lane,
                error = %error,
                "dispatch durability was not confirmed; retaining pending demand and aborting request"
            );
        }

        // Notify the inline request/stream driver first. Cleanup must never
        // delay the client-visible transport failure.
        let _ = completion_tx.send(result.clone());

        if result.is_err() {
            // Poll teardown and worker cancellation concurrently under
            // independent bounds. `abort_pending_dispatch` removes the local
            // collector before its first payload-store await, so a stalled
            // Core-NATS cancel can never keep stream state alive indefinitely.
            let (cleanup, cancel) = tokio::join!(
                tokio::time::timeout(
                    DISPATCH_FAILURE_CLEANUP_TIMEOUT,
                    work_publisher.abort_pending_dispatch(&request_id, kind),
                ),
                tokio::time::timeout(
                    DISPATCH_FAILURE_CLEANUP_TIMEOUT,
                    work_publisher.publish_cancel(&request_id),
                ),
            );
            if cleanup.is_err() {
                warn!(
                    request_id = %request_id,
                    timeout_ms = DISPATCH_FAILURE_CLEANUP_TIMEOUT.as_millis(),
                    "dispatch durability failure payload cleanup timed out; periodic cleanup will retry"
                );
            }
            if cancel.is_err() {
                warn!(
                    request_id = %request_id,
                    timeout_ms = DISPATCH_FAILURE_CLEANUP_TIMEOUT.as_millis(),
                    "dispatch durability failure cancel timed out"
                );
            }
        }
    });
    completion_rx
}

/// [`provisioning_response`], counted as a provisioning response for
/// `surface`.
fn build_provisioning_response_for_surface(
    requested_model: &str,
    estimate: ProvisioningEstimate,
    surface: ProvisioningSurface,
) -> Response {
    record_provisioning_response(surface, StatusCode::SERVICE_UNAVAILABLE);
    provisioning_response(requested_model, estimate, surface)
}

/// The `503 PROVISIONING` answer for the model the caller sent as
/// `requested_model`, with the `Retry-After` of `estimate`, which it carries.
/// Unlike [`build_provisioning_response_for_surface`], it does not count the
/// answer.
pub(crate) fn provisioning_response(
    requested_model: &str,
    estimate: ProvisioningEstimate,
    surface: ProvisioningSurface,
) -> Response {
    let message = provisioning_message(requested_model);
    let mut resp = match surface {
        ProvisioningSurface::Native => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "error": {
                    "code": err_code::PROVISIONING,
                    "message": message,
                }
            })),
        )
            .into_response(),
        ProvisioningSurface::OpenAiCompat => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json_openai_error(
                message,
                oai_type::SERVER_ERROR,
                None,
                oai_code::PROVISIONING,
            )),
        )
            .into_response(),
    };
    add_provisioning_headers(&mut resp, estimate.retry_after());
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-error-code"),
        HeaderValue::from_static(err_code::PROVISIONING),
    );
    resp.extensions_mut().insert(estimate);
    resp
}

/// The pool targets of the lanes a cold lookup records demand for.
fn cold_lane_targets(
    pool: &str,
    profiles: &[String],
    bundle: &str,
    model: &str,
) -> Vec<publisher::PublishTarget> {
    profiles
        .iter()
        .map(|profile| lane_wake_target(pool, profile, bundle, model))
        .collect()
}

fn pool_not_found_message(pool: &str) -> String {
    format!("Pool '{}' not found", pool)
}

fn build_pool_not_found_response_for_surface(pool: &str, surface: ProvisioningSurface) -> Response {
    let message = pool_not_found_message(pool);
    match surface {
        ProvisioningSurface::Native => (
            StatusCode::NOT_FOUND,
            Json(json_detail(err_code::POOL_NOT_FOUND, message)),
        )
            .into_response(),
        ProvisioningSurface::OpenAiCompat => (
            StatusCode::NOT_FOUND,
            Json(json_openai_error(
                message,
                oai_type::INVALID_REQUEST,
                Some("pool"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response(),
    }
}

fn provisioning_surface_for_endpoint(endpoint: &str) -> ProvisioningSurface {
    if endpoint_uses_openai_envelope(endpoint) {
        ProvisioningSurface::OpenAiCompat
    } else {
        ProvisioningSurface::Native
    }
}

/// `requested_model` is the model as the caller sent it. `dispatch_model` is
/// the route the lane serves.
#[allow(clippy::too_many_arguments)]
async fn capped_lane_admission_response(
    state: &AppState,
    admission_pool: &str,
    demand_pool: &str,
    machine_profile: &str,
    bundle: &str,
    requested_model: &str,
    dispatch_model: &str,
    provisioning_surface: ProvisioningSurface,
    route: RouteKind,
) -> Option<Response> {
    let admission = state
        .pool_manager
        .capped_lane_status(admission_pool, machine_profile, bundle)
        .await?;

    if admission.cap == 0 {
        let message = format!(
            "Pool '{}' admits zero workers for GPU type '{}' and bundle '{}'.",
            admission_pool, machine_profile, bundle
        );
        let mut m = Map::new();
        m.insert("pool".to_string(), json!(admission_pool));
        m.insert("gpu".to_string(), json!(machine_profile));
        m.insert("bundle".to_string(), json!(bundle));
        m.insert("cap".to_string(), json!(admission.cap));
        let mut resp = match provisioning_surface {
            ProvisioningSurface::Native => (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json_detail_merge(
                    err_code::POOL_CAPACITY_UNAVAILABLE,
                    message,
                    m,
                )),
            )
                .into_response(),
            ProvisioningSurface::OpenAiCompat => (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json_openai_error(
                    message,
                    oai_type::SERVER_ERROR,
                    None,
                    oai_code::TRANSPORT_FAILURE,
                )),
            )
                .into_response(),
        };
        resp.headers_mut().insert(
            HeaderName::from_static("x-sie-error-code"),
            HeaderValue::from_static(err_code::POOL_CAPACITY_UNAVAILABLE),
        );
        resp.headers_mut().insert(
            HeaderName::from_static("x-sie-version"),
            HeaderValue::from_static(GATEWAY_VERSION),
        );
        resp.headers_mut().insert(
            HeaderName::from_static("x-sie-server-version"),
            HeaderValue::from_static(GATEWAY_VERSION),
        );
        return Some(resp);
    }

    if admission.assigned_count == 0 {
        if let Some(lane) = state
            .demand_tracker
            .resolve_lane(demand_pool, machine_profile, bundle)
        {
            state.demand_tracker.record(&lane);
        }
        let estimate = ProvisioningEstimate::new(
            state,
            vec![lane_wake_target(
                demand_pool,
                machine_profile,
                bundle,
                dispatch_model,
            )],
            route,
        );
        return Some(build_provisioning_response_for_surface(
            requested_model,
            estimate,
            provisioning_surface,
        ));
    }

    None
}

async fn batch_publish_target(
    state: &AppState,
    pool: &str,
    admission_pool: &str,
    model: &str,
    machine_profile: &str,
    bundle: &str,
    bundle_config_hash: &str,
) -> Result<publisher::PublishTarget, ()> {
    let pool_target = publisher::PublishTarget::Pool {
        pool: pool.to_string(),
        machine_profile: machine_profile.to_string(),
        bundle: bundle.to_string(),
        model: model.to_string(),
    };
    let Some(admitted_worker_names) = state
        .pool_manager
        .admitted_worker_names_for_capped_lane(admission_pool, machine_profile, bundle)
        .await
    else {
        return Ok(pool_target);
    };
    if admitted_worker_names.is_empty() {
        return Err(());
    }

    let ring = state.registry.lazy_lane_ring_snapshot_for_admitted(
        model,
        pool,
        machine_profile,
        bundle,
        bundle_config_hash,
        &admitted_worker_names,
    );
    let seed = uuid::Uuid::now_v7().to_string();
    let key = crate::routing::key::RoutingKeyResolved {
        hash: Some(crate::routing::key::hash_bytes(&seed)),
        source: crate::routing::key::KeySource::RoutingKey,
        #[cfg(feature = "raw-routing-logs")]
        raw_for_debug: None,
    };
    let Some(worker_id) = crate::routing::pick_worker(&ring, &key) else {
        return Err(());
    };

    Ok(publisher::PublishTarget::Worker {
        pool: pool.to_string(),
        machine_profile: machine_profile.to_string(),
        bundle: bundle.to_string(),
        model: model.to_string(),
        worker_id: worker_id.to_string(),
    })
}

#[utoipa::path(
    post,
    path = "/v1/encode/{model}",
    tag = "inference",
    description = "Mixed-success batches return 200 with only successful items; the response carries no per-item error envelope. For per-item error visibility, send single-item batches.",
    params(
        ("model" = String, Path, description = "Model id; percent-encode slashes when using OpenAPI-generated clients"),
        ("X-SIE-MACHINE-PROFILE" = Option<String>, Header, description = "Preferred GPU or machine profile"),
        ("X-SIE-Pool" = Option<String>, Header, description = "Explicit pool routing override"),
        ("X-SIE-SDK-Version" = Option<String>, Header, description = "Client SDK version for skew warnings")
    ),
    request_body = crate::openapi::EncodeRequest,
    responses(
        (status = 200, description = "Encode response", body = crate::openapi::EncodeResponse),
        (status = 400, description = "Invalid request", body = crate::openapi::StandardApiError),
        (status = 401, description = "Missing or invalid bearer token", body = crate::openapi::StandardApiError),
        (status = 404, description = "Model not found", body = crate::openapi::StandardApiError),
        (status = 409, description = "Bundle override conflicts with model routing", body = crate::openapi::BundleConflictResponse),
        (status = 413, description = "Request body too large", body = crate::openapi::StandardApiError),
        (status = 500, description = "All batch items failed or gateway internal error", body = crate::openapi::InferenceInternalServerErrorResponse),
        (status = 502, description = "Terminal model load failure (MODEL_LOAD_FAILED)", body = crate::openapi::GatewayModelLoadFailedResponse),
        (status = 503, description = "Provisioning in progress, queue unavailable, GPU not configured, model loading, or capacity exhausted", body = crate::openapi::InferenceServiceUnavailableResponse),
        (status = 504, description = "Result channel closed", body = crate::openapi::StandardApiError)
    )
)]
pub async fn proxy_encode(state: State<Arc<AppState>>, req: Request) -> impl IntoResponse {
    proxy_request(state, req, "encode").await
}

#[utoipa::path(
    post,
    path = "/v1/score/{model}",
    tag = "inference",
    description = "Mixed-success batches return 200 with only successful items; the response carries no per-item error envelope. For per-item error visibility, send single-item batches.",
    params(
        ("model" = String, Path, description = "Model id; percent-encode slashes when using OpenAPI-generated clients"),
        ("X-SIE-MACHINE-PROFILE" = Option<String>, Header, description = "Preferred GPU or machine profile"),
        ("X-SIE-Pool" = Option<String>, Header, description = "Explicit pool routing override"),
        ("X-SIE-SDK-Version" = Option<String>, Header, description = "Client SDK version for skew warnings")
    ),
    request_body = crate::openapi::ScoreRequest,
    responses(
        (status = 200, description = "Score response", body = crate::openapi::ScoreResponse),
        (status = 400, description = "Invalid request", body = crate::openapi::StandardApiError),
        (status = 401, description = "Missing or invalid bearer token", body = crate::openapi::StandardApiError),
        (status = 404, description = "Model not found", body = crate::openapi::StandardApiError),
        (status = 409, description = "Bundle override conflicts with model routing", body = crate::openapi::BundleConflictResponse),
        (status = 413, description = "Request body too large", body = crate::openapi::StandardApiError),
        (status = 500, description = "All batch items failed or gateway internal error", body = crate::openapi::InferenceInternalServerErrorResponse),
        (status = 502, description = "Terminal model load failure (MODEL_LOAD_FAILED)", body = crate::openapi::GatewayModelLoadFailedResponse),
        (status = 503, description = "Provisioning in progress, queue unavailable, GPU not configured, model loading, or capacity exhausted", body = crate::openapi::InferenceServiceUnavailableResponse),
        (status = 504, description = "Result channel closed", body = crate::openapi::StandardApiError)
    )
)]
pub async fn proxy_score(state: State<Arc<AppState>>, req: Request) -> impl IntoResponse {
    proxy_request(state, req, "score").await
}

#[utoipa::path(
    post,
    path = "/v1/extract/{model}",
    tag = "inference",
    description = "Successful extract work results may carry an aligned per-item error alongside partial data. Transport-level mixed failures retain generic batch behavior: the 200 response includes only successful work results.",
    params(
        ("model" = String, Path, description = "Model id; percent-encode slashes when using OpenAPI-generated clients"),
        ("X-SIE-MACHINE-PROFILE" = Option<String>, Header, description = "Preferred GPU or machine profile"),
        ("X-SIE-Pool" = Option<String>, Header, description = "Explicit pool routing override"),
        ("X-SIE-SDK-Version" = Option<String>, Header, description = "Client SDK version for skew warnings")
    ),
    request_body = crate::openapi::ExtractRequest,
    responses(
        (status = 200, description = "Extract response", body = crate::openapi::ExtractResponse),
        (status = 400, description = "Invalid request", body = crate::openapi::StandardApiError),
        (status = 401, description = "Missing or invalid bearer token", body = crate::openapi::StandardApiError),
        (status = 404, description = "Model not found", body = crate::openapi::StandardApiError),
        (status = 409, description = "Bundle override conflicts with model routing", body = crate::openapi::BundleConflictResponse),
        (status = 413, description = "Request body too large", body = crate::openapi::StandardApiError),
        (status = 500, description = "All batch items failed or gateway internal error", body = crate::openapi::InferenceInternalServerErrorResponse),
        (status = 502, description = "Terminal model load failure (MODEL_LOAD_FAILED)", body = crate::openapi::GatewayModelLoadFailedResponse),
        (status = 503, description = "Provisioning in progress, queue unavailable, GPU not configured, model loading, or capacity exhausted", body = crate::openapi::InferenceServiceUnavailableResponse),
        (status = 504, description = "Result channel closed", body = crate::openapi::StandardApiError)
    )
)]
pub async fn proxy_extract(state: State<Arc<AppState>>, req: Request) -> impl IntoResponse {
    proxy_request(state, req, "extract").await
}

#[utoipa::path(
    post,
    path = "/v1/generate/{model}",
    tag = "inference",
    description = "SIE-native text generation. Omit ``stream`` or set it to false for a blocking \
                   JSON response; set ``stream: true`` for Server-Sent Events terminated by \
                   ``data: [DONE]``. The model path parameter must use the SIE-safe ID \
                   (e.g. ``Qwen__Qwen3-4B-Instruct``); HF-style slashes are rejected with 400.",
    request_body = crate::openapi::GenerateRequest,
    params(
        ("model" = String, Path, description = "SIE-safe model id (double-underscore separator)"),
        ("X-SIE-MACHINE-PROFILE" = Option<String>, Header, description = "Preferred GPU or machine profile"),
        ("X-SIE-Pool" = Option<String>, Header, description = "Explicit pool routing override"),
        ("X-SIE-SDK-Version" = Option<String>, Header, description = "Client SDK version for skew warnings")
    ),
    responses(
        (status = 200, description = "Generated text as blocking JSON or SIE-native SSE events", body = crate::openapi::GenerateResponse),
        (status = 400, description = "Invalid request", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 404, description = "Model not found", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 413, description = "Request body too large", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 500, description = "Worker emitted malformed response", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 502, description = "Terminal model load failure (MODEL_LOAD_FAILED)", body = crate::openapi::GatewayModelLoadFailedResponse),
        (status = 503, description = "Provisioning in progress, queue unavailable, or model loading", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 504, description = "Generation timeout", body = crate::openapi::OpenAIErrorEnvelope),
    )
)]
pub async fn proxy_generate(state: State<Arc<AppState>>, req: Request) -> impl IntoResponse {
    // Reject HF-style slashes explicitly with a helpful error. The wildcard
    // route ``/v1/generate/{*model}`` happily accepts ``Qwen/Qwen3-4B-Instruct``
    // — but the resolution registry keys on the SIE-safe ID, so we surface a
    // 400 with the rewrite suggestion rather than a confusing 404.
    let path = req.uri().path();
    let raw_model = path.strip_prefix("/v1/generate/").unwrap_or("");
    let decoded = match decode_model_path(raw_model) {
        Ok(model) => model,
        Err(message) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    message,
                    oai_type::INVALID_REQUEST,
                    Some("model"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response();
        }
    };
    if decoded.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                "model path is empty".to_string(),
                oai_type::INVALID_REQUEST,
                Some("model"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response();
    }
    if decoded.contains('/') {
        let sie_safe = decoded.replace('/', "__");
        return (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                format!(
                    "model path '{decoded}' uses HuggingFace-style slashes; \
                     use the SIE-safe ID '{sie_safe}' instead \
                     (double-underscore separator)"
                ),
                oai_type::INVALID_REQUEST,
                Some("model"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response();
    }
    proxy_request(state, req, "generate").await
}

/// The one native-surface `MODEL_NOT_FOUND` body.
///
/// Three native call sites answer "this model is not here": the #1841
/// visibility gate, the populated-registry unknown-model arm of
/// [`resolve_bundle_for_request`], and the #3441 pre-governed ordering check in
/// [`resolve_routing`]. They must stay **byte-identical** — the no-oracle
/// property (#2542) is that a hidden model, an absent model, and a model whose
/// governed route was never compiled are one indistinguishable response — so
/// they render through this one function instead of three copies that can drift.
///
/// `requested` is always the CALLER's string, never a resolved/governed id: a
/// resolved id can be an alias target in another org's reserved namespace.
///
/// `hint` comes from [`not_found_hint`] for the same `requested` string at
/// every call site, so it depends only on what the caller sent, the operator's
/// retired-model map, and what the caller may list, and the three responses
/// stay identical.
///
/// Both envelopes carry the "Did you mean" ids as `suggestions` beside the
/// message (see [`unknown_model_extra`]); the field is absent when there are
/// none.
fn unknown_model_response(endpoint: &str, requested: &str, hint: &NotFoundHint) -> Response {
    let body = if endpoint_uses_openai_envelope(endpoint) {
        unknown_model_openai_body(requested, hint)
    } else {
        json_detail_merge(
            err_code::MODEL_NOT_FOUND,
            unknown_model_message(requested, hint),
            unknown_model_extra(hint),
        )
    };
    (StatusCode::NOT_FOUND, Json(body)).into_response()
}

/// The OpenAI-envelope `MODEL_NOT_FOUND` body for `requested`, shared by
/// [`unknown_model_response`] and the body-model routes in
/// [`resolve_model_and_bundle`] so every OpenAI-shaped 404 stays identical.
fn unknown_model_openai_body(requested: &str, hint: &NotFoundHint) -> Value {
    let mut body = json_openai_error(
        unknown_model_message(requested, hint),
        oai_type::MODEL_NOT_FOUND,
        Some("model"),
        oai_code::MODEL_NOT_FOUND,
    );
    if let Some(error) = body.get_mut("error").and_then(Value::as_object_mut) {
        error.extend(unknown_model_extra(hint));
    }
    body
}

/// Is this id absent from a registry that has models?
///
/// The exact condition the populated-registry 404 arm below fires on, named so
/// the #3441 ordering check in [`resolve_routing`] can ask the same question
/// ahead of governed lookup without restating it. An EMPTY registry is
/// deliberately not "absent": that is the pre-bootstrap deployment path, which
/// falls back to the caller's bundle override rather than 404ing.
fn absent_from_populated_registry(registry: &ModelRegistry, model_name: &str) -> bool {
    !registry.model_exists(model_name) && registry.has_any_models()
}

/// Resolve a request's model id to its serving bundle.
///
/// Extracted from `proxy_request` (#1543) so the model→bundle decision is one
/// testable unit instead of being inlined in the 2000-line handler. Behaviour
/// is identical to the block it replaces: on any failure it returns the exact
/// caller-facing error `Response` (boxed to keep the `Result` small) that the
/// inline code produced — model-not-found 404, bundle-routing-conflict 409, or
/// the unknown-model 404 when the registry is populated. With an empty registry
/// it falls back to the caller's bundle override (or `"default"`).
///
/// `requested` is the string the CALLER sent; `model_name` is what it resolved
/// to. The unknown-model 404 echoes `requested`, never `model_name` (#2542): a
/// resolved id can be a registry alias's target, and a 404 that names it hands
/// every caller a read of the alias table — including targets in another org's
/// reserved namespace. It also makes this 404 byte-identical to the #1841
/// cross-org one, which is the whole point of answering "not found" there.
///
/// `hint` supplies the retired note or the "Did you mean" ids for that 404. It
/// is called with `requested` and only when the 404 is built.
fn resolve_bundle_for_request(
    registry: &ModelRegistry,
    model_name: &str,
    requested: &str,
    bundle_override: &str,
    engine_pin: Option<&str>,
    endpoint: &str,
    hint: &dyn Fn(&str) -> NotFoundHint,
) -> Result<String, Box<Response>> {
    let bundle_override_ref = if bundle_override.is_empty() {
        None
    } else {
        Some(bundle_override)
    };
    let bundle = if registry.model_exists(model_name) {
        match registry.resolve_bundle_with_engine(model_name, bundle_override_ref, engine_pin) {
            Ok(b) => b,
            Err(ResolveError::ModelNotFound(e)) => {
                return Err(Box::new(endpoint_error_response(
                    endpoint,
                    StatusCode::NOT_FOUND,
                    err_code::MODEL_NOT_FOUND,
                    oai_type::MODEL_NOT_FOUND,
                    oai_code::MODEL_NOT_FOUND,
                    Some("model"),
                    e.to_string(),
                )));
            }
            Err(ResolveError::BundleConflict(e)) => {
                // Bundle conflict is non-OpenAI shaped; keep legacy envelope
                // even for generate so the extra ``compatible_bundles`` array
                // stays accessible to existing clients.
                let mut m = Map::new();
                m.insert(
                    "compatible_bundles".to_string(),
                    json!(e.compatible_bundles),
                );
                return Err(Box::new(
                    (
                        StatusCode::CONFLICT,
                        Json(json_detail_merge(
                            err_code::BUNDLE_ROUTING_CONFLICT,
                            e.to_string(),
                            m,
                        )),
                    )
                        .into_response(),
                ));
            }
        }
    } else if registry.has_any_models() {
        return Err(Box::new(unknown_model_response(
            endpoint,
            requested,
            &hint(requested),
        )));
    } else if bundle_override.is_empty() {
        "default".to_string()
    } else {
        bundle_override.to_string()
    };
    Ok(bundle)
}

/// Normalized machine-profile + pool routing resolved from the request
/// headers. Shared by the primitive (`resolve_routing`) and generation
/// (`resolve_generation_route`) paths so the header parse → pool validate →
/// model-pool default → machine-profile resolution lives in one place.
struct ProfilePoolRoute {
    gpu: String,
    pool_name: String,
    gpu_configured: bool,
}

/// Failure modes of [`resolve_profile_and_pool`].
///
/// Error *rendering* stays with each caller so the native
/// (`endpoint_error_response`) and OpenAI (`json_openai_error`) surfaces keep
/// their exact status / code / param wire shape; this enum only carries the
/// labels both callers need for the rejection metric.
enum ProfilePoolError {
    /// A caller-supplied routing header is not valid UTF-8.
    InvalidHeader { header: &'static str },
    /// Caller-supplied pool failed the strict `[A-Za-z0-9_-]` allowlist.
    InvalidPool,
    /// Model is assigned to a different pool than the request targeted.
    PoolMismatch { message: String },
}

/// Parse only caller-supplied profile/pool overrides.
///
/// Deployment-governed generation uses this raw override view to validate a
/// caller pin against the exact compiled route. Registry-driven routing calls
/// [`resolve_profile_and_pool`] below, which additionally applies the model's
/// default pool. Keeping those steps separate prevents an absent header from
/// being mistaken for an explicit request that conflicts with desired state.
fn parse_profile_and_pool_overrides(
    state: &AppState,
    headers: &HeaderMap,
) -> Result<ProfilePoolRoute, ProfilePoolError> {
    let mut gpu = match headers.get("x-sie-machine-profile") {
        Some(value) => {
            value
                .to_str()
                .map(str::to_owned)
                .map_err(|_| ProfilePoolError::InvalidHeader {
                    header: "X-SIE-MACHINE-PROFILE",
                })?
        }
        None => String::new(),
    };
    let mut pool_name = match headers.get("x-sie-pool") {
        Some(value) => {
            value
                .to_str()
                .map(str::to_owned)
                .map_err(|_| ProfilePoolError::InvalidHeader {
                    header: "X-SIE-Pool",
                })?
        }
        None => String::new(),
    };

    // Parse pool from GPU param (e.g., "eval-l4/l4").
    if let Some((inline_pool, inline_gpu)) = gpu
        .split_once('/')
        .map(|(pool, profile)| (pool.to_string(), profile.to_string()))
    {
        if inline_pool.is_empty() || inline_gpu.is_empty() {
            return Err(ProfilePoolError::InvalidPool);
        }
        if !pool_name.is_empty() && !pool_name.eq_ignore_ascii_case(&inline_pool) {
            return Err(ProfilePoolError::PoolMismatch {
                message: format!(
                    "X-SIE-Pool '{}' conflicts with pool '{}' in X-SIE-MACHINE-PROFILE",
                    pool_name, inline_pool
                ),
            });
        }
        pool_name = inline_pool;
        gpu = inline_gpu;
    }

    if !pool_name.is_empty() && !is_valid_pool_name(&pool_name) {
        return Err(ProfilePoolError::InvalidPool);
    }
    if !pool_name.is_empty() {
        pool_name = normalize_pool_name(&pool_name);
    }

    if !gpu.is_empty() {
        gpu = resolve_machine_profile(&gpu, &state.config.gpu_profile_map);
    }

    let gpu_configured = gpu.is_empty()
        || state
            .config
            .configured_gpus
            .iter()
            .any(|configured| configured.eq_ignore_ascii_case(&gpu));

    Ok(ProfilePoolRoute {
        gpu,
        pool_name,
        gpu_configured,
    })
}

/// The 503 a native route answers for a machine profile this cluster does
/// not configure.
fn gpu_not_configured_response(state: &AppState, gpu: &str) -> Response {
    let mut m = Map::new();
    m.insert("gpu".to_string(), json!(gpu));
    m.insert(
        "configured_gpu_types".to_string(),
        json!(&state.config.configured_gpus),
    );
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json_detail_merge(
            err_code::GPU_NOT_CONFIGURED,
            format!("GPU type '{gpu}' is not configured in this cluster."),
            m,
        )),
    )
        .into_response()
}

/// The 400 `endpoint` answers for an `X-SIE-Engine` that is not valid UTF-8 or
/// names no known engine.
fn engine_pin_refusal(headers: &HeaderMap, endpoint: &str) -> Option<Response> {
    let message = match parse_engine_pin(headers) {
        EnginePinParse::None | EnginePinParse::Some(_) => return None,
        EnginePinParse::Unknown(raw) => format!(
            "X-SIE-Engine value {:?} is not in {:?}",
            raw,
            crate::types::bundle::KNOWN_ENGINES
        ),
        EnginePinParse::InvalidUtf8 => {
            "X-SIE-Engine header must be valid UTF-8 (got non-printable bytes)".to_string()
        }
    };
    // Through endpoint_error_response, so `generate` gets the OpenAI shape
    // instead of the native `detail` one (#1567).
    Some(endpoint_error_response(
        endpoint,
        StatusCode::BAD_REQUEST,
        err_code::INVALID_REQUEST,
        oai_type::INVALID_REQUEST,
        oai_code::INVALID_REQUEST,
        None,
        message,
    ))
}

/// The routing refusal a native `endpoint` request for `model` gets before it
/// is dispatched: the same resolver (engine pin, profile and pool headers,
/// model pool, bundle), then an unconfigured profile and an unknown pool, for
/// a route that answers without dispatching.
pub(crate) async fn routing_refusal(
    state: &AppState,
    headers: &HeaderMap,
    ext: &Extensions,
    model: &str,
    endpoint: &str,
) -> Option<Response> {
    let uri = compatibility_model_uri(endpoint, model).ok()?;
    let routing = match resolve_routing(state, headers, ext, uri.path(), endpoint, None).await {
        Ok(routing) => routing,
        Err(response) => return Some(*response),
    };
    if !routing.gpu_configured {
        return Some(gpu_not_configured_response(state, &routing.gpu));
    }
    if queue_pool_for_request(Some(&state.pool_manager), &routing.pool_name)
        .await
        .is_none()
    {
        return Some(build_pool_not_found_response_for_surface(
            &normalize_pool_name(&routing.pool_name),
            provisioning_surface_for_endpoint(endpoint),
        ));
    }
    None
}

/// Resolve the machine-profile + pool routing carried by the request headers.
///
/// Parses `X-SIE-MACHINE-PROFILE` (optionally a combined
/// `pool/machine-profile`) and `X-SIE-Pool`, validates the pool against the
/// strict allowlist BEFORE it can flow into the JetStream work subject
/// `sie.work.{pool}.{machine_profile}.{bundle}.{model}` (an out-of-charset pool
/// would re-tokenise the subject — subject injection — and silently mis-route,
/// so reject rather than mangle), applies the model's default pool, resolves a
/// bare GPU to its spot variant, and reports whether the GPU is configured.
///
/// Pure resolution: it records no metrics and builds no response bodies, so
/// each caller keeps its own rejection metric and error envelope. Behaviour
/// mirrors the inline block it replaced in both callers exactly.
async fn resolve_profile_and_pool(
    state: &AppState,
    headers: &HeaderMap,
    model_name: &str,
) -> Result<ProfilePoolRoute, ProfilePoolError> {
    let ProfilePoolRoute {
        gpu,
        mut pool_name,
        gpu_configured,
    } = parse_profile_and_pool_overrides(state, headers)?;

    let model_pool = state.model_registry.get_model_pool_name(model_name);
    if let Err(message) = apply_model_pool_default(
        &mut pool_name,
        model_pool.as_deref(),
        Some(&state.pool_manager),
    )
    .await
    {
        return Err(ProfilePoolError::PoolMismatch { message });
    }

    Ok(ProfilePoolRoute {
        gpu,
        pool_name,
        gpu_configured,
    })
}

fn governed_generation_route_failure(
    customer_model: &str,
    intent: GenerationRequestIntent,
    detail: &str,
) -> Response {
    error!(
        customer_model,
        intent = ?intent,
        detail,
        "deployment-governed generation route is unavailable"
    );
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json_openai_error(
            "Generation route is unavailable for this deployment".to_string(),
            oai_type::SERVER_ERROR,
            None,
            oai_code::TRANSPORT_FAILURE,
        )),
    )
        .into_response()
}

/// Resolve the optional deployment-owned generation route.
///
/// `None` means the OSS composition installed no policy. Once a policy is
/// present, every model/intent pair must resolve and the returned route must be
/// self-consistent; any miss or drift fails closed instead of falling back to
/// registry insertion order or a sibling GPU lane.
#[allow(clippy::result_large_err)]
fn governed_generation_route(
    state: &AppState,
    customer_model: &str,
    dispatch_model: &str,
    intent: GenerationRequestIntent,
) -> Result<Option<GovernedGenerationRoute>, Response> {
    let Some(policy) = state
        .model_access_policy
        .as_deref()
        .and_then(ModelAccessPolicy::generation_route_policy)
    else {
        return Ok(None);
    };
    let Some(route) = policy.resolve(customer_model, intent) else {
        return Err(governed_generation_route_failure(
            customer_model,
            intent,
            "missing model/intent mapping",
        ));
    };
    if route.model != dispatch_model {
        return Err(governed_generation_route_failure(
            customer_model,
            intent,
            "compiled physical model disagrees with registry intent rewrite",
        ));
    }
    checked_governed_route(state, customer_model, intent, route).map(Some)
}

/// The governed route a bridged generation request dispatches on: the
/// deployment's remote route, which must still agree with the admitted plan.
#[allow(clippy::result_large_err)]
fn governed_bridge_route(
    state: &AppState,
    ext: &axum::http::Extensions,
    customer_model: &str,
    intent: GenerationRequestIntent,
    plan: &crate::state::model_registry::RemoteFallbackPlan,
) -> Result<Option<GovernedGenerationRoute>, Response> {
    if generation_route_policy(state).is_none() {
        return Ok(None);
    }
    let Some(route) = governed_remote_route(state, ext, customer_model, intent) else {
        return Err(governed_generation_route_failure(
            customer_model,
            intent,
            "missing remote route for model/intent",
        ));
    };
    if !remote_route_agrees(&route, plan) {
        return Err(governed_generation_route_failure(
            customer_model,
            intent,
            "remote route disagrees with the admitted bridge",
        ));
    }
    checked_governed_route(state, customer_model, intent, route).map(Some)
}

#[allow(clippy::result_large_err)]
fn checked_governed_route(
    state: &AppState,
    customer_model: &str,
    intent: GenerationRequestIntent,
    route: GovernedGenerationRoute,
) -> Result<GovernedGenerationRoute, Response> {
    if route.bundle.trim().is_empty()
        || route.pool.trim().is_empty()
        || route.machine_profile.trim().is_empty()
    {
        return Err(governed_generation_route_failure(
            customer_model,
            intent,
            "route contains an empty physical coordinate",
        ));
    }
    if !state
        .config
        .configured_gpus
        .iter()
        .any(|configured| configured.eq_ignore_ascii_case(&route.machine_profile))
    {
        return Err(governed_generation_route_failure(
            customer_model,
            intent,
            "route machine profile is absent from the configured GPU catalog",
        ));
    }
    Ok(route)
}

/// Validate caller overrides against one exact deployment-owned route.
///
/// An omitted header adopts the governed coordinate. An explicit, conflicting
/// header is a client error; it never causes a registry search that could pick
/// a sibling lane for the same model.
#[allow(clippy::result_large_err)]
fn governed_profile_and_pool(
    state: &AppState,
    headers: &HeaderMap,
    route: &GovernedGenerationRoute,
) -> Result<ProfilePoolRoute, Response> {
    let overrides = match parse_profile_and_pool_overrides(state, headers) {
        Ok(overrides) => overrides,
        Err(ProfilePoolError::InvalidHeader { header }) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    format!("{header} header must be valid UTF-8"),
                    oai_type::INVALID_REQUEST,
                    Some(header),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
        Err(ProfilePoolError::InvalidPool) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "Invalid pool name: only [A-Za-z0-9_-] are allowed (max 128 chars)".to_string(),
                    oai_type::INVALID_REQUEST,
                    Some("X-SIE-Pool"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
        Err(ProfilePoolError::PoolMismatch { message }) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    message,
                    oai_type::INVALID_REQUEST,
                    Some("X-SIE-Pool"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
    };

    if !overrides.pool_name.is_empty() && !overrides.pool_name.eq_ignore_ascii_case(&route.pool) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                format!(
                    "X-SIE-Pool '{}' conflicts with the deployment route for this model",
                    overrides.pool_name
                ),
                oai_type::INVALID_REQUEST,
                Some("X-SIE-Pool"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response());
    }
    if !overrides.gpu.is_empty() && !overrides.gpu.eq_ignore_ascii_case(&route.machine_profile) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                format!(
                    "X-SIE-MACHINE-PROFILE '{}' conflicts with the deployment route for this model",
                    overrides.gpu
                ),
                oai_type::INVALID_REQUEST,
                Some("X-SIE-MACHINE-PROFILE"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response());
    }

    Ok(ProfilePoolRoute {
        gpu: route.machine_profile.clone(),
        pool_name: route.pool.clone(),
        gpu_configured: true,
    })
}

/// Keep caller profile intent before options normalization removes `default`.
#[derive(Clone)]
struct ExplicitProfileSelector;

fn native_request_has_profile_selector(body: &[u8], msgpack: bool) -> bool {
    if msgpack {
        rmp_serde::from_slice::<rmpv::Value>(body)
            .ok()
            .and_then(|value| {
                let map = value.as_map()?;
                let nested = rmpv_map_get(map, "params")
                    .and_then(rmpv::Value::as_map)
                    .and_then(|params| rmpv_map_get(params, "options"));
                Some(
                    [rmpv_map_get(map, "options"), nested]
                        .into_iter()
                        .flatten()
                        .filter_map(rmpv::Value::as_map)
                        .any(|options| rmpv_map_get(options, "profile").is_some()),
                )
            })
            .unwrap_or(false)
    } else {
        serde_json::from_slice::<serde_json::Value>(body)
            .ok()
            .is_some_and(|value| {
                [
                    value.get("options"),
                    value.get("params").and_then(|params| params.get("options")),
                ]
                .into_iter()
                .flatten()
                .any(|options| options.get("profile").is_some())
            })
    }
}

/// A gateway-owned bridge selector; callers cannot create request extensions.
#[derive(Clone)]
struct RemoteFallbackOverride(crate::state::model_registry::RemoteFallbackPlan);

/// A request's latest numerical admission decision. A threshold route and a
/// later fallback trigger can both decide for one request, which counts once,
/// with the decision that applied.
#[derive(Clone, Default)]
struct NumericalDecision(Arc<std::sync::Mutex<Option<NumericalDecisionRecord>>>);

struct NumericalDecisionRecord {
    model: String,
    operation: String,
    refusal: Option<crate::state::worker_registry::NumericalRefusal>,
}

impl NumericalDecision {
    fn install(req: &mut Request) -> Self {
        if let Some(existing) = req.extensions().get::<Self>() {
            return existing.clone();
        }
        let decision = Self::default();
        req.extensions_mut().insert(decision.clone());
        decision
    }

    fn note(
        ext: &axum::http::Extensions,
        model: &str,
        operation: &str,
        refusal: Option<crate::state::worker_registry::NumericalRefusal>,
    ) {
        let Some(decision) = ext.get::<Self>() else {
            crate::observability::metrics::record_numerical_admission(model, operation, refusal);
            return;
        };
        *decision
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(NumericalDecisionRecord {
            model: model.to_string(),
            operation: operation.to_string(),
            refusal,
        });
    }

    fn record(&self) {
        let latest = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(latest) = latest {
            crate::observability::metrics::record_numerical_admission(
                &latest.model,
                &latest.operation,
                latest.refusal,
            );
        }
    }
}

/// The trigger a bridged remote attempt carries to its worker. A remote route
/// with no held local refusal, such as a low-demand threshold route, has none.
fn bridged_fallback_reason(ext: &axum::http::Extensions) -> Option<FallbackTrigger> {
    ext.get::<RemoteFallbackOverride>()?;
    ext.get::<FallbackAttempt>()?.trigger()
}

/// The routing decision for a request: canonical model name, serving bundle,
/// and engine. Produced by [`resolve_routing`].
struct RoutingResult {
    caller_selected_route: bool,
    /// The model as the caller sent it, before alias, case or `__` resolution.
    requested_model: String,
    model_name: String,
    dispatch_model: String,
    bundle: String,
    engine: String,
    gpu: String,
    pool_name: String,
    gpu_configured: bool,
    /// The resolution `model_name` comes from, when its alias pins a LoRA.
    alias_lora: Option<ResolvedModelSpec>,
}

/// Resolve a request into its routing decision (model → bundle → engine).
///
/// Extracted from `proxy_request` (#1543) so the routing decision is one unit,
/// composed of the already-tested `decode_model_path` / `resolve_model_spec_with_aliases`
/// / `parse_engine_pin` / [`resolve_bundle_for_request`] helpers. Behaviour is
/// identical to the inline block it replaces: on any failure it returns the
/// exact caller-facing error `Response` (boxed) the handler produced.
async fn resolve_routing(
    state: &AppState,
    headers: &HeaderMap,
    ext: &axum::http::Extensions,
    path: &str,
    endpoint: &str,
    generation_intent: Option<GenerationRequestIntent>,
) -> Result<RoutingResult, Box<Response>> {
    // Extract model from path: /v1/{endpoint}/{model...}
    let prefix = format!("/v1/{}/", endpoint);
    let raw_model = path.strip_prefix(&prefix).unwrap_or("");
    let model = match decode_model_path(raw_model) {
        Ok(model) => model,
        Err(message) => {
            return Err(Box::new(endpoint_error_response(
                endpoint,
                StatusCode::BAD_REQUEST,
                err_code::INVALID_REQUEST,
                oai_type::INVALID_REQUEST,
                oai_code::INVALID_REQUEST,
                Some("model"),
                message,
            )));
        }
    };

    if model.is_empty() {
        return Err(Box::new(endpoint_error_response(
            endpoint,
            StatusCode::BAD_REQUEST,
            err_code::INVALID_REQUEST,
            oai_type::INVALID_REQUEST,
            oai_code::INVALID_REQUEST,
            Some("model"),
            "model is required",
        )));
    }

    // Parse model spec: [bundle:/]org/model, expanding a job/friendly alias
    // whose target may carry a precision/profile bundle (see
    // resolve_model_spec_with_aliases).
    let resolved = resolve_model_spec_with_aliases(&state.model_aliases(), &model, |m| {
        state.model_registry.resolve_canonical_model_name(m)
    });
    let alias_lora = resolved.lora.is_some().then(|| resolved.clone());
    let ResolvedModelSpec {
        bundle: bundle_override,
        model: model_name,
        ..
    } = resolved;
    // A remote profile does not serve the LoRA, so such an alias is never bridged.
    let caller_selected_route =
        !bundle_override.is_empty() || model_name.contains(':') || alias_lora.is_some();
    // #1841 org-scoped visibility: a custom model hidden from this caller is
    // treated as ABSENT — the identical MODEL_NOT_FOUND 404 the dispatcher emits
    // for an unknown model — so there is no cross-org existence oracle. Decided on
    // the RESOLVED id (alias/`__`/case already folded), so the gate can never
    // diverge from the dispatcher. No-op in OSS self-host (policy is None).
    //
    // The body echoes the CALLER's string and uses the unknown-model template
    // verbatim (#2542). Rendering `model_name` here was a naming oracle: an
    // operator alias whose target sits in another org's reserved namespace made
    // `POST /v1/encode/<alias>` answer with that org's custom-model id, to a
    // caller who owns nothing. It also gave the refusal its own wording, which
    // by itself distinguished "hidden from you" from "does not exist" — the one
    // thing this 404 exists to prevent.
    if state
        .model_access_policy
        .as_ref()
        .is_some_and(|p| !p.visible(&model_name, ext))
    {
        return Err(Box::new(unknown_model_response(
            endpoint,
            &model,
            &not_found_hint(state, ext, &model),
        )));
    }
    // #2542 deployment serving policy on the RESOLVED id: the authoritative
    // "we do not serve this model here" verdict (the managed service's §6.5
    // licence exclusion). It runs HERE, not only at the edge, because an edge
    // gate compares the caller's raw string and a registry ALIAS can point that
    // string at a refused model — post-resolution is the only place the refusal
    // sees what will actually dispatch. Ordered after the visibility gate so the
    // no-oracle 404 still wins, and before the sealed branch so a refused model
    // cannot reach a lane. The policy owns the whole response (status, code,
    // envelope). No-op in OSS self-host (policy is None / default `None`).
    if let Some(refusal) = state
        .model_access_policy
        .as_ref()
        .and_then(|p| p.serving_refusal(&model_name, ext))
    {
        return Err(Box::new(refusal));
    }
    // #1841 bundle-less sealed dispatch: an org-registered custom model is served
    // from its own sealed sandbox, not a catalog bundle, so there is no bundle to
    // resolve — the normal path below would dead-end at MODEL_NOT_FOUND. The
    // visibility gate above already proved this caller OWNS the id, so the policy's
    // `sealed_route` decides purely on id shape; we return the synthetic sealed lane
    // tuple and SKIP bundle + profile resolution. `engine == "sealed"` is the sole
    // discriminator the dispatcher co-process routes on. A client can never reach
    // this via the `X-SIE-Engine` pin below — `"sealed"` is server-derived only and
    // is not in `KNOWN_ENGINES`. No-op in OSS self-host (policy is None).
    if let Some(route) = state
        .model_access_policy
        .as_ref()
        .and_then(|p| p.sealed_route(&model_name, ext))
    {
        debug_assert_eq!(route.engine, "sealed");
        return Ok(RoutingResult {
            caller_selected_route,
            requested_model: model,
            dispatch_model: model_name.clone(),
            model_name,
            bundle: route.bundle,
            engine: route.engine,
            gpu: route.machine_profile,
            pool_name: route.pool,
            gpu_configured: true,
            alias_lora,
        });
    }
    if let Some(RemoteFallbackOverride(plan)) = ext.get::<RemoteFallbackOverride>() {
        let governed = match generation_intent {
            Some(intent) => {
                governed_bridge_route(state, ext, &model_name, intent, plan).map_err(Box::new)?
            }
            None => None,
        };
        return Ok(RoutingResult {
            caller_selected_route,
            requested_model: model,
            model_name,
            dispatch_model: plan.model.clone(),
            bundle: plan.bundle.clone(),
            engine: plan.engine.clone(),
            gpu: governed.map_or_else(String::new, |route| route.machine_profile),
            pool_name: plan.pool.clone(),
            gpu_configured: true,
            // The bridge was planned for an alias without a LoRA; one that
            // gained a LoRA since does not apply to it.
            alias_lora: None,
        });
    }
    if alias_lora
        .as_ref()
        .is_some_and(|resolved| !alias_lora_is_declared(state, resolved))
    {
        return Err(Box::new(unknown_model_response(
            endpoint,
            &model,
            &not_found_hint(state, ext, &model),
        )));
    }
    // Hidden operator/debug header: normal clients should select explicit
    // model profile variants (for example ``model:candle``) or compatible
    // bundle overrides. Lowercase normalisation + UTF-8 validation lives in
    // ``parse_engine_pin`` (unit-tested below).
    let engine_pin = match parse_engine_pin(headers) {
        EnginePinParse::None => None,
        EnginePinParse::Some(eng) => Some(eng),
        EnginePinParse::Unknown(_) | EnginePinParse::InvalidUtf8 => {
            if let Some(refusal) = engine_pin_refusal(headers, endpoint) {
                return Err(Box::new(refusal));
            }
            None
        }
    };

    let mut dispatch_model = model_name.clone();
    if generation_intent == Some(GenerationRequestIntent::Grammar) {
        if let Err(unavailable) =
            route_grammar_to_profile(&state.model_registry, &mut dispatch_model)
        {
            return Err(Box::new(endpoint_error_response(
                endpoint,
                StatusCode::BAD_REQUEST,
                err_code::INVALID_REQUEST,
                oai_type::INVALID_REQUEST,
                oai_code::UNSUPPORTED_FIELD,
                Some("grammar"),
                unavailable.message(&model),
            )));
        }
    }
    // #3441 ordering: a model this data plane does not have is answered by the
    // populated-registry `MODEL_NOT_FOUND` 404 BEFORE the governed lookup runs.
    //
    // Governed lookup is keyed on `(customer_model, intent)`, so an unknown id is
    // simply a policy miss, and a miss fails closed as a 503 — the correct verdict
    // for *deployment drift* (a catalog model whose route was not compiled), but
    // the wrong one for a model that does not resolve here at all. §7.5 of the
    // managed-service design separates the two: unresolvable → terminal 404,
    // routable-but-broken → retryable 503. Without this check a typo'd or retired
    // model id (prod-US, 2026-08-14: `Qwen__Qwen3-4B-Instruct-2507`) told the
    // caller to retry forever against a model that will never exist.
    //
    // Only the native generate path needs it: the OpenAI body-model routes reach
    // `resolve_model_and_bundle`'s identical 404 before `resolve_generation_route`
    // performs the same governed lookup. Scoped to `generation_intent` because
    // governed lookup is the only step that can precede the 404 — for every other
    // native endpoint `resolve_bundle_for_request` below is still the first
    // verdict, and reordering it there would change nothing.
    //
    // Sealed custom models (#1841) already returned above; they are legitimately
    // absent from the catalog registry and must not be caught here.
    if generation_intent.is_some()
        && absent_from_populated_registry(&state.model_registry, &model_name)
    {
        return Err(Box::new(unknown_model_response(
            endpoint,
            &model,
            &not_found_hint(state, ext, &model),
        )));
    }
    // A model that does not declare `generate` has no governed route either, and
    // that miss fails closed as a retryable 503. Refuse the operation first, so
    // the caller is not told to retry something the model never serves. A model
    // that declares `generate` but has no compiled route keeps the 503.
    if generation_intent.is_some() {
        if let Some(response) =
            unsupported_operation_response(state, endpoint, "generate", &model_name, &model_name)
        {
            return Err(Box::new(response));
        }
    }
    let governed_route = if let Some(intent) = generation_intent {
        match governed_generation_route(state, &model_name, &dispatch_model, intent) {
            Ok(route) => route,
            Err(response) => return Err(Box::new(response)),
        }
    } else {
        None
    };

    if let Some(route) = governed_route.as_ref() {
        if !bundle_override.is_empty() && bundle_override != route.bundle {
            return Err(Box::new(
                (
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        format!(
                            "Bundle override '{}' conflicts with the deployment route for this model",
                            bundle_override
                        ),
                        oai_type::INVALID_REQUEST,
                        Some("model"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response(),
                ));
        }
        match state
            .model_registry
            .resolve_bundle(&route.model, Some(&route.bundle))
        {
            Ok(resolved) if resolved == route.bundle => {}
            _ => {
                return Err(Box::new(governed_generation_route_failure(
                    &model_name,
                    generation_intent.expect("governed generation has request intent"),
                    "compiled bundle is incompatible with the physical model",
                )));
            }
        }
    }

    // Try model registry resolution. Three cases:
    //   1. Model is known        → resolve bundle (404 on BundleConflict, etc.)
    //   2. Model unknown, registry populated → 404 (fail fast; avoids queueing
    //      requests for typo'd model ids).
    //   3. Model unknown, registry empty     → fall back to caller's bundle
    //      override or "default". This is the pre-bootstrap / no-config
    //      deployment path; workers may still match on bundle+gpu alone.
    let bundle_model = governed_route
        .as_ref()
        .map_or(model_name.as_str(), |route| route.model.as_str());
    let effective_bundle_override = governed_route
        .as_ref()
        .map_or(bundle_override.as_str(), |route| route.bundle.as_str());
    let bundle = resolve_bundle_for_request(
        &state.model_registry,
        bundle_model,
        // The CALLER's string, for the not-found body only (#2542) — never the
        // resolved/governed id, which can be an alias target in another org's
        // reserved namespace.
        &model,
        effective_bundle_override,
        engine_pin.as_deref(),
        endpoint,
        &|requested| not_found_hint(state, ext, requested),
    )?;

    let engine = state
        .model_registry
        .get_bundle_info(&bundle)
        .map(|info| info.engine)
        .or_else(|| engine_pin.clone())
        .unwrap_or_else(|| crate::types::bundle::DEFAULT_ENGINE.to_string());

    // Machine-profile + pool resolution, shared with the generation path via
    // `resolve_profile_and_pool`. Errors are rendered here in this endpoint's
    // envelope (native `detail` or OpenAI, per `endpoint_error_response`).
    let ProfilePoolRoute {
        gpu,
        pool_name,
        gpu_configured,
    } = if let Some(route) = governed_route.as_ref() {
        match governed_profile_and_pool(state, headers, route) {
            Ok(route) => route,
            Err(response) => return Err(Box::new(response)),
        }
    } else {
        match resolve_profile_and_pool(state, headers, &model_name).await {
            Ok(route) => route,
            Err(ProfilePoolError::InvalidHeader { header }) => {
                return Err(Box::new(endpoint_error_response(
                    endpoint,
                    StatusCode::BAD_REQUEST,
                    err_code::INVALID_REQUEST,
                    oai_type::INVALID_REQUEST,
                    oai_code::INVALID_REQUEST,
                    Some(header),
                    format!("{header} header must be valid UTF-8"),
                )));
            }
            Err(ProfilePoolError::InvalidPool) => {
                return Err(Box::new(endpoint_error_response(
                    endpoint,
                    StatusCode::BAD_REQUEST,
                    err_code::INVALID_REQUEST,
                    oai_type::INVALID_REQUEST,
                    oai_code::INVALID_REQUEST,
                    Some("pool"),
                    "Invalid pool name: only [A-Za-z0-9_-] are allowed (max 128 chars)",
                )));
            }
            Err(ProfilePoolError::PoolMismatch { message }) => {
                return Err(Box::new(endpoint_error_response(
                    endpoint,
                    StatusCode::BAD_REQUEST,
                    err_code::INVALID_REQUEST,
                    oai_type::INVALID_REQUEST,
                    oai_code::INVALID_REQUEST,
                    Some("pool"),
                    message,
                )));
            }
        }
    };

    Ok(RoutingResult {
        caller_selected_route,
        requested_model: model,
        model_name,
        dispatch_model,
        bundle,
        engine,
        gpu,
        pool_name,
        gpu_configured,
        alias_lora,
    })
}

/// Shared OSS admission for a bridge that never carries numerical outputs.
/// Deployment-governed routes retain their own authority until they
/// explicitly admit a remote physical route.
#[allow(clippy::too_many_arguments)]
fn fallback_plan_for_request(
    state: &AppState,
    headers: &HeaderMap,
    ext: &axum::http::Extensions,
    model: &str,
    allowed: bool,
    explicit_bundle: &str,
    trigger: FallbackTrigger,
    intent: GenerationRequestIntent,
) -> Option<crate::state::model_registry::RemoteFallbackPlan> {
    fallback_plan_candidate(
        state,
        headers,
        ext,
        model,
        allowed,
        explicit_bundle,
        trigger,
        Some(intent),
    )
    .filter(|plan| plan.numerical.is_none())
}

/// The configured bridge for a request, numerical or not. A numerical plan
/// must pass [`admit_numerical`] before the gateway commits to it.
#[allow(clippy::too_many_arguments)]
fn fallback_plan_candidate(
    state: &AppState,
    headers: &HeaderMap,
    ext: &axum::http::Extensions,
    model: &str,
    allowed: bool,
    explicit_bundle: &str,
    trigger: FallbackTrigger,
    generation: Option<GenerationRequestIntent>,
) -> Option<crate::state::model_registry::RemoteFallbackPlan> {
    let attempt = ext.get::<FallbackAttempt>()?;
    if !allowed
        || !explicit_bundle.is_empty()
        || attempt.active()
        || ext.get::<RemoteFallbackOverride>().is_some()
        || ext.get::<ExplicitProfileSelector>().is_some()
        || remote_forbidden(headers).unwrap_or(true)
        || ["x-sie-machine-profile", "x-sie-pool", "x-sie-engine"]
            .iter()
            .any(|name| headers.contains_key(*name))
        || !state
            .work_publisher
            .as_ref()
            .is_some_and(|publisher| publisher.supports_execution_authority_v1())
    {
        return None;
    }
    state
        .model_registry
        .remote_fallback_plan(model, trigger)
        .filter(|plan| {
            generation
                .is_none_or(|intent| governed_generation_plan(state, ext, model, intent, plan))
        })
        .filter(|plan| {
            remote_route_admitted(state, ext, plan, RemoteRouteReason::Fallback(trigger))
        })
}

/// A deployment policy decides each implicit remote route of a bare model,
/// once per request. It is asked only about a remote profile the caller may
/// see and the deployment serves.
fn remote_route_admitted(
    state: &AppState,
    ext: &axum::http::Extensions,
    plan: &crate::state::model_registry::RemoteFallbackPlan,
    reason: RemoteRouteReason,
) -> bool {
    let Some(policy) = state.model_access_policy.as_deref() else {
        return true;
    };
    FallbackAttempt::remote_route_decision(ext, &plan.model, reason, || {
        policy.visible(&plan.model, ext)
            && policy
                .serving_refusal(&plan.model, &without_admission_outcome(ext))
                .is_none()
            && policy.remote_route_admitted(&plan.local_model, &plan.model, reason, ext)
    })
}

/// The request's extensions for asking about a profile it may not use. A
/// refusal recorded there must not become the request's own outcome.
fn without_admission_outcome(ext: &axum::http::Extensions) -> axum::http::Extensions {
    let mut probe = ext.clone();
    probe.remove::<crate::observability::metrics::AdmissionOutcomeSlot>();
    probe
}

fn generation_route_policy(state: &AppState) -> Option<&dyn GenerationRoutePolicy> {
    state
        .model_access_policy
        .as_deref()
        .and_then(ModelAccessPolicy::generation_route_policy)
}

/// The deployment's governed remote route for a generation request, the same
/// for every question within one request.
fn governed_remote_route(
    state: &AppState,
    ext: &axum::http::Extensions,
    customer_model: &str,
    intent: GenerationRequestIntent,
) -> Option<GovernedGenerationRoute> {
    let policy = generation_route_policy(state)?;
    FallbackAttempt::governed_remote_route(ext, customer_model, intent, || {
        policy.resolve_remote(customer_model, intent)
    })
}

/// A deployment-governed generation request is bridged only to the remote
/// route the deployment names for its model and intent.
fn generation_bridge_allowed(
    state: &AppState,
    ext: &axum::http::Extensions,
    customer_model: &str,
    intent: GenerationRequestIntent,
) -> bool {
    generation_route_policy(state).is_none()
        || governed_remote_route(state, ext, customer_model, intent).is_some()
}

/// A governed generation bridge must agree with the deployment's remote
/// route, the same model, bundle and pool, and that route must be one the
/// bridged request can dispatch on. It is checked before the deployment's
/// admission hooks are asked.
fn governed_generation_plan(
    state: &AppState,
    ext: &axum::http::Extensions,
    customer_model: &str,
    intent: GenerationRequestIntent,
    plan: &crate::state::model_registry::RemoteFallbackPlan,
) -> bool {
    generation_route_policy(state).is_none()
        || governed_remote_route(state, ext, customer_model, intent).is_some_and(|route| {
            remote_route_agrees(&route, plan)
                && checked_governed_route(state, customer_model, intent, route).is_ok()
        })
}

fn remote_route_agrees(
    route: &GovernedGenerationRoute,
    plan: &crate::state::model_registry::RemoteFallbackPlan,
) -> bool {
    route.model == plan.model && route.bundle == plan.bundle && route.pool == plan.pool
}

/// The generation intent of a native request, as routing derives it.
fn generation_intent_of(params: &publisher::WorkParams) -> GenerationRequestIntent {
    if params
        .generate
        .as_ref()
        .and_then(|generate| generate.grammar.as_ref())
        .is_some()
    {
        GenerationRequestIntent::Grammar
    } else {
        GenerationRequestIntent::Default
    }
}

/// A transport that manages its own capacity can report a cold lane that the
/// registry still lists.
fn transport_lane_provisioning(
    state: &AppState,
    pool: &str,
    machine_profile: &str,
    bundle: &str,
    model: &str,
) -> bool {
    state.work_publisher.as_ref().is_some_and(|publisher| {
        publisher.lane_provisioning(&LaneKey::new(pool, machine_profile, bundle), model)
    })
}

/// The lane a transport wakes for a `provisioning` bridge, and estimates a
/// provisioning `Retry-After` for. No worker is pinned, because none is ready.
pub(crate) fn lane_wake_target(
    pool: &str,
    machine_profile: &str,
    bundle: &str,
    model: &str,
) -> publisher::PublishTarget {
    publisher::PublishTarget::Pool {
        pool: pool.to_string(),
        machine_profile: machine_profile.to_string(),
        bundle: bundle.to_string(),
        model: model.to_string(),
    }
}

/// Threshold decisions are counted only after caller validation and before
/// any local demand or work is published. Caller selectors retain authority.
#[allow(clippy::too_many_arguments)]
fn threshold_remote_plan_for_request(
    state: &AppState,
    headers: &HeaderMap,
    ext: &axum::http::Extensions,
    model: &str,
    operation: &str,
    parsed: Option<&(Vec<rmpv::Value>, publisher::WorkParams)>,
    allowed: bool,
    explicit_bundle: &str,
    generation: Option<GenerationRequestIntent>,
) -> Option<crate::state::model_registry::RemoteFallbackPlan> {
    if !allowed
        || !explicit_bundle.is_empty()
        || ext.get::<RemoteFallbackOverride>().is_some()
        || ext.get::<ExplicitProfileSelector>().is_some()
        || ["x-sie-machine-profile", "x-sie-pool", "x-sie-engine"]
            .iter()
            .any(|name| headers.contains_key(*name))
        || !state
            .work_publisher
            .as_ref()
            .is_some_and(|publisher| publisher.supports_execution_authority_v1())
    {
        return None;
    }
    let epoch = state.config_epoch.get();
    let governed = |plan: &crate::state::model_registry::RemoteFallbackPlan| {
        generation.is_none_or(|intent| governed_generation_plan(state, ext, model, intent, plan))
    };
    let plan = state.model_registry.threshold_remote_route(
        model,
        epoch,
        generation.is_some().then_some(
            &governed as &dyn Fn(&crate::state::model_registry::RemoteFallbackPlan) -> bool,
        ),
    )?;
    if state.config_epoch.get() != epoch
        || remote_forbidden(headers).unwrap_or(true)
        || (plan.numerical.is_some() && !matches!(operation, "encode" | "score"))
        || !remote_route_admitted(state, ext, &plan, RemoteRouteReason::Threshold)
    {
        return None;
    }
    admit_numerical(state, plan, operation, parsed, ext)
}

/// Commit to a numerical plan only when a current admission covers every
/// local process that could serve the model and the request stays within what
/// the admission measured; note the decision. Other plans pass unchanged.
fn admit_numerical(
    state: &AppState,
    mut plan: crate::state::model_registry::RemoteFallbackPlan,
    operation: &str,
    parsed: Option<&(Vec<rmpv::Value>, publisher::WorkParams)>,
    ext: &axum::http::Extensions,
) -> Option<crate::state::model_registry::RemoteFallbackPlan> {
    let Some(route) = plan.numerical.as_ref() else {
        return Some(plan);
    };
    let decision = match numerical_request_outputs(operation, parsed, &route.outputs) {
        None => Err(crate::state::worker_registry::NumericalRefusal::UnmeasuredRequest),
        Some(outputs) => {
            let now_unix_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |elapsed| {
                    u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
                });
            state.registry.numerical_admission(
                &crate::state::worker_registry::NumericalLanes {
                    model: &route.model,
                    local_bundles: &route.local_bundles,
                    local_pool: &route.local_pool,
                    remote_model: &plan.model,
                    remote_bundle: &plan.bundle,
                    remote_pool: &plan.pool,
                    remote_hash: &plan.config_hash,
                    outputs: &outputs,
                },
                now_unix_ms,
            )
        }
    };
    NumericalDecision::note(
        ext,
        &route.model,
        operation,
        decision.as_ref().err().copied(),
    );
    let admitted = Arc::new(decision.ok()?);
    if let Some(route) = plan.numerical.as_mut() {
        route.admitted = Some(admitted);
    }
    Some(plan)
}

/// The outputs a numerical request asks for, when it sets no instruction and
/// no runtime option that a numerical admission could not have measured, and
/// asks only for outputs the model declares. The remote process refuses an
/// instruction and any option except `is_query` that differs from the
/// measured defaults, so such a request stays local. A request for an
/// undeclared output is invalid on either side.
fn numerical_request_outputs(
    operation: &str,
    parsed: Option<&(Vec<rmpv::Value>, publisher::WorkParams)>,
    declared: &[String],
) -> Option<Vec<String>> {
    let (_, params) = parsed?;
    let measured = params.instruction.is_none()
        && match params.options.as_ref() {
            None | Some(Value::Null) => true,
            Some(Value::Object(options)) => options.keys().all(|key| key == "is_query"),
            Some(_) => false,
        };
    if !measured {
        return None;
    }
    let outputs = match operation {
        "encode" => params
            .output_types
            .clone()
            .unwrap_or_else(|| vec!["dense".to_string()]),
        "score" => vec!["score".to_string()],
        _ => return None,
    };
    outputs
        .iter()
        .all(|output| declared.contains(output))
        .then_some(outputs)
}

/// The admitted remote workers a bridged numerical plan pins, for its bare
/// model. A numerical plan the gateway has not admitted pins none.
fn bridged_numerical_pin(
    ext: &axum::http::Extensions,
) -> Option<(String, Arc<crate::state::worker_registry::AdmittedWorkers>)> {
    let RemoteFallbackOverride(plan) = ext.get::<RemoteFallbackOverride>()?;
    let route = plan.numerical.as_ref()?;
    Some((
        route.model.clone(),
        route.admitted.clone().unwrap_or_default(),
    ))
}

/// The admission digest a bridged numerical item names: the one its pinned
/// worker advertised when the gateway admitted the bridge.
fn bridged_numerical_admission(
    ext: &axum::http::Extensions,
    target: Option<&publisher::PublishTarget>,
) -> Option<String> {
    let RemoteFallbackOverride(plan) = ext.get::<RemoteFallbackOverride>()?;
    let admitted = plan.numerical.as_ref()?.admitted.as_ref()?;
    let publisher::PublishTarget::VerifiedWorker {
        worker_id,
        numerical_admission: true,
        ..
    } = target?
    else {
        return None;
    };
    admitted.get(worker_id).cloned()
}

/// Refusal classification is scoped to the local route and admitted workers.
/// It carries no dispatch authority and never accepts inference work.
#[allow(clippy::too_many_arguments)]
async fn local_spill_trigger(
    state: &AppState,
    model: &str,
    pool: &str,
    machine_profile: &str,
    bundle: &str,
    hash: &str,
    admission_pool: &str,
) -> Option<FallbackTrigger> {
    let admitted = state
        .pool_manager
        .admitted_worker_names_for_capped_lane(admission_pool, machine_profile, bundle)
        .await;
    if let Some(trigger) = state
        .registry
        .unavailable_lane_trigger(
            model,
            pool,
            machine_profile,
            bundle,
            hash,
            admitted.as_ref(),
        )
        .await
    {
        return Some(trigger);
    }
    state.work_publisher.as_ref().and_then(|publisher| {
        publisher
            .pre_dispatch_backpressure(&LaneKey::new(pool, machine_profile, bundle))
            .err()
            .map(|_| FallbackTrigger::Saturated)
    })
}

/// A cold lookup may fan out over configured machine profiles. Classify each
/// concrete admitted lane; an unassigned worker cannot choose its trigger.
#[allow(clippy::too_many_arguments)]
async fn cold_fallback_trigger(
    state: &AppState,
    model: &str,
    pool: &str,
    profiles: &[String],
    bundle: &str,
    hash: &str,
    admission_pool: &str,
) -> FallbackTrigger {
    let mut all_unhealthy = true;
    let mut configured_lane = false;
    let mut saturated = false;
    for profile in profiles {
        if state
            .demand_tracker
            .resolve_lane(pool, profile, bundle)
            .is_none()
        {
            continue;
        }
        configured_lane = true;
        let admitted = state
            .pool_manager
            .admitted_worker_names_for_capped_lane(admission_pool, profile, bundle)
            .await;
        match state
            .registry
            .unavailable_lane_trigger(model, pool, profile, bundle, hash, admitted.as_ref())
            .await
        {
            Some(FallbackTrigger::Saturated) => saturated = true,
            Some(FallbackTrigger::Unhealthy) => {}
            _ => all_unhealthy = false,
        }
    }
    if saturated {
        FallbackTrigger::Saturated
    } else if configured_lane && all_unhealthy {
        FallbackTrigger::Unhealthy
    } else {
        FallbackTrigger::Provisioning
    }
}

fn local_spill_refusal(endpoint: &str, trigger: FallbackTrigger) -> Response {
    let message = match trigger {
        FallbackTrigger::Unhealthy => "Local workers are unhealthy",
        _ => "backpressure: local capacity is saturated",
    };
    let mut response = endpoint_error_response(
        endpoint,
        StatusCode::SERVICE_UNAVAILABLE,
        err_code::QUEUE_UNAVAILABLE,
        oai_type::SERVER_ERROR,
        oai_code::TRANSPORT_FAILURE,
        None,
        message,
    );
    let retry_after = if trigger == FallbackTrigger::Unhealthy {
        PROVISIONING_RETRY_AFTER
    } else {
        BACKPRESSURE_RETRY_AFTER
    };
    response
        .headers_mut()
        .insert("retry-after", HeaderValue::from_static(retry_after));
    response
}

/// Broker acceptance of load-only work is required before model-loading
/// fallback; the pending marker remains until real local traffic takes over.
async fn warm_local_model(
    state: &AppState,
    publisher: &dyn WorkDispatcher,
    lane: &PhysicalLane,
    target: publisher::PublishTarget,
    engine: &str,
    hash: &str,
) -> bool {
    state.demand_tracker.record(lane);
    matches!(
        tokio::time::timeout(Duration::from_secs(2), async {
            let (_, durability) = publisher.publish_model_load(target, engine, hash).await?;
            durability.wait().await.map_err(DispatchError::Other)
        })
        .await,
        Ok(Ok(()))
    )
}

fn model_loading_refusal(endpoint: &str) -> Response {
    let mut refusal = endpoint_error_response(
        endpoint,
        StatusCode::SERVICE_UNAVAILABLE,
        MODEL_LOADING_ERROR_CODE,
        oai_type::SERVER_ERROR,
        MODEL_LOADING_ERROR_CODE,
        None,
        "Local model is loading",
    );
    refusal.headers_mut().insert(
        "retry-after",
        HeaderValue::from_static(MODEL_LOADING_RETRY_AFTER),
    );
    refusal
}

fn native_bridge_eligible(
    endpoint: &str,
    parsed: Option<&(Vec<rmpv::Value>, publisher::WorkParams)>,
    body_held: bool,
) -> bool {
    if matches!(endpoint, "encode" | "score") {
        return body_held;
    }
    parsed.is_some_and(|(items, params)| match endpoint {
        "generate" => params.generate.is_some(),
        "extract" => {
            !items.is_empty()
                && items.iter().all(|item| {
                    item.as_map()
                        .and_then(|fields| rmpv_map_get(fields, "metadata"))
                        .filter(|value| !value.is_nil())
                        .is_none_or(|value| worker_metadata_encoded_size(value).is_some())
                })
        }
        _ => false,
    })
}

/// Begin one bridge only at a typed pre-dispatch refusal. A numerical plan
/// serves only encode and score, and only once admitted; no failure after a
/// work item was published reaches this helper.
#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn native_fallback_plan(
    state: &AppState,
    req: &Request,
    endpoint: &str,
    model: &str,
    parsed: Option<&(Vec<rmpv::Value>, publisher::WorkParams)>,
    body_held: bool,
    trigger: FallbackTrigger,
) -> Option<crate::state::model_registry::RemoteFallbackPlan> {
    let intent = parsed.map_or(GenerationRequestIntent::Default, |(_, params)| {
        generation_intent_of(params)
    });
    let generation = (endpoint == "generate").then_some(intent);
    let eligible = native_bridge_eligible(endpoint, parsed, body_held)
        && generation
            .is_none_or(|intent| generation_bridge_allowed(state, req.extensions(), model, intent));
    fallback_plan_candidate(
        state,
        req.headers(),
        req.extensions(),
        model,
        eligible,
        "",
        trigger,
        generation,
    )
    .filter(|plan| {
        plan.numerical.as_ref().is_none_or(|route| {
            numerical_request_outputs(endpoint, parsed, &route.outputs).is_some()
        })
    })
}

/// The bridge a request would take, admitted in full: the deployment's
/// decision and, for a numerical plan, its admission.
#[allow(clippy::too_many_arguments)]
fn native_bridge_plan(
    state: &AppState,
    req: &Request,
    endpoint: &str,
    model: &str,
    parsed: Option<&(Vec<rmpv::Value>, publisher::WorkParams)>,
    body_held: bool,
    trigger: FallbackTrigger,
) -> Option<crate::state::model_registry::RemoteFallbackPlan> {
    native_fallback_plan(state, req, endpoint, model, parsed, body_held, trigger)
        .and_then(|plan| admit_numerical(state, plan, endpoint, parsed, req.extensions()))
}

#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn begin_native_fallback(
    state: &AppState,
    req: &mut Request,
    endpoint: &str,
    model: &str,
    parsed: Option<&(Vec<rmpv::Value>, publisher::WorkParams)>,
    body_held: bool,
    refusal: Response,
    trigger: FallbackTrigger,
) -> Result<(), Response> {
    let Some(plan) = native_bridge_plan(state, req, endpoint, model, parsed, body_held, trigger)
    else {
        return Err(refusal);
    };
    begin_planned_native_fallback(req, plan, refusal, trigger);
    Ok(())
}

fn begin_planned_native_fallback(
    req: &mut Request,
    plan: crate::state::model_registry::RemoteFallbackPlan,
    refusal: Response,
    trigger: FallbackTrigger,
) {
    let attempt = req
        .extensions()
        .get::<FallbackAttempt>()
        .expect("plan requires a request-owned attempt");
    assert!(
        attempt.begin(refusal, trigger),
        "request-owned bridge begins once synchronously"
    );
    req.extensions_mut().insert(RemoteFallbackOverride(plan));
}

pub(crate) async fn proxy_request(
    State(state): State<Arc<AppState>>,
    mut req: Request,
    endpoint: &str,
) -> Response {
    // SDK version skew detection
    check_sdk_version(req.headers());
    if let Some(response) = invalid_remote_header_response(endpoint, req.headers()) {
        return response;
    }
    // `model?lora=name` is an alias target. Sent as a model id in a URL, its
    // LoRA arrives as a query, and the base model would answer without it.
    let names_lora = |pair: &str| pair.split('=').next() == Some("lora");
    if req
        .uri()
        .query()
        .is_some_and(|query| query.split('&').any(names_lora))
    {
        return endpoint_error_response(
            endpoint,
            StatusCode::BAD_REQUEST,
            err_code::INVALID_REQUEST,
            oai_type::INVALID_REQUEST,
            oai_code::INVALID_REQUEST,
            Some("model"),
            "A model id cannot select a LoRA adapter; name the adapter in the request body",
        );
    }
    let disclosure = ServingDisclosure::install(&mut req);
    let fallback = FallbackAttempt::install(&mut req);
    let numerical_decision = NumericalDecision::install(&mut req);
    let defer_fallback = req.extensions().get::<DeferredFallbackFinish>().is_some();
    let provisioning_surface = provisioning_surface_for_endpoint(endpoint);

    // Keep the pre-generation queue hot path untouched for encode /
    // score / extract. Native `/v1/generate/{model}` is the only route
    // through this helper that needs gateway-side trace propagation;
    // OpenAI generation routes have their own tracing blocks.
    let proxy_span = if should_trace_proxy_request(endpoint) {
        let parent_cx = managed_request_parent(&req);
        let proxy_span = tracing::info_span!(
            "gateway.proxy",
            otel.name = "gateway.proxy_generate",
            sie.endpoint = endpoint,
            sie.request_id = tracing::field::Empty,
            sie.model = tracing::field::Empty,
        );
        {
            use tracing_opentelemetry::OpenTelemetrySpanExt;
            let _ = proxy_span.set_parent(parent_cx);
        }
        Some(proxy_span)
    } else {
        None
    };
    // #1500: non-generation endpoints (encode / score / extract /
    // embeddings) do not open a billed gateway span, but the
    // queue-publish path still needs the inbound W3C context so
    // `inject_current_context()` re-emits it into the work-item envelope
    // (otherwise the worker's `worker.run_batch` span roots a fresh trace
    // instead of continuing the client's). We capture the extracted
    // context here and scope it over the publish future via
    // `with_context` (Send- and thread-hop-safe, unlike attaching a
    // `!Send` `ContextGuard` across the handler's awaits). The generation
    // branch establishes the context through the poll-scoped proxy span
    // instrumentation below.
    let inbound_publish_cx = if proxy_span.is_some() {
        None
    } else {
        Some(managed_request_parent(&req))
    };
    let proxy_span = proxy_span.unwrap_or_else(tracing::Span::none);

    // `Span::enter()` guards must never live across `.await`: Tokio may resume
    // the task on another worker, stranding tracing-opentelemetry's context
    // guard in the first worker's TLS until thread teardown. Instrumenting the
    // future enters and exits the span around each poll instead.
    async move {
        let mut response = proxy_request_inner(
            state,
            req,
            endpoint,
            provisioning_surface,
            inbound_publish_cx,
        )
        .await;
        numerical_decision.record();
        disclosure.stamp(response.status(), response.headers_mut());
        if defer_fallback {
            response
        } else {
            fallback.finish(response)
        }
    }
    .instrument(proxy_span)
    .await
}

async fn proxy_request_inner(
    state: Arc<AppState>,
    mut req: Request,
    endpoint: &str,
    provisioning_surface: ProvisioningSurface,
    inbound_publish_cx: Option<opentelemetry::Context>,
) -> Response {
    let prefetch_first_output = req
        .extensions()
        .get::<FallbackAttempt>()
        .is_some_and(FallbackAttempt::active);
    // Inspect bridge-capable requests before worker lookup. Generation also
    // needs default/grammar intent for routing. Preserve the bounded body and
    // typed parse for dispatch and for the single remote attempt.
    let mut prepared_native_body = None;
    let mut prepared_native_parsed = None;
    let generation_intent = if matches!(endpoint, "generate" | "extract") {
        let body_limit = native_request_body_limit(endpoint);
        let is_msgpack = req
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|content_type| content_type.contains("msgpack"));
        let (parts, body) = req.into_parts();
        let body_bytes = match axum::body::to_bytes(body, body_limit).await {
            Ok(body) => body,
            Err(error) => {
                let (status, code, message) = request_body_error(&error, body_limit);
                return endpoint_error_response(
                    endpoint,
                    status,
                    code,
                    oai_type::INVALID_REQUEST,
                    oai_code::INVALID_REQUEST,
                    None,
                    message,
                );
            }
        };
        req = Request::from_parts(parts, Body::empty());
        let (items, params) = match parse_queue_request(&body_bytes, is_msgpack, endpoint) {
            Ok(parsed) => parsed,
            Err(error) => return queue_parse_error_response(endpoint, error),
        };
        if native_request_has_profile_selector(&body_bytes, is_msgpack) {
            req.extensions_mut().insert(ExplicitProfileSelector);
        }
        let intent = generation_intent_of(&params);
        prepared_native_body = Some(body_bytes);
        prepared_native_parsed = Some((items, params));
        (endpoint == "generate").then_some(intent)
    } else {
        None
    };

    let RoutingResult {
        caller_selected_route,
        requested_model,
        model_name,
        dispatch_model,
        bundle,
        engine,
        gpu,
        pool_name,
        gpu_configured,
        alias_lora,
    } = match resolve_routing(
        &state,
        req.headers(),
        req.extensions(),
        req.uri().path(),
        endpoint,
        generation_intent,
    )
    .await
    {
        Ok(r) => r,
        Err(resp) => return *resp,
    };
    if caller_selected_route {
        req.extensions_mut().insert(ExplicitProfileSelector);
    }
    ServingDisclosure::record(&state, req.extensions(), &dispatch_model);
    if matches!(endpoint, "encode" | "score" | "extract" | "generate") {
        if let Some(response) =
            unsupported_operation_response(&state, endpoint, endpoint, &dispatch_model, &model_name)
        {
            return response;
        }
    }
    // A numerical bridge needs the body to detect a caller's profile selector,
    // to check the request against the admission and to replay it remotely.
    // An alias that pins a LoRA needs it to select the LoRA.
    // The request is validated before either side counts it. Other encode and
    // score requests keep streaming their body straight to the queue path.
    if prepared_native_body.is_none()
        && matches!(endpoint, "encode" | "score")
        && (alias_lora.is_some() || state.model_registry.has_numerical_bridge(&model_name))
    {
        let body_limit = native_request_body_limit(endpoint);
        let is_msgpack = req
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|content_type| content_type.contains("msgpack"));
        let (parts, body) = req.into_parts();
        let body_bytes = match axum::body::to_bytes(body, body_limit).await {
            Ok(body) => body,
            Err(error) => {
                let (status, code, message) = request_body_error(&error, body_limit);
                return endpoint_error_response(
                    endpoint,
                    status,
                    code,
                    oai_type::INVALID_REQUEST,
                    oai_code::INVALID_REQUEST,
                    None,
                    message,
                );
            }
        };
        req = Request::from_parts(parts, Body::empty());
        let parsed = match parse_queue_request(&body_bytes, is_msgpack, endpoint) {
            Ok(parsed) => parsed,
            Err(error) => return queue_parse_error_response(endpoint, error),
        };
        if let Some(response) = queue_items_error(endpoint, &parsed.0) {
            return response;
        }
        if !caller_selected_route && native_request_has_profile_selector(&body_bytes, is_msgpack) {
            req.extensions_mut().insert(ExplicitProfileSelector);
        }
        prepared_native_body = Some(body_bytes);
        prepared_native_parsed = Some(parsed);
    }
    let body_held = prepared_native_body.is_some();
    if let Some(resolved) = alias_lora.as_ref() {
        let Some((_, params)) = prepared_native_parsed.as_mut() else {
            return endpoint_error_response(
                endpoint,
                StatusCode::INTERNAL_SERVER_ERROR,
                err_code::INTERNAL_ERROR,
                oai_type::SERVER_ERROR,
                oai_code::TRANSPORT_FAILURE,
                None,
                "The alias's LoRA could not be selected",
            );
        };
        let in_options = params.generate.is_none();
        if let Err(refusal) = select_alias_lora(&state, resolved, &dispatch_model, params) {
            return refusal.response(endpoint, &requested_model, in_options);
        }
        if let Some(source) = selected_lora_source(params.options.as_ref()) {
            req.extensions_mut().insert(source);
        }
    }

    if let Some((items, params)) = prepared_native_parsed
        .as_ref()
        .filter(|_| matches!(endpoint, "generate" | "extract"))
    {
        let response = if endpoint == "generate" {
            validate_native_generate_pre_admission(
                &state,
                &model_name,
                &dispatch_model,
                items,
                params,
                alias_lora.is_none(),
            )
        } else {
            validate_native_extract_pre_admission(&state, &dispatch_model, items)
        };
        if let Some(response) = response {
            return response;
        }
    }

    // Publish the canonical `machine_profile` to the HTTP metrics
    // middleware via a request extension slot. The middleware reads
    // this AFTER the inner service responds, so every downstream
    // return path below — including the `gpu_not_configured` rejection
    // one block down and all the early exits inside `queue_mode_proxy`
    // — automatically gets the normalized label without each site
    // having to remember to tag its response. A fallback of
    // `"unknown"` kicks in at the middleware if we never set the slot
    // (e.g. the `model is required` exit above, which has no GPU).
    if let Some(slot) = req.extensions().get::<telemetry::MetricLabelsSlot>() {
        slot.set(telemetry::MetricLabels {
            machine_profile: if gpu.is_empty() {
                "unknown".to_string()
            } else if gpu_configured {
                gpu.clone()
            } else {
                // Known-invalid attacker input — bucket it so the label
                // space stays bounded.
                "invalid".to_string()
            },
            model: model_name.clone(),
        });
    }

    // `!gpu_configured` already implies a non-empty GPU and a non-empty
    // configured set (see how `gpu_configured` is computed), so no outer
    // guard is needed.
    if !gpu_configured {
        return gpu_not_configured_response(&state, &gpu);
    }

    let Some(work_publisher) = state.work_publisher.as_ref() else {
        return endpoint_error_response(
            endpoint,
            StatusCode::SERVICE_UNAVAILABLE,
            err_code::QUEUE_UNAVAILABLE,
            oai_type::SERVER_ERROR,
            oai_code::TRANSPORT_FAILURE,
            None,
            "Rust gateway is queue-only, but NATS JetStream is unavailable",
        );
    };

    let Some(hash_pool) = queue_pool_for_request(Some(&state.pool_manager), &pool_name).await
    else {
        let requested_pool = normalize_pool_name(&pool_name);
        return build_pool_not_found_response_for_surface(&requested_pool, provisioning_surface);
    };
    let (bundle_config_hash, model_revision, uses_catalog_scope, served_by) = state
        .model_registry
        .serving_execution_evidence(&bundle, &hash_pool, &dispatch_model);
    ServingDisclosure::record_evidence(req.extensions(), served_by.clone());
    FallbackAttempt::record_model(req.extensions(), &dispatch_model, endpoint);
    if let Some(RemoteFallbackOverride(plan)) = req.extensions().get::<RemoteFallbackOverride>() {
        if plan.config_hash != bundle_config_hash
            || served_by.as_ref() != Some(&plan.served_by)
            || plan.revision != model_revision
        {
            return endpoint_error_response(
                endpoint,
                StatusCode::SERVICE_UNAVAILABLE,
                err_code::QUEUE_UNAVAILABLE,
                oai_type::SERVER_ERROR,
                oai_code::TRANSPORT_FAILURE,
                None,
                "Bridge execution evidence changed before dispatch",
            );
        }
    }
    if let Some(response) = remote_control_response(
        endpoint,
        req.headers(),
        served_by.as_ref(),
        &bundle_config_hash,
    ) {
        return response;
    }
    if !catalog_execution_hash_is_ready(&bundle_config_hash, uses_catalog_scope) {
        return endpoint_error_response(
            endpoint,
            StatusCode::SERVICE_UNAVAILABLE,
            err_code::QUEUE_UNAVAILABLE,
            oai_type::SERVER_ERROR,
            oai_code::TRANSPORT_FAILURE,
            None,
            "Model execution evidence is unavailable while configuration converges",
        );
    }

    let native_intent = prepared_native_parsed
        .as_ref()
        .map_or(GenerationRequestIntent::Default, |(_, params)| {
            generation_intent_of(params)
        });
    let native_generation = (endpoint == "generate").then_some(native_intent);
    if let Some(plan) = threshold_remote_plan_for_request(
        &state,
        req.headers(),
        req.extensions(),
        &model_name,
        endpoint,
        prepared_native_parsed.as_ref(),
        native_bridge_eligible(endpoint, prepared_native_parsed.as_ref(), body_held)
            && native_generation.is_none_or(|intent| {
                generation_bridge_allowed(&state, req.extensions(), &model_name, intent)
            }),
        "",
        native_generation,
    ) {
        req.extensions_mut().insert(RemoteFallbackOverride(plan));
        if let Some(body) = prepared_native_body {
            *req.body_mut() = Body::from(body);
        }
        return Box::pin(proxy_request_inner(
            state,
            req,
            endpoint,
            provisioning_surface,
            inbound_publish_cx,
        ))
        .await;
    }

    // Resolve the effective pool in one shot. `resolve_effective_pool`
    // folds the demand-tracking probe ("was there an exact
    // (bundle, machine_profile) match?") into the same registry load it uses to pick a
    // route, so we don't make two registry route-resolution calls on the
    // hot path. The `pending_demand_profiles` field is what drives KEDA:
    // it holds the caller's GPU preference when no exact-tuple worker was
    // registered, or, for a cold gpu-agnostic request, every machine profile
    // the pool can provision so each candidate lane can scale from zero.
    let lookup = resolve_effective_pool_for_model(
        &state.registry,
        Some(&state.pool_manager),
        &bundle,
        &gpu,
        &pool_name,
        &bundle_config_hash,
        &dispatch_model,
    )
    .await;
    let demand_pool = lookup.demand_pool.clone();
    let admission_pool = lookup.admission_pool.clone();
    let pending_demand_profiles = lookup.pending_demand_profiles.clone();
    for profile in &pending_demand_profiles {
        if let Some(lane) = state
            .demand_tracker
            .resolve_lane(&demand_pool, profile, &bundle)
        {
            state.demand_tracker.record(&lane);
        }
    }

    let effective_route = match lookup.resolution {
        PoolResolution::Route(route) => route,
        PoolResolution::PoolNotFound(pool) => {
            return build_pool_not_found_response_for_surface(&pool, provisioning_surface);
        }
        PoolResolution::Provisioning => {
            let trigger = cold_fallback_trigger(
                &state,
                &dispatch_model,
                &demand_pool,
                &pending_demand_profiles,
                &bundle,
                &bundle_config_hash,
                &admission_pool,
            )
            .await;
            let estimate = ProvisioningEstimate::new(
                &state,
                cold_lane_targets(
                    &demand_pool,
                    &pending_demand_profiles,
                    &bundle,
                    &dispatch_model,
                ),
                route_kind(req.extensions()),
            );
            let refusal = build_provisioning_response_for_surface(
                &requested_model,
                estimate,
                provisioning_surface,
            );
            match begin_native_fallback(
                &state,
                &mut req,
                endpoint,
                &model_name,
                prepared_native_parsed.as_ref(),
                body_held,
                refusal,
                trigger,
            ) {
                Err(refusal) => return refusal,
                Ok(()) => {
                    if let Some(body) = prepared_native_body {
                        *req.body_mut() = Body::from(body);
                    }
                    return Box::pin(proxy_request_inner(
                        state,
                        req,
                        endpoint,
                        provisioning_surface,
                        inbound_publish_cx,
                    ))
                    .await;
                }
            }
        }
    };
    let effective_pool = &effective_route.pool_name;
    let effective_machine_profile = &effective_route.machine_profile;
    let Some(physical_lane) =
        state
            .demand_tracker
            .resolve_lane(&demand_pool, effective_machine_profile, &bundle)
    else {
        error!(
            pool = %demand_pool,
            machine_profile = %effective_machine_profile,
            bundle = %bundle,
            "resolved worker route is absent from configured physical KEDA lane catalog"
        );
        return endpoint_error_response(
            endpoint,
            StatusCode::SERVICE_UNAVAILABLE,
            err_code::QUEUE_UNAVAILABLE,
            oai_type::SERVER_ERROR,
            oai_code::TRANSPORT_FAILURE,
            None,
            "Resolved worker lane is not configured for autoscaling",
        );
    };

    if let Some(resp) = capped_lane_admission_response(
        &state,
        &admission_pool,
        &demand_pool,
        effective_machine_profile,
        &bundle,
        &requested_model,
        &dispatch_model,
        provisioning_surface,
        route_kind(req.extensions()),
    )
    .await
    {
        return resp;
    }

    let provisioning_bridge = if transport_lane_provisioning(
        &state,
        effective_pool,
        effective_machine_profile,
        &bundle,
        &dispatch_model,
    ) {
        native_bridge_plan(
            &state,
            &req,
            endpoint,
            &model_name,
            prepared_native_parsed.as_ref(),
            body_held,
            FallbackTrigger::Provisioning,
        )
    } else {
        None
    };
    if provisioning_bridge.is_some() {
        let target = lane_wake_target(
            effective_pool,
            effective_machine_profile,
            &bundle,
            &dispatch_model,
        );
        let estimate =
            ProvisioningEstimate::new(&state, vec![target.clone()], route_kind(req.extensions()));
        let woken = warm_local_model(
            &state,
            work_publisher.as_ref(),
            &physical_lane,
            target,
            &engine,
            &bundle_config_hash,
        )
        .await;
        let refusal = build_provisioning_response_for_surface(
            &requested_model,
            estimate,
            provisioning_surface,
        );
        if !woken {
            return refusal;
        }
        let Some(plan) = native_bridge_plan(
            &state,
            &req,
            endpoint,
            &model_name,
            prepared_native_parsed.as_ref(),
            body_held,
            FallbackTrigger::Provisioning,
        ) else {
            return refusal;
        };
        begin_planned_native_fallback(&mut req, plan, refusal, FallbackTrigger::Provisioning);
        if let Some(body) = prepared_native_body {
            *req.body_mut() = Body::from(body);
        }
        return Box::pin(proxy_request_inner(
            state,
            req,
            endpoint,
            provisioning_surface,
            inbound_publish_cx,
        ))
        .await;
    }

    if native_fallback_plan(
        &state,
        &req,
        endpoint,
        &model_name,
        prepared_native_parsed.as_ref(),
        body_held,
        FallbackTrigger::Saturated,
    )
    .is_some()
        || native_fallback_plan(
            &state,
            &req,
            endpoint,
            &model_name,
            prepared_native_parsed.as_ref(),
            body_held,
            FallbackTrigger::Unhealthy,
        )
        .is_some()
    {
        if let Some(trigger) = local_spill_trigger(
            &state,
            &dispatch_model,
            effective_pool,
            effective_machine_profile,
            &bundle,
            &bundle_config_hash,
            &admission_pool,
        )
        .await
        {
            if let Some(plan) = native_bridge_plan(
                &state,
                &req,
                endpoint,
                &model_name,
                prepared_native_parsed.as_ref(),
                body_held,
                trigger,
            ) {
                state.demand_tracker.record(&physical_lane);
                let refusal = local_spill_refusal(endpoint, trigger);
                begin_planned_native_fallback(&mut req, plan, refusal, trigger);
                if let Some(body) = prepared_native_body {
                    *req.body_mut() = Body::from(body);
                }
                return Box::pin(proxy_request_inner(
                    state,
                    req,
                    endpoint,
                    provisioning_surface,
                    inbound_publish_cx,
                ))
                .await;
            }
        }
    }

    if native_fallback_plan(
        &state,
        &req,
        endpoint,
        &model_name,
        prepared_native_parsed.as_ref(),
        body_held,
        FallbackTrigger::ModelLoading,
    )
    .is_some()
    {
        let admitted = state
            .pool_manager
            .admitted_worker_names_for_capped_lane(
                &admission_pool,
                effective_machine_profile,
                &bundle,
            )
            .await;
        let loaded = state.registry.ring_snapshot_for_admitted(
            &dispatch_model,
            effective_pool,
            effective_machine_profile,
            &bundle,
            &bundle_config_hash,
            admitted.as_ref(),
        );
        if loaded.is_empty() {
            if let Ok(target) = execution_authority_target(
                &state,
                &dispatch_model,
                effective_pool,
                effective_machine_profile,
                &bundle,
                &bundle_config_hash,
                &admission_pool,
                None,
            )
            .await
            {
                if native_bridge_plan(
                    &state,
                    &req,
                    endpoint,
                    &model_name,
                    prepared_native_parsed.as_ref(),
                    body_held,
                    FallbackTrigger::ModelLoading,
                )
                .is_some()
                {
                    let refusal = model_loading_refusal(endpoint);
                    if !warm_local_model(
                        &state,
                        work_publisher.as_ref(),
                        &physical_lane,
                        target,
                        &engine,
                        &bundle_config_hash,
                    )
                    .await
                    {
                        return refusal;
                    }
                    let Some(plan) = native_bridge_plan(
                        &state,
                        &req,
                        endpoint,
                        &model_name,
                        prepared_native_parsed.as_ref(),
                        body_held,
                        FallbackTrigger::ModelLoading,
                    ) else {
                        return refusal;
                    };
                    begin_planned_native_fallback(
                        &mut req,
                        plan,
                        refusal,
                        FallbackTrigger::ModelLoading,
                    );
                    if let Some(body) = prepared_native_body {
                        *req.body_mut() = Body::from(body);
                    }
                    return Box::pin(proxy_request_inner(
                        state,
                        req,
                        endpoint,
                        provisioning_surface,
                        inbound_publish_cx,
                    ))
                    .await;
                }
            }
        }
    }

    let require_execution_authority_v1 =
        forbid_requires_execution_authority(&state, req.headers(), &model_name)
            || req.extensions().get::<RemoteFallbackOverride>().is_some();
    let batch_target = if endpoint == "generate" {
        None
    } else if require_execution_authority_v1 {
        let numerical_pin = bridged_numerical_pin(req.extensions());
        match execution_authority_target(
            &state,
            &dispatch_model,
            effective_pool,
            effective_machine_profile,
            &bundle,
            &bundle_config_hash,
            &admission_pool,
            numerical_pin
                .as_ref()
                .map(
                    |(model, admitted)| crate::state::worker_registry::NumericalPin {
                        model,
                        admitted,
                    },
                )
                .as_ref(),
        )
        .await
        {
            Ok(target) => Some(target),
            Err(_) => {
                let mut response = endpoint_error_response(
                    endpoint,
                    StatusCode::SERVICE_UNAVAILABLE,
                    err_code::QUEUE_UNAVAILABLE,
                    oai_type::SERVER_ERROR,
                    oai_code::TRANSPORT_FAILURE,
                    None,
                    if numerical_pin.is_some() {
                        "No admitted remote worker can run this numerical bridge"
                    } else {
                        "No current worker can verify local execution"
                    },
                );
                response
                    .headers_mut()
                    .insert("retry-after", axum::http::HeaderValue::from_static("5"));
                return response;
            }
        }
    } else {
        match batch_publish_target(
            &state,
            effective_pool,
            &admission_pool,
            &model_name,
            effective_machine_profile,
            &bundle,
            &bundle_config_hash,
        )
        .await
        {
            Ok(target) => Some(target),
            Err(()) => {
                state.demand_tracker.record(&physical_lane);
                let estimate = ProvisioningEstimate::new(
                    &state,
                    vec![lane_wake_target(
                        effective_pool,
                        effective_machine_profile,
                        &bundle,
                        &dispatch_model,
                    )],
                    route_kind(req.extensions()),
                );
                return build_provisioning_response_for_surface(
                    &requested_model,
                    estimate,
                    provisioning_surface,
                );
            }
        }
    };

    let token_id = request_token_id(req.headers());
    let content_length = req
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(-1);

    // Extract the only two header-derived bits `queue_mode_proxy`
    // actually needs (request content-type and response negotiation)
    // *before* consuming the request. This lets us skip cloning the
    // entire `HeaderMap` just to read two flags on the hot path.
    let is_msgpack_in = req
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.contains("msgpack"))
        .unwrap_or(false);
    let use_msgpack_out = publisher::wants_msgpack(req.headers());

    // Per-endpoint body cap. `generate` allows one 16 MiB decoded inline
    // image after JSON base64 expansion, so its 24 MiB cap closes the
    // trivial-OOM-under-concurrency vector while admitting the maximum
    // legal image. The remaining endpoints routed here
    // (encode / score) get the same text-appropriate 16 MiB cap as the
    // chat / embeddings paths. Extract accepts bounded binary media, so
    // its cap covers the maximum legal audio after JSON base64 expansion.
    let request_extensions = req.extensions().clone();
    let body_limit = native_request_body_limit(endpoint);
    let body_bytes = if let Some(body) = prepared_native_body {
        body
    } else {
        match axum::body::to_bytes(req.into_body(), body_limit).await {
            Ok(b) => b,
            Err(e) => {
                let (status, code, message) = request_body_error(&e, body_limit);
                return endpoint_error_response(
                    endpoint,
                    status,
                    code,
                    oai_type::INVALID_REQUEST,
                    oai_code::INVALID_REQUEST,
                    None,
                    message,
                );
            }
        }
    };

    let publish_fut = queue_mode_proxy(
        &state,
        Arc::clone(work_publisher),
        endpoint,
        &requested_model,
        &model_name,
        &dispatch_model,
        &bundle,
        &engine,
        effective_machine_profile,
        effective_pool,
        &admission_pool,
        &body_bytes,
        prepared_native_parsed,
        is_msgpack_in,
        use_msgpack_out,
        &token_id,
        content_length,
        Instant::now(),
        &bundle_config_hash,
        model_revision.as_deref(),
        batch_target,
        require_execution_authority_v1,
        prefetch_first_output,
        &request_extensions,
        &physical_lane,
    );
    // Scope an OTel context over the publish so the work-item envelope
    // carries it (#1500): when the exporter is on we open a `gateway.publish`
    // span and scope *its* context (first arm, #1596); otherwise we scope the
    // raw inbound context (second arm). `with_context` re-attaches on every
    // poll, so `Context::current()` is correct across the publish's own
    // `.await`s and tokio thread hops — and the future stays `Send`, unlike
    // holding a `!Send` `ContextGuard` across awaits.
    use opentelemetry::trace::FutureExt;
    let cls = crate::endpoint::InferenceEndpoint::from_label(endpoint);
    match inbound_publish_cx {
        Some(inbound_cx)
            if cls.uses_publish_gateway_span()
                && crate::observability::tracing::exporter_enabled() =>
        {
            // #1596: give the non-streaming queue-publish path a sampled gateway
            // span so we get edge latency attribution + a stable trace root. We
            // scope the span's OWN context (not the raw inbound context) over the
            // publish so the worker attaches to `gateway.publish`.
            let span = tracing::info_span!(
                "gateway.publish",
                sie.endpoint = endpoint,
                sie.model = %model_name,
                sie.pool = %effective_pool,
                sie.publish_ms = tracing::field::Empty,
            );
            {
                use tracing_opentelemetry::OpenTelemetrySpanExt;
                let _ = span.set_parent(inbound_cx);
            }
            let publish_cx = {
                use tracing_opentelemetry::OpenTelemetrySpanExt;
                span.context()
            };
            publish_fut.with_context(publish_cx).instrument(span).await
        }
        Some(inbound_cx) => publish_fut.with_context(inbound_cx).await,
        None => publish_fut.await,
    }
}

fn should_trace_proxy_request(endpoint: &str) -> bool {
    InferenceEndpoint::from_label(endpoint).uses_generation_gateway_tracing()
}

/// Parent handler-local spans to the managed request span installed by the
/// metrics middleware. The header extraction fallback preserves direct handler
/// tests and any future router that intentionally omits that middleware.
fn managed_request_parent(req: &Request) -> opentelemetry::Context {
    req.extensions()
        .get::<telemetry::RequestTraceContext>()
        .map(|context| context.get().clone())
        .unwrap_or_else(|| {
            crate::observability::propagation::extract_context_from_headers(req.headers())
        })
}

/// The request-wide item checks of the queue path.
fn queue_items_error(endpoint: &str, items: &[rmpv::Value]) -> Option<Response> {
    let message = if items.is_empty() && endpoint != "score" && endpoint != "generate" {
        "No items found in request body".to_string()
    } else {
        publisher::validate_queue_request_item_count(items.len()).err()?
    };
    Some(endpoint_error_response(
        endpoint,
        StatusCode::BAD_REQUEST,
        err_code::INVALID_REQUEST,
        oai_type::INVALID_REQUEST,
        oai_code::INVALID_REQUEST,
        None,
        message,
    ))
}

/// Route request through the queue-only JetStream path.
///
/// `pool` is always pre-resolved by the caller via
/// [`resolve_effective_pool`] and is guaranteed non-empty: the
/// `PoolResolution::Provisioning` branch returns provisioning before we get
/// here, and every `PoolResolution::Route(_)` path produces a non-empty
/// string (either the caller-pinned `X-SIE-Pool`, or a `pool_name`
/// harvested from the registry snapshot — route resolution filters out
/// empty pool names and machine profiles). We therefore don't need to
/// re-query the registry inside this function.
fn queue_parse_error_response(endpoint: &str, error: QueueParseError) -> Response {
    match error {
        QueueParseError::Generic(message) => endpoint_error_response(
            endpoint,
            StatusCode::BAD_REQUEST,
            err_code::INVALID_REQUEST,
            oai_type::INVALID_REQUEST,
            oai_code::INVALID_REQUEST,
            None,
            format!("Failed to parse request body: {message}"),
        ),
        QueueParseError::PreBuilt(response) => response,
    }
}

fn unsupported_streaming_response(
    registry: &crate::state::model_registry::ModelRegistry,
    model: &str,
    display_model: &str,
    stream: bool,
) -> Option<Response> {
    if !stream {
        return None;
    }
    let streaming_supported = registry
        .get_model_info(model)
        .and_then(|info| info.info_extras.streaming_supported);
    if streaming_supported != Some(false) {
        return None;
    }
    Some(
        (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                format!("Model '{display_model}' does not support streaming generation"),
                oai_type::INVALID_REQUEST,
                Some("stream"),
                oai_code::UNSUPPORTED_FIELD,
            )),
        )
            .into_response(),
    )
}

/// Reject configured output limits before demand, load-only work or bridging.
fn generation_token_cap_response(
    state: &AppState,
    model: &str,
    requested: u32,
    field: &'static str,
    profile: Option<&str>,
) -> Option<Response> {
    let info = state.model_registry.get_model_info(model)?;
    let cap = profile
        .and_then(|name| {
            info.info_extras
                .profile_max_output_tokens
                .get(name)
                .copied()
        })
        .or_else(|| info.effective_max_output_tokens())?;
    if cap == 0 || requested <= cap {
        return None;
    }
    Some(
        (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                format!("{field} ({requested}) exceeds model max_output_tokens ({cap})"),
                oai_type::INVALID_REQUEST,
                Some(field),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response(),
    )
}

/// Measure decoded worker metadata, not the original MessagePack encoding.
/// Python unpacking widens F32 to float/F64. Extensions have no stable encoded
/// size under the worker's repr hook, so they retain local-only behavior.
pub(crate) fn worker_metadata_encoded_size(metadata: &rmpv::Value) -> Option<usize> {
    let mut stack = vec![metadata];
    let mut size = 0usize;
    let container_header = |len: usize| {
        if len <= 15 {
            1
        } else if len <= 65535 {
            3
        } else {
            5
        }
    };
    while let Some(value) = stack.pop() {
        let bytes = match value {
            rmpv::Value::Nil | rmpv::Value::Boolean(_) => 1,
            rmpv::Value::Integer(value) => {
                if let Some(value) = value.as_u64() {
                    if value <= 127 {
                        1
                    } else if value <= 255 {
                        2
                    } else if value <= 65535 {
                        3
                    } else if value <= u32::MAX.into() {
                        5
                    } else {
                        9
                    }
                } else {
                    let value = value.as_i64()?;
                    if value >= -32 {
                        1
                    } else if value >= i8::MIN.into() {
                        2
                    } else if value >= i16::MIN.into() {
                        3
                    } else if value >= i32::MIN.into() {
                        5
                    } else {
                        9
                    }
                }
            }
            rmpv::Value::F32(_) | rmpv::Value::F64(_) => 9,
            rmpv::Value::String(value) => {
                let len = value.as_str()?.len();
                len.saturating_add(if len <= 31 {
                    1
                } else if len <= 255 {
                    2
                } else if len <= 65535 {
                    3
                } else {
                    5
                })
            }
            rmpv::Value::Binary(value) => value.len().saturating_add(if value.len() <= 255 {
                2
            } else if value.len() <= 65535 {
                3
            } else {
                5
            }),
            rmpv::Value::Array(items) => {
                stack.extend(items);
                container_header(items.len())
            }
            rmpv::Value::Map(fields) => {
                for (key, value) in fields {
                    stack.push(key);
                    stack.push(value);
                }
                container_header(fields.len())
            }
            rmpv::Value::Ext(_, _) => return None,
        };
        size = size.checked_add(bytes)?;
    }
    Some(size)
}

/// The `400 INVALID_REQUEST` answer for a request whose operation the model
/// does not declare, naming the operations it does.
///
/// Call only after the model has passed the visibility gate, so a hidden or
/// unknown model keeps its `MODEL_NOT_FOUND` answer and its capabilities are
/// never revealed. `None` (the request goes on as before) when the registry
/// has no entry for `model` or the entry declares no tasks, because the
/// gateway then has no reliable view of what the model serves.
///
/// `score` on a model with a multivector encode output is also left alone:
/// late-interaction adapters score with their own MaxSim without declaring a
/// score task, so the worker decides.
fn unsupported_operation_response(
    state: &AppState,
    endpoint: &str,
    operation: &str,
    model: &str,
    display_model: &str,
) -> Option<Response> {
    let entry = state.model_registry.get_model_info(model)?;
    let declared = entry.info_extras.declared_tasks.as_ref()?;
    if declared.iter().any(|task| task == operation) {
        return None;
    }
    if operation == "score"
        && entry
            .info_extras
            .outputs
            .iter()
            .any(|output| output == "multivector")
    {
        return None;
    }
    Some(endpoint_error_response(
        endpoint,
        StatusCode::BAD_REQUEST,
        err_code::INVALID_REQUEST,
        oai_type::INVALID_REQUEST,
        oai_code::INVALID_REQUEST,
        Some("model"),
        format!(
            "Model '{display_model}' does not support {operation}; it supports: {}",
            declared.join(", ")
        ),
    ))
}

fn validate_native_extract_pre_admission(
    state: &AppState,
    model: &str,
    items: &[rmpv::Value],
) -> Option<Response> {
    let invalid = |message: String| {
        endpoint_error_response(
            "extract",
            StatusCode::BAD_REQUEST,
            err_code::INVALID_REQUEST,
            oai_type::INVALID_REQUEST,
            oai_code::INVALID_REQUEST,
            None,
            message,
        )
    };
    if items.is_empty() {
        return Some(invalid("No items found in request body".into()));
    }
    if let Err(message) = publisher::validate_queue_request_item_count(items.len()) {
        return Some(invalid(message));
    }
    let entry = state.model_registry.get_model_info(model)?;
    if !entry
        .info_extras
        .outputs
        .iter()
        .any(|output| output == "json")
    {
        return Some(invalid("Model does not support extraction".into()));
    }
    for (index, item) in items.iter().enumerate() {
        let fields = item.as_map().expect("queue parser validates item maps");
        let text_bytes = rmpv_map_get(fields, "text")
            .and_then(rmpv::Value::as_str)
            .map_or(0, str::len);
        let metadata_bytes = rmpv_map_get(fields, "metadata")
            .filter(|value| value.as_map().is_some_and(|map| !map.is_empty()))
            .map(worker_metadata_encoded_size)
            .unwrap_or(Some(0));
        if text_bytes > state.config.max_item_text_bytes
            || metadata_bytes.is_some_and(|size| {
                text_bytes.saturating_add(size) > state.config.max_item_text_bytes
            })
        {
            return Some(invalid(format!(
                "items[{index}] text and metadata exceeds the configured byte limit"
            )));
        }
        for (field, capability) in [
            ("text", "text"),
            ("images", "image"),
            ("audio", "audio"),
            ("video", "video"),
            ("document", "document"),
        ] {
            if rmpv_map_get(fields, field).is_some_and(|value| {
                !value.is_nil()
                    && !(field == "images" && value.as_array().is_some_and(Vec::is_empty))
            }) && !entry
                .info_extras
                .inputs
                .iter()
                .any(|input| input == capability)
            {
                return Some(invalid(format!(
                    "item at index {index}: model does not support {capability} input"
                )));
            }
        }
    }
    None
}

fn validate_native_generate_pre_admission(
    state: &AppState,
    display_model: &str,
    model: &str,
    items: &[rmpv::Value],
    params: &publisher::WorkParams,
    caller_named_lora: bool,
) -> Option<Response> {
    if let Err(message) = publisher::validate_queue_request_item_count(items.len()) {
        return Some(endpoint_error_response(
            "generate",
            StatusCode::BAD_REQUEST,
            err_code::INVALID_REQUEST,
            oai_type::INVALID_REQUEST,
            oai_code::INVALID_REQUEST,
            None,
            message,
        ));
    }

    let Some(generate) = params.generate.as_ref() else {
        return Some(
            (
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "generate request requires non-empty 'prompt' and positive integer 'max_new_tokens'",
                    oai_type::INVALID_REQUEST,
                    Some("prompt"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response(),
        );
    };

    if let Some(response) = generation_token_cap_response(
        state,
        model,
        generate.max_new_tokens,
        "max_new_tokens",
        params
            .options
            .as_ref()
            .and_then(|options| options.get("profile"))
            .and_then(Value::as_str),
    ) {
        return Some(response);
    }

    if let Some(response) =
        unsupported_streaming_response(&state.model_registry, model, display_model, generate.stream)
    {
        return Some(response);
    }

    if let Some(grammar) = generate.grammar.as_ref() {
        let capabilities = state
            .model_registry
            .get_model_info(model)
            .as_ref()
            .and_then(|entry| entry.info_extras.grammar_capabilities.clone());
        if let Err(response) =
            super::grammar::check_capability(grammar, capabilities.as_deref(), display_model)
        {
            return Some(response);
        }
    }

    if let Some(requested_lora) = generate
        .lora_adapter
        .as_deref()
        .filter(|_| caller_named_lora)
    {
        if let Some(info) = state.model_registry.get_model_info(model) {
            let profile_name = params
                .options
                .as_ref()
                .and_then(|options| options.get("profile"))
                .and_then(|value| value.as_str())
                .unwrap_or("default");
            match validate_lora_for_profile(&info, profile_name, requested_lora) {
                LoraValidation::Ok => {}
                LoraValidation::UnknownProfile => {
                    return Some(
                        (
                            StatusCode::BAD_REQUEST,
                            Json(json_openai_error(
                                format!(
                                    "unknown profile '{profile_name}' for model '{display_model}'"
                                ),
                                oai_type::INVALID_REQUEST,
                                Some("profile"),
                                oai_code::INVALID_REQUEST,
                            )),
                        )
                            .into_response(),
                    );
                }
                LoraValidation::UnknownAdapter => {
                    return Some(
                        (
                            StatusCode::BAD_REQUEST,
                            Json(json_openai_error(
                                format!(
                                    "unknown lora_adapter '{requested_lora}' for model '{display_model}'"
                                ),
                                oai_type::INVALID_REQUEST,
                                Some("lora_adapter"),
                                oai_code::UNKNOWN_LORA_ADAPTER,
                            )),
                        )
                            .into_response(),
                    );
                }
            }
        }
    }

    if generate_params_have_images(generate) {
        let image_supported = state
            .model_registry
            .get_model_info(model)
            .is_some_and(|info| info.info_extras.supports_vision_generation());
        if !native_generate_image_input_allowed(Some(generate), image_supported) {
            return Some(
                (
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        format!("Model '{display_model}' does not support image input"),
                        oai_type::INVALID_REQUEST,
                        Some("images"),
                        oai_code::UNSUPPORTED_FIELD,
                    )),
                )
                    .into_response(),
            );
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
async fn queue_mode_proxy(
    state: &AppState,
    work_publisher: Arc<dyn WorkDispatcher>,
    endpoint: &str,
    requested_model: &str,
    display_model: &str,
    model: &str,
    bundle: &str,
    engine: &str,
    gpu: &str,
    pool: &str,
    admission_pool: &str,
    body_bytes: &[u8],
    preparsed: Option<(Vec<rmpv::Value>, publisher::WorkParams)>,
    is_msgpack_in: bool,
    use_msgpack_out: bool,
    token_id: &str,
    content_length: i64,
    start: Instant,
    bundle_config_hash: &str,
    model_revision: Option<&str>,
    batch_target: Option<publisher::PublishTarget>,
    require_execution_authority_v1: bool,
    prefetch_first_output: bool,
    request_extensions: &Extensions,
    physical_lane: &PhysicalLane,
) -> Response {
    // Parse body once, extract items + params (avoids double parse)
    let (items, mut params) = match preparsed {
        Some(parsed) => parsed,
        None => match parse_queue_request(body_bytes, is_msgpack_in, endpoint) {
            Ok(parsed) => parsed,
            Err(error) => return queue_parse_error_response(endpoint, error),
        },
    };

    params.require_execution_authority_v1 = require_execution_authority_v1;
    params.fallback_reason = bridged_fallback_reason(request_extensions);
    if request_extensions
        .get::<RemoteFallbackOverride>()
        .is_some_and(|RemoteFallbackOverride(plan)| plan.numerical.is_some())
    {
        let Some(admission) = matches!(endpoint, "encode" | "score")
            .then(|| bridged_numerical_admission(request_extensions, batch_target.as_ref()))
            .flatten()
        else {
            let mut response = endpoint_error_response(
                endpoint,
                StatusCode::SERVICE_UNAVAILABLE,
                err_code::QUEUE_UNAVAILABLE,
                oai_type::SERVER_ERROR,
                oai_code::TRANSPORT_FAILURE,
                None,
                "No current worker can verify the numerical admission",
            );
            response
                .headers_mut()
                .insert("retry-after", HeaderValue::from_static("5"));
            return response;
        };
        params.numerical_admission_sha256 = Some(admission);
    }

    if let Some(response) = queue_items_error(endpoint, &items) {
        return response;
    }

    // The LoRA an alias selects was checked when it was selected.
    let alias_lora_source = request_extensions.get::<AliasLoraSource>();
    if alias_lora_source.is_none() && matches!(endpoint, "encode" | "extract" | "score") {
        if let Some(refusal) = undeclared_lora_refusal(
            state,
            endpoint,
            model,
            display_model,
            params.options.as_ref(),
        ) {
            return refusal;
        }
    }

    // Generate has its own publish + result-collection path
    // (streaming chunk aggregation instead of one-shot WorkResult fan-in).
    if endpoint == "generate" {
        // Take an Arc clone so the cancel-on-drop guard can outlive the
        // borrow checker without a 'static lifetime tangle.
        let Some(work_publisher_arc) = state.work_publisher.clone() else {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json_openai_error(
                    "Rust gateway is queue-only, but NATS JetStream is unavailable",
                    oai_type::SERVER_ERROR,
                    None,
                    oai_code::TRANSPORT_FAILURE,
                )),
            )
                .into_response();
        };
        if params.generate.as_ref().is_some_and(|params| params.stream) {
            return super::sse::build_sse_response(super::sse::SseParams {
                prefetch_first_output,
                local_serving_model: FallbackAttempt::defer_local_stream(request_extensions),
                state,
                work_publisher: work_publisher_arc,
                physical_lane: physical_lane.clone(),
                requested_model: requested_model.to_string(),
                model: display_model.to_string(),
                dispatch_model: model.to_string(),
                bundle: bundle.to_string(),
                engine: engine.to_string(),
                gpu: gpu.to_string(),
                pool: pool.to_string(),
                admission_pool: admission_pool.to_string(),
                bundle_config_hash: bundle_config_hash.to_string(),
                work_params: params,
                endpoint: super::sse::SseEndpoint::Generate,
                route: route_kind(request_extensions),
            })
            .await;
        }
        return queue_mode_streaming_generate(
            state,
            work_publisher_arc,
            physical_lane,
            requested_model,
            display_model,
            model,
            bundle,
            engine,
            gpu,
            pool,
            admission_pool,
            bundle_config_hash,
            model_revision,
            &params,
            use_msgpack_out,
            token_id,
            content_length,
            start,
            route_kind(request_extensions),
        )
        .await;
    }

    let publish_start = Instant::now();
    let target = batch_target.unwrap_or_else(|| publisher::PublishTarget::Pool {
        pool: pool.to_string(),
        machine_profile: gpu.to_string(),
        bundle: bundle.to_string(),
        model: model.to_string(),
    });
    let direct_batch_fallback =
        matches!(target, publisher::PublishTarget::Worker { .. }) && endpoint != "generate";
    let (request_id, rx, durability) = match Arc::clone(&work_publisher)
        .publish_work(
            target,
            admission_pool,
            endpoint,
            model,
            display_model,
            engine,
            bundle_config_hash,
            items,
            &params,
        )
        .await
    {
        Ok(r) => r,
        Err(e) => {
            error!(error = %e, "failed to publish work");
            let lower = e.to_string().to_lowercase();
            if let Some(response) = dispatch_rejection_response(endpoint, &e) {
                if matches!(e, DispatchError::Backpressure(_)) {
                    telemetry::record_rejected_request(
                        state.demand_tracker.as_ref(),
                        physical_lane,
                        "backpressure",
                    );
                    state.demand_tracker.record(physical_lane);
                }
                return response;
            }
            if lower.contains("score request missing query item") {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json_detail(err_code::INVALID_REQUEST, e.to_string())),
                )
                    .into_response();
            }

            if lower.contains("no consumers") {
                telemetry::record_rejected_request(
                    state.demand_tracker.as_ref(),
                    physical_lane,
                    "no_consumers",
                );
                let estimate = ProvisioningEstimate::new(
                    state,
                    vec![lane_wake_target(pool, gpu, bundle, model)],
                    route_kind(request_extensions),
                );
                return build_provisioning_response_for_surface(
                    requested_model,
                    estimate,
                    provisioning_surface_for_endpoint(endpoint),
                );
            }

            let mut response = (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json_detail(
                    err_code::QUEUE_UNAVAILABLE,
                    format!("Queue publish failed: {}", e),
                )),
            )
                .into_response();

            if let Some(retry_after) = record_publish_failure(state, physical_lane, &lower) {
                response.headers_mut().insert(
                    HeaderName::from_static("retry-after"),
                    HeaderValue::from_static(retry_after),
                );
            }

            response.headers_mut().insert(
                HeaderName::from_static("x-sie-version"),
                HeaderValue::from_static(GATEWAY_VERSION),
            );
            response.headers_mut().insert(
                HeaderName::from_static("x-sie-server-version"),
                HeaderValue::from_static(GATEWAY_VERSION),
            );
            return response;
        }
    };
    let mut abandonment_guard =
        PendingWorkAbandonGuard::new(Arc::clone(&work_publisher), request_id.clone());

    if direct_batch_fallback {
        if let Some(work_publisher_arc) = state.work_publisher.clone() {
            work_publisher_arc.spawn_batch_direct_fallback(
                request_id.clone(),
                batch_direct_fallback_delay(state.config.request_timeout),
            );
        }
    }
    let publish_elapsed = publish_start.elapsed();
    let mut durability_completion = monitor_dispatch_durability(
        Arc::clone(&state.demand_tracker),
        physical_lane.clone(),
        durability,
        Arc::clone(
            state
                .work_publisher
                .as_ref()
                .expect("queue-mode publisher checked before dispatch"),
        ),
        request_id.clone(),
        PendingDispatchKind::Result,
    );
    tracing::Span::current().record("sie.publish_ms", publish_elapsed.as_millis() as i64);

    // Wait for results (use configured request_timeout instead of hardcoded 300s).
    // Preserve fractional env values instead of truncating them through `as u64`.
    let timeout = timeout_from_secs(state.config.request_timeout.max(0.001));
    let timeout_secs = timeout.as_secs_f64();
    let wait_start = Instant::now();
    let wait_deadline = tokio::time::Instant::now() + timeout;
    let mut result_rx = rx;
    let mut buffered_results = None;
    let mut durability_confirmed = false;
    let mut results = loop {
        tokio::select! {
            biased;
            completion = &mut durability_completion, if !durability_confirmed => {
                match completion {
                    Ok(Ok(())) => {
                        durability_confirmed = true;
                        if let Some(results) = buffered_results.take() {
                            break results;
                        }
                    }
                    Ok(Err(error)) => {
                        telemetry::record_queue_result_wait(
                            endpoint,
                            telemetry::QueueResultOutcome::DurabilityError,
                            wait_start.elapsed(),
                        );
                        return endpoint_error_response(
                            endpoint,
                            StatusCode::SERVICE_UNAVAILABLE,
                            err_code::QUEUE_UNAVAILABLE,
                            oai_type::SERVER_ERROR,
                            oai_code::TRANSPORT_FAILURE,
                            None,
                            format!("Queue durability confirmation failed: {error}"),
                        );
                    }
                    Err(_) => {
                        telemetry::record_queue_result_wait(
                            endpoint,
                            telemetry::QueueResultOutcome::DurabilityError,
                            wait_start.elapsed(),
                        );
                        return endpoint_error_response(
                            endpoint,
                            StatusCode::SERVICE_UNAVAILABLE,
                            err_code::QUEUE_UNAVAILABLE,
                            oai_type::SERVER_ERROR,
                            oai_code::TRANSPORT_FAILURE,
                            None,
                            "Queue durability monitor stopped before completion",
                        );
                    }
                }
            }
            result = &mut result_rx, if buffered_results.is_none() => {
                match result {
                    Ok(results) if durability_confirmed => break results,
                    Ok(results) => buffered_results = Some(results),
                    Err(_) => {
                        telemetry::record_queue_result_wait(
                            endpoint,
                            telemetry::QueueResultOutcome::ChannelClosed,
                            wait_start.elapsed(),
                        );
                        return (
                            StatusCode::GATEWAY_TIMEOUT,
                            Json(json_detail(
                                err_code::GATEWAY_TIMEOUT,
                                "Result channel closed",
                            )),
                        )
                            .into_response();
                    }
                }
            }
            _ = tokio::time::sleep_until(wait_deadline) => {
                telemetry::record_queue_result_wait(
                    endpoint,
                    telemetry::QueueResultOutcome::Timeout,
                    wait_start.elapsed(),
                );
                // The gateway accepted and published work, but no worker result
                // arrived before the request deadline. This is not the same signal
                // as worker-emitted MODEL_LOADING: under heavy load it usually
                // means queue/head-of-line delay or a lost NATS Core result, and
                // reporting it as MODEL_LOADING hides the real bottleneck.
                telemetry::record_rejected_request(
                    state.demand_tracker.as_ref(),
                    physical_lane,
                    "upstream_result_timeout",
                );
                let mut response = build_queue_result_timeout_response(model, timeout_secs);
                if buffered_results.is_none() {
                    response.extensions_mut().insert(UnansweredBeforeDeadline);
                }
                return response;
            }
        }
    };
    abandonment_guard.defuse();
    let wait_elapsed = wait_start.elapsed();
    telemetry::record_queue_result_wait(
        endpoint,
        if results.iter().any(|result| result.success) {
            telemetry::QueueResultOutcome::Success
        } else {
            telemetry::QueueResultOutcome::WorkerError
        },
        wait_elapsed,
    );

    let elapsed = start.elapsed();
    let use_msgpack = use_msgpack_out;

    if let Some(AliasLoraSource(source)) = alias_lora_source {
        for error in results
            .iter_mut()
            .filter_map(|result| result.error.as_mut())
        {
            *error = error.replace(source.as_str(), "the alias's LoRA adapter");
        }
    }
    let errors: Vec<&publisher::WorkResult> = results.iter().filter(|r| !r.success).collect();
    // A whole batch answers every item in its slot, a failed one as its error,
    // and its caller decides the request from all of them at once.
    let whole_batch =
        request_extensions.get::<WholeBatch>().is_some() && !use_msgpack && !errors.is_empty();

    // A result that cannot fit the negotiated NATS payload ceiling means the
    // response is incomplete. Reject the whole request even when sibling items
    // succeeded; returning a shortened 200 would silently break positional and
    // id correspondence for multi-item encode calls.
    if let Some(oversized) = (!whole_batch)
        .then(|| result_payload_too_large_error(&results))
        .flatten()
    {
        let message = oversized
            .error
            .as_deref()
            .unwrap_or("Encoded worker result exceeds the transport limit");
        return build_result_payload_too_large_response(endpoint, message);
    }
    if !whole_batch && result_transport_failure_error(&results).is_some() {
        return build_result_transport_failure_response(endpoint);
    }

    // Assemble response matching Python's envelope: {"model": "...", "items": [...]}
    let successful: Vec<&publisher::WorkResult> = results.iter().filter(|r| r.success).collect();
    // A compatibility route renders one answer per input, and a partial result
    // here has failed items. They answer in their slots, as a whole batch does,
    // so the route can name the input that failed instead of seeing fewer items.
    let compat_partial = !whole_batch
        && !use_msgpack
        && !errors.is_empty()
        && !successful.is_empty()
        && route_kind(request_extensions) == RouteKind::Compatibility;

    // Input validation is request-wide: returning a partial 200 after one
    // malformed item would hide the caller-fixable error and make native and
    // local execution disagree. Only a homogeneous INVALID_INPUT failure set
    // is translated; mixed worker failures retain the existing error handling.
    // A compatibility route refuses it as the first failed input instead.
    if let Some(message) = (!whole_batch)
        .then(|| unanimous_worker_error_message(&errors, INVALID_INPUT_ERROR_CODE))
        .flatten()
    {
        telemetry::record_rejected_request(
            state.demand_tracker.as_ref(),
            physical_lane,
            "invalid_input",
        );
        if !compat_partial {
            return build_invalid_input_response(&message);
        }
    }

    if successful.is_empty() && !errors.is_empty() && !whole_batch {
        if let Some(code) = unanimous_client_error_code(&errors) {
            let first_msg = errors
                .first()
                .and_then(|result| result.error.as_deref())
                .unwrap_or("Worker rejected invalid input");
            let openai_code = if code == "unsupported_field" {
                oai_code::UNSUPPORTED_FIELD
            } else {
                oai_code::INVALID_REQUEST
            };
            return endpoint_error_response(
                endpoint,
                StatusCode::BAD_REQUEST,
                err_code::INVALID_REQUEST,
                oai_type::INVALID_REQUEST,
                openai_code,
                None,
                first_msg,
            );
        }

        if errors
            .iter()
            .all(|r| r.error_code.as_deref() == Some(MODEL_LOAD_FAILED_ERROR_CODE))
        {
            return build_model_load_failed_response();
        }
        // An admitted remote attempt refused by its worker's admission check,
        // which happens when the admission changed after this gateway checked
        // it. Like an upstream that cannot serve now, it is retryable, and on
        // a fallback route the held local refusal replaces it.
        if params.numerical_admission_sha256.is_some()
            && errors
                .iter()
                .all(|r| r.error_code.as_deref() == Some(INFERENCE_ERROR_ERROR_CODE))
        {
            let retry_after = longest_worker_retry_after(&errors).map_or_else(
                || QUEUE_FULL_RETRY_AFTER.to_string(),
                |seconds| seconds.to_string(),
            );
            return service_unavailable_with_code(
                INFERENCE_ERROR_ERROR_CODE,
                errors
                    .first()
                    .and_then(|r| r.error.as_deref())
                    .unwrap_or("The remote profile cannot serve this request now"),
                &retry_after,
            );
        }
        // Translate retryable worker error codes into the SDK-expected 503
        // contract. Without this every per-item failure surfaced as 500
        // ``all_items_failed`` and the SDK retry path never engaged. We
        // require a *unanimous* code across all failed items so we don't
        // mis-translate a mixed batch (e.g. one item OOM, another invalid
        // input) — only homogeneous, unambiguous cases get retried.
        if let Some(code) = unanimous_retryable_error_code(&errors) {
            let first_msg = errors
                .first()
                .and_then(|r| r.error.as_deref())
                .unwrap_or("Worker reported a retryable error");
            return build_retryable_error_response(
                code,
                first_msg,
                longest_worker_retry_after(&errors),
            );
        }
        if let Some((status, code)) = unanimous_terminal_client_error(&errors) {
            let first_msg = errors
                .first()
                .and_then(|r| r.error.as_deref())
                .unwrap_or("Worker rejected the request");
            return build_terminal_client_error_response(status, code, first_msg);
        }

        let error_details: Vec<serde_json::Value> = errors
            .iter()
            .map(|r| {
                let mut entry = json!({"item_index": r.item_index, "error": r.error});
                // Surface the per-item ``error_code`` for observability —
                // useful when a mixed batch lands here (some
                // RESOURCE_EXHAUSTED, some genuine inference errors).
                if let Some(code) = r.error_code.as_deref() {
                    entry["code"] = json!(code);
                }
                entry
            })
            .collect();
        // 2026-07-15 cold-start investigation: retryable codes (MODEL_LOADING
        // et al.) correctly 503 above, so reaching this 500 means a unanimous
        // NON-retryable worker code (or a mixed batch) that was previously
        // invisible in logs — name it so the next occurrence is diagnosable.
        // Log-only: worker-emitted codes are an unbounded set, so folding
        // them into the bounded reject-metric reason label would risk
        // cardinality; the label stays the static "all_items_failed".
        let unanimous_code = errors
            .first()
            .and_then(|r| r.error_code.as_deref())
            .filter(|first| {
                errors
                    .iter()
                    .all(|r| r.error_code.as_deref() == Some(first))
            });
        warn!(
            request_id = %request_id,
            model = %model,
            error_code = unanimous_code.unwrap_or("<mixed>"),
            failed_items = errors.len(),
            first_error = errors.first().and_then(|r| r.error.as_deref()).unwrap_or(""),
            "all items failed (500 all_items_failed)"
        );
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "all_items_failed", "details": error_details})),
        )
            .into_response();
    }

    let status: u16 = 200;

    let resp_body = if whole_batch || compat_partial {
        whole_batch_body(display_model, &results, &successful)
    } else {
        build_queue_success_body(endpoint, display_model, &successful, use_msgpack)
    };

    // §10 spine: emit at INFO so there is ONE greppable per-request success line
    // (carrying request_id) at the prod default RUST_LOG=info — the log anchor
    // that pairs with the linked gateway↔lane trace. Error/early-return paths
    // already log at info/warn; this closes the success path.
    info!(
        request_id = %request_id,
        endpoint = endpoint,
        model = %model,
        status = status,
        latency_ms = elapsed.as_millis(),
        "queue mode response"
    );

    // `REQUEST_COUNT` and `REQUEST_LATENCY` are now emitted by
    // `middleware::metrics::MetricsLayer` for *every* response on the
    // inference routes, including early returns (404, 413, 503, 504,
    // provisioning, ...). Do not re-emit them here or the success
    // path would be double-counted. The worker-registry per-request
    // bookkeeping stays — it is independent of Prometheus.
    state.registry.record_request("queue").await;

    emit_audit_log(AuditEntry {
        event: "proxy_request".to_string(),
        method: "POST".to_string(),
        endpoint: endpoint.to_string(),
        status,
        token_id: token_id.to_string(),
        model: model.to_string(),
        pool: pool.to_string(),
        gpu: gpu.to_string(),
        worker: format!("queue:{}", request_id),
        latency_ms: elapsed.as_millis() as u64,
        body_bytes: content_length,
    });

    let content_type = if use_msgpack {
        "application/x-msgpack"
    } else {
        "application/json"
    };

    let mut response = Response::builder()
        .status(StatusCode::from_u16(status).unwrap_or(StatusCode::OK))
        .body(Body::from(resp_body))
        .unwrap();
    response.headers_mut().insert(
        HeaderName::from_static("content-type"),
        HeaderValue::from_static(content_type),
    );
    response.headers_mut().insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    response.headers_mut().insert(
        HeaderName::from_static("x-sie-server-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    insert_model_revision_header(
        response.headers_mut(),
        model_revision,
        bundle_config_hash,
        &successful,
    );
    insert_execution_identity_header(response.headers_mut(), &successful);
    insert_execution_binding_header(response.headers_mut(), &successful);
    response.headers_mut().insert(
        HeaderName::from_static("x-sie-request-id"),
        HeaderValue::from_str(&request_id).unwrap_or_else(|_| HeaderValue::from_static("")),
    );
    insert_duration_header(
        response.headers_mut(),
        "x-queue-publish-time",
        publish_elapsed,
    );
    insert_duration_header(response.headers_mut(), "x-queue-wait-time", wait_elapsed);
    insert_queue_worker_timing_headers(response.headers_mut(), &successful);
    let worker_tag = format!("queue:{}", request_id);
    if let Ok(val) = HeaderValue::from_str(&worker_tag) {
        response
            .headers_mut()
            .insert(HeaderName::from_static("x-sie-worker"), val);
    }
    response
}

/// RAII guard for non-streaming queue work. A normal result defuses it; timeout
/// and result-channel failure call [`Self::abandon`] explicitly, while an HTTP
/// task drop reaches the same path through [`Drop`]. Collector removal is
/// synchronous so late results and the direct-fallback timer lose the race
/// immediately. The Core NATS tombstone and exact-key offload cleanup run in a
/// detached task so a storage delete cannot delay the timeout response.
struct PendingWorkAbandonGuard {
    publisher: Arc<dyn WorkDispatcher>,
    request_id: String,
    defused: bool,
}

impl PendingWorkAbandonGuard {
    fn new(publisher: Arc<dyn WorkDispatcher>, request_id: String) -> Self {
        Self {
            publisher,
            request_id,
            defused: false,
        }
    }

    fn defuse(&mut self) {
        self.defused = true;
    }

    fn abandon(&mut self) {
        if self.defused {
            return;
        }
        self.defused = true;
        if !self.publisher.begin_work_abandonment(&self.request_id) {
            return;
        }

        let publisher = Arc::clone(&self.publisher);
        let request_id = self.request_id.clone();
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn(async move {
                    publisher.finish_work_abandonment(&request_id).await;
                });
            }
            Err(_) => {
                // Collector/result-chunk memory is already released. Any
                // tracked offload remains eligible for the ordinary orphan
                // reconcile when a runtime is available again.
                debug!(
                    request_id = %request_id,
                    "runtime unavailable while finishing abandoned work"
                );
            }
        }
    }
}

impl Drop for PendingWorkAbandonGuard {
    fn drop(&mut self) {
        self.abandon();
    }
}

/// RAII guard that fires a streaming cancel signal when dropped without
/// being defused. The HTTP handler defuses it on every normal exit (terminal
/// chunk received, worker error surfaced, timeout fired) — leaving only
/// the client-disconnect / axum task-abort path to trigger the cancel
/// (axum drops the handler task when the connection closes).
pub(crate) struct StreamCancelGuard {
    publisher: Arc<dyn WorkDispatcher>,
    request_id: String,
    defused: bool,
}

impl StreamCancelGuard {
    pub(crate) fn new(publisher: Arc<dyn WorkDispatcher>, request_id: String) -> Self {
        Self {
            publisher,
            request_id,
            defused: false,
        }
    }

    pub(crate) fn defuse(mut self) {
        self.defused = true;
    }
}

impl Drop for StreamCancelGuard {
    fn drop(&mut self) {
        if self.defused {
            return;
        }
        let observed_first_chunk = self.publisher.stream_observed_first_chunk(&self.request_id);
        let reason = if observed_first_chunk {
            telemetry::GenerationEventReason::MidStream
        } else {
            telemetry::GenerationEventReason::BeforeFirstChunk
        };
        telemetry::record_generation_event(
            telemetry::GenerationEvent::Cancellation,
            reason,
            telemetry::GenerationEventOutcome::Cancelled,
        );
        // Drop is synchronous; spawn a detached task to emit the cancel
        // signal and clean up the collector. Both are best-effort.
        //
        // ``tokio::spawn`` panics if no runtime is set for the current
        // thread, which can happen when guards are dropped during
        // graceful shutdown (after the runtime has been torn down) or
        // when a guard escapes into a thread without a runtime handle.
        // Use ``Handle::try_current`` so the panic becomes a no-op +
        // synchronous cleanup instead of a process-killing unwind.
        let publisher = Arc::clone(&self.publisher);
        let request_id = self.request_id.clone();
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn(async move {
                    publisher.publish_cancel(&request_id).await;
                    publisher.drop_pending_stream(&request_id);
                });
            }
            Err(_) => {
                // No runtime — at minimum drop the collector entry so
                // the pending_streams map does not leak across reload.
                publisher.drop_pending_stream(&request_id);
            }
        }
    }
}

/// Streaming generate path: publish via streaming + await aggregated outcome.
///
/// Unlike the batch path, this function does not fan out items or wait on
/// a ``Vec<WorkResult>``: it installs a per-request streaming collector,
/// publishes one work envelope, and awaits a single ``StreamOutcome``
/// fired by the inbox handler when a terminal chunk arrives.
///
/// Phase E additions: a RAII [`StreamCancelGuard`] is installed for the
/// duration of the wait. If the future is dropped (axum aborts the task
/// when the HTTP client disconnects) the guard fires a cancel signal on
/// ``cancel.{router_id}.{request_id}`` and records the cancellation
/// metric. The guard is defused once a terminal outcome is received
/// (or an error is being returned) so a normal completion path does
/// not produce a spurious cancel.
/// Build an error response in the envelope appropriate for ``endpoint``.
///
/// Endpoints that use the OpenAI envelope (``generate``, ``chat``) get
/// the OpenAI-compatible ``{error:{message,type,param,code}}`` shape; everything
/// else keeps the legacy ``{detail:{code,message}}`` shape so existing
/// SDK error-parsing paths are unaffected. The
/// :func:`json_detail`-shaped sites that survive this slice live behind
/// :func:`endpoint_error_response`.
fn endpoint_uses_openai_envelope(endpoint: &str) -> bool {
    matches!(endpoint, "generate" | "chat")
}

fn endpoint_error_response(
    endpoint: &str,
    status: StatusCode,
    legacy_code: &'static str,
    openai_type: &'static str,
    openai_code: &'static str,
    param: Option<&str>,
    message: impl Into<String>,
) -> Response {
    let msg = message.into();
    if endpoint_uses_openai_envelope(endpoint) {
        (
            status,
            Json(json_openai_error(msg, openai_type, param, openai_code)),
        )
            .into_response()
    } else {
        (status, Json(json_detail(legacy_code, msg))).into_response()
    }
}

/// Bind a verified contract to one fresh eligible worker; never use a pool subject.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn execution_authority_target(
    state: &AppState,
    model: &str,
    pool: &str,
    machine_profile: &str,
    bundle: &str,
    hash: &str,
    admission_pool: &str,
    numerical: Option<&crate::state::worker_registry::NumericalPin<'_>>,
) -> Result<publisher::PublishTarget, Box<Response>> {
    if !publisher::PublishTarget::verified_model_is_unambiguous(model)
        || !state
            .work_publisher
            .as_ref()
            .is_some_and(|publisher| publisher.supports_execution_authority_v1())
    {
        let mut response = endpoint_error_response(
            "generate",
            StatusCode::SERVICE_UNAVAILABLE,
            err_code::QUEUE_UNAVAILABLE,
            oai_type::SERVER_ERROR,
            oai_code::TRANSPORT_FAILURE,
            None,
            "The dispatch transport cannot verify local execution",
        );
        response
            .headers_mut()
            .insert("retry-after", axum::http::HeaderValue::from_static("5"));
        return Err(Box::new(response));
    }
    let admitted = state
        .pool_manager
        .admitted_worker_names_for_capped_lane(admission_pool, machine_profile, bundle)
        .await;
    if let Some(worker_id) = state.registry.execution_authority_worker(
        model,
        pool,
        machine_profile,
        bundle,
        hash,
        admitted.as_ref(),
        numerical,
    ) {
        return Ok(publisher::PublishTarget::VerifiedWorker {
            pool: pool.to_string(),
            machine_profile: machine_profile.to_string(),
            bundle: bundle.to_string(),
            model: model.to_string(),
            worker_id,
            numerical_admission: numerical.is_some(),
        });
    }
    let mut response = endpoint_error_response(
        "generate",
        StatusCode::SERVICE_UNAVAILABLE,
        err_code::QUEUE_UNAVAILABLE,
        oai_type::SERVER_ERROR,
        oai_code::TRANSPORT_FAILURE,
        None,
        "No current worker can verify local execution",
    );
    response
        .headers_mut()
        .insert("retry-after", axum::http::HeaderValue::from_static("5"));
    Err(Box::new(response))
}

/// `X-SIE-Remote: forbid` needs verified local dispatch only for a model that
/// routing could send to a remote profile; ordinary dispatch of any other
/// model is local.
fn forbid_requires_execution_authority(state: &AppState, headers: &HeaderMap, model: &str) -> bool {
    remote_forbidden(headers).unwrap_or(false) && state.model_registry.has_remote_route(model)
}

/// Refuse egress against the same serving snapshot as the pinned work hash.
fn remote_control_response(
    endpoint: &str,
    headers: &axum::http::HeaderMap,
    served_by: Option<&crate::types::model::ServedBy>,
    execution_hash: &str,
) -> Option<Response> {
    let refusal = match remote_forbidden(headers) {
        Ok(false) => return None,
        Err(message) => (
            StatusCode::BAD_REQUEST,
            INVALID_INPUT_ERROR_CODE,
            oai_type::INVALID_REQUEST,
            oai_code::INVALID_REQUEST,
            message,
        ),
        Ok(true) => match served_by {
            Some(crate::types::model::ServedBy::Local) if !execution_hash.is_empty() => {
                return None
            }
            Some(crate::types::model::ServedBy::Remote { .. }) => (
                StatusCode::BAD_REQUEST,
                INVALID_INPUT_ERROR_CODE,
                oai_type::INVALID_REQUEST,
                oai_code::INVALID_REQUEST,
                "X-SIE-Remote: forbid refuses the selected remote profile",
            ),
            _ => (
                StatusCode::SERVICE_UNAVAILABLE,
                err_code::QUEUE_UNAVAILABLE,
                oai_type::SERVER_ERROR,
                oai_code::TRANSPORT_FAILURE,
                "Local serving cannot be verified while model configuration converges",
            ),
        },
    };
    let mut response = endpoint_error_response(
        endpoint,
        refusal.0,
        refusal.1,
        refusal.2,
        refusal.3,
        Some("X-SIE-Remote"),
        refusal.4,
    );
    if refusal.0 == StatusCode::SERVICE_UNAVAILABLE {
        response
            .headers_mut()
            .insert("retry-after", axum::http::HeaderValue::from_static("5"));
    }
    Some(response)
}

pub(crate) fn invalid_remote_header_response(
    endpoint: &str,
    headers: &axum::http::HeaderMap,
) -> Option<Response> {
    remote_forbidden(headers).err().map(|message| {
        endpoint_error_response(
            endpoint,
            StatusCode::BAD_REQUEST,
            INVALID_INPUT_ERROR_CODE,
            oai_type::INVALID_REQUEST,
            oai_code::INVALID_REQUEST,
            Some("X-SIE-Remote"),
            message,
        )
    })
}

fn dispatch_rejection_response(endpoint: &str, error: &DispatchError) -> Option<Response> {
    let mut response = match error {
        DispatchError::PayloadTooLarge(error) => endpoint_error_response(
            endpoint,
            StatusCode::PAYLOAD_TOO_LARGE,
            err_code::PAYLOAD_TOO_LARGE,
            oai_type::INVALID_REQUEST,
            oai_code::INVALID_REQUEST,
            None,
            error.message(),
        ),
        DispatchError::InvalidInput(error) => endpoint_error_response(
            endpoint,
            StatusCode::BAD_REQUEST,
            err_code::INVALID_REQUEST,
            oai_type::INVALID_REQUEST,
            oai_code::INVALID_REQUEST,
            None,
            error.message(),
        ),
        DispatchError::Backpressure(error) => endpoint_error_response(
            endpoint,
            StatusCode::SERVICE_UNAVAILABLE,
            err_code::QUEUE_UNAVAILABLE,
            oai_type::SERVER_ERROR,
            oai_code::TRANSPORT_FAILURE,
            None,
            error.message(),
        ),
        DispatchError::Other(_) => return None,
    };
    if matches!(error, DispatchError::Backpressure(_)) {
        response.headers_mut().insert(
            HeaderName::from_static("retry-after"),
            HeaderValue::from_static(BACKPRESSURE_RETRY_AFTER),
        );
    }
    Some(response)
}

/// Result of a streaming-generate driver run, handed back to the
/// endpoint-specific caller.
///
/// Both ``/v1/generate/{model}`` and ``/v1/chat/completions`` go through
/// the same publish → timeout-supervised wait → cancel-guarded outcome
/// pipeline. They only differ in:
///
/// * the success-body envelope (SIE-native vs OpenAI ``chat.completion``)
/// * the audit-log ``endpoint`` field
///
/// — neither of which affects the streaming machinery itself. The
/// caller pattern-matches on this and produces the final
/// :class:`axum::response::Response`.
pub(crate) struct StreamingDriverOk {
    pub outcome: crate::queue::streaming::StreamOutcome,
    pub request_id: String,
    pub publish_elapsed: Duration,
    pub wait_elapsed: Duration,
}

/// Failure modes for :func:`run_streaming_generate`. Each carries the
/// metadata the caller needs to build an HTTP error in its own envelope
/// shape (SIE-native ``json_detail`` or OpenAI ``json_openai_error``).
pub(crate) enum StreamingDriverErr {
    /// JetStream publish failed before any work item left the gateway.
    /// ``error`` is the lowercased publisher message; ``retry_after`` is
    /// the recommended ``Retry-After`` header value when applicable
    /// (``backpressure`` case).
    PublishFailed {
        message: String,
        retry_after: Option<&'static str>,
    },
    /// The publish found no capacity ready on the lane (``no consumers``):
    /// a ``503 PROVISIONING`` answer for the model the caller sent.
    Provisioning {
        requested_model: String,
        estimate: ProvisioningEstimate,
    },
    /// Initial publish submission returned, but the transport later rejected
    /// or abandoned its durable-acceptance acknowledgement.
    DurabilityFailed { message: String },
    /// The result channel was dropped before any chunk arrived (worker
    /// reset, gateway shutting down, …). Maps to 504 Gateway Timeout.
    ResultChannelClosed,
    /// One of the three streaming generation timeouts fired. ``kind`` is
    /// ``"first_chunk"`` | ``"inter_chunk"`` | ``"overall"``; ``answered``
    /// says whether any output arrived before it.
    Timeout { kind: &'static str, answered: bool },
    /// Worker emitted a terminal chunk with ``error`` populated. The
    /// caller chooses the wire status/code mapping; message, parameter,
    /// and retry metadata are bounded at the worker trust boundary.
    WorkerError {
        code: String,
        message: String,
        param: Option<String>,
        retry_after_s: Option<u16>,
        reason: Option<UpstreamFailureReason>,
        request_id: String,
        attempt_id: String,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FirstChunkDeadlineAction {
    RepublishToPool,
    WaitForOverall,
    SurfaceTimeout,
}

pub(crate) fn first_chunk_deadline_action(
    supports_pool_republish: bool,
    was_direct_dispatched: bool,
    republish_already_attempted: bool,
    single_consumer_lane_at_dispatch: bool,
    dispatcher: &dyn WorkDispatcher,
    request_id: &str,
) -> FirstChunkDeadlineAction {
    if !supports_pool_republish {
        return FirstChunkDeadlineAction::WaitForOverall;
    }
    if was_direct_dispatched && !republish_already_attempted && !single_consumer_lane_at_dispatch {
        return if dispatcher.claim_first_chunk_pool_republish(request_id) {
            FirstChunkDeadlineAction::RepublishToPool
        } else {
            FirstChunkDeadlineAction::WaitForOverall
        };
    }
    if was_direct_dispatched && !republish_already_attempted && single_consumer_lane_at_dispatch {
        return FirstChunkDeadlineAction::WaitForOverall;
    }
    FirstChunkDeadlineAction::SurfaceTimeout
}

/// Streaming driver: publish a generate work item, wait
/// for a terminal aggregated :class:`StreamOutcome` under the three-tier
/// timeout taxonomy, and propagate cancel signals on client disconnect.
///
/// Endpoint-specific concerns — success-body shape, audit-log
/// labelling, error-envelope choice — live in the caller.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_streaming_generate(
    state: &AppState,
    work_publisher: Arc<dyn WorkDispatcher>,
    physical_lane: &PhysicalLane,
    // The model as the caller sent it, which a provisioning answer names.
    requested_model: &str,
    // DISPLAY id (the resolved model) — drives metric labels + the cancel
    // guard. ``dispatch_model`` below is the id actually published to NATS /
    // the work item (the grammar ``:no-spec`` variant when routing fired);
    // they are equal for non-routed requests. See ``route_grammar_to_profile``.
    model: &str,
    dispatch_model: &str,
    bundle: &str,
    engine: &str,
    gpu: &str,
    pool: &str,
    admission_pool: &str,
    bundle_config_hash: &str,
    params: &publisher::WorkParams,
    route: RouteKind,
) -> Result<StreamingDriverOk, StreamingDriverErr> {
    let publish_start = Instant::now();
    // Resolve the routing key, build the pressure-aware routing snapshot,
    // pick a worker. Falls back to pool publish when:
    // - generate params are absent (caller will surface a 400).
    // - the resolved key has no hash (no routing_key / prompt_cache_key
    //   / prompt — should be rare; pool round-robin is the right default).
    // - the ring is empty (no eligible workers loaded for this model/pool).
    //
    let resolved_key = match params.generate.as_ref() {
        Some(g) => crate::routing::key::resolve_from_generate(g),
        None => crate::routing::key::RoutingKeyResolved {
            hash: None,
            source: crate::routing::key::KeySource::None,
            #[cfg(feature = "raw-routing-logs")]
            raw_for_debug: None,
        },
    };
    // Short-circuit when the key resolution yielded nothing to hash
    // with. There's no point building the ring snapshot or invoking
    // HRW: the pick would always be `None` and the fallback reason
    // would be ambiguous. Label this case `no_key` so operators can
    // distinguish it from capacity/health-driven fallbacks. We also
    // skip the gauge update here — the ring isn't consulted, so
    // recording a size for it would be misleading.
    let (target, pool_fallback_lane_worker_count) = if params.require_execution_authority_v1 {
        let target = execution_authority_target(
            state,
            dispatch_model,
            pool,
            gpu,
            bundle,
            bundle_config_hash,
            admission_pool,
            None,
        )
        .await
        .map_err(|_| StreamingDriverErr::PublishFailed {
            message: "No current worker can verify local execution".into(),
            retry_after: Some("5"),
        })?;
        (target, 0)
    } else if resolved_key.hash.is_none() {
        (
            publisher::PublishTarget::Pool {
                pool: pool.to_string(),
                machine_profile: gpu.to_string(),
                bundle: bundle.to_string(),
                model: dispatch_model.to_string(),
            },
            0,
        )
    } else {
        let admitted_worker_names = state
            .pool_manager
            .admitted_worker_names_for_capped_lane(admission_pool, gpu, bundle)
            .await;
        let fallback_lane_worker_count = state.registry.pool_fallback_lane_worker_count(
            pool,
            gpu,
            bundle,
            bundle_config_hash,
            admitted_worker_names.as_ref(),
        );
        let ring = state.registry.ring_snapshot_for_admitted(
            dispatch_model,
            pool,
            gpu,
            bundle,
            bundle_config_hash,
            admitted_worker_names.as_ref(),
        );
        let picked = crate::routing::pick_worker(&ring, &resolved_key);
        match picked {
            Some(worker_id) => {
                tracing::debug!(
                    model = %model,
                    pool = %pool,
                    worker_id = %worker_id,
                    key = %crate::routing::fmt_key_hash(resolved_key.hash.unwrap_or(0)),
                    source = resolved_key.source.as_label(),
                    "pressure-aware worker pick"
                );
                (
                    publisher::PublishTarget::Worker {
                        pool: pool.to_string(),
                        machine_profile: gpu.to_string(),
                        bundle: bundle.to_string(),
                        model: dispatch_model.to_string(),
                        worker_id: worker_id.to_string(),
                    },
                    fallback_lane_worker_count,
                )
            }
            None => (
                publisher::PublishTarget::Pool {
                    pool: pool.to_string(),
                    machine_profile: gpu.to_string(),
                    bundle: bundle.to_string(),
                    model: dispatch_model.to_string(),
                },
                fallback_lane_worker_count,
            ),
        }
    };
    // Capture this before the move into `publish_generate_streaming`.
    let was_direct_dispatched = matches!(target, publisher::PublishTarget::Worker { .. });
    let (request_id, rx, activity, durability) = match work_publisher
        .publish_generate_streaming(
            target,
            model,
            engine,
            bundle_config_hash,
            params,
            admission_pool,
        )
        .await
    {
        Ok(r) => r,
        Err(e) => {
            error!(error = %e, "failed to publish generate work");
            let lower = e.to_lowercase();
            if lower.contains("no consumers") {
                telemetry::record_rejected_request(
                    state.demand_tracker.as_ref(),
                    physical_lane,
                    "no_consumers",
                );
                return Err(StreamingDriverErr::Provisioning {
                    requested_model: requested_model.to_string(),
                    estimate: ProvisioningEstimate::new(
                        state,
                        vec![lane_wake_target(pool, gpu, bundle, dispatch_model)],
                        route,
                    ),
                });
            }
            // backpressure (records demand for KEDA) / generic failure.
            return Err(StreamingDriverErr::PublishFailed {
                message: e,
                retry_after: record_publish_failure(state, physical_lane, &lower),
            });
        }
    };
    let publish_elapsed = publish_start.elapsed();
    let mut durability_completion = monitor_dispatch_durability(
        Arc::clone(&state.demand_tracker),
        physical_lane.clone(),
        durability,
        Arc::clone(&work_publisher),
        request_id.clone(),
        PendingDispatchKind::Stream,
    );

    // Install the cancel-on-drop guard so an axum task abort (HTTP
    // client disconnect) fires a cancel signal to the worker. The
    // guard is defused on every normal completion path below.
    let cancel_guard = StreamCancelGuard::new(Arc::clone(&work_publisher), request_id.clone());

    // §4.4.3 three-tier timeout taxonomy. Defaults:
    //   first_chunk : 30s   (cold-start, grammar compile, queue depth)
    //   inter_chunk : 10s   (gap between chunks after streaming starts)
    //   overall     : max_new_tokens/10 + 30, capped at 5 min
    // Env overrides keep tuning ops-friendly. The overall timeout that
    // `generation_timeout_config` resolves (env override, request option,
    // profile runtime, default) is the sole authority for
    // generation; the legacy `SIE_GATEWAY_REQUEST_TIMEOUT` ceiling is
    // *not* applied here (it would collapse a 300s profile overall to
    // the default 30s and make the first-chunk policy unreachable).
    // That ceiling continues to govern encode/score/extract.
    let max_new_tokens = params
        .generate
        .as_ref()
        .map(|g| g.max_new_tokens)
        .unwrap_or(512);
    let timeout_config = generation_timeout_config(
        state.model_registry.as_ref(),
        dispatch_model,
        params,
        max_new_tokens,
    );
    let first_chunk_timeout = timeout_config.first_chunk;
    let inter_chunk_timeout = timeout_config.inter_chunk;
    let effective_overall = timeout_config.overall;

    let wait_start = Instant::now();
    // `activity` was returned alongside `request_id` above — the
    // collector's `Arc<Notify>` is cloned before the collector moves
    // into `pending_streams`, eliminating the lookup race that the
    // previous `.expect()` covered.

    let publish_tokio_instant = tokio::time::Instant::now();
    let mut first_chunk_deadline = publish_tokio_instant + first_chunk_timeout;
    let overall_deadline = publish_tokio_instant + effective_overall;

    // `was_direct_dispatched` was captured above (before the
    // `target` move into `publish_generate_streaming`). The
    // `republished_for_first_chunk` flag is a local idempotency guard
    // for the timeout-driven republish — the NAK-driven republish has
    // its own guard inside `WorkPublisher::republish_to_pool` (the
    // `republished` field on `StreamCollector`) so the two paths
    // cannot double-publish.
    let mut republished_for_first_chunk = false;
    let supports_first_chunk_pool_republish = work_publisher.supports_first_chunk_pool_republish();
    // Capture the exact pool-fallback lane size at dispatch time so
    // the H9 single-worker suppression below is scoped to
    // `(pool,machine_profile,bundle)` and still counts healthy cold
    // workers that can lazy-load after a pool republish. The old
    // JetStream pool-wide consumer count could be inflated by another
    // bundle or machine profile in the same logical pool, incorrectly
    // enabling a first-chunk fallback that had no alternate worker in
    // this lane.
    let single_consumer_lane_at_dispatch = crate::routing::suppress_first_chunk_republish_for_lane(
        was_direct_dispatched,
        pool_fallback_lane_worker_count,
    );

    // Drive the wait loop. We hold a single pinned receiver across
    // iterations and re-arm the inter-chunk timer on every chunk
    // arrival (signalled via ``activity``). The first-chunk and overall
    // deadlines are fixed at publish time; the inter-chunk deadline is
    // recomputed every iteration from ``last_chunk_at``.
    tokio::pin!(rx);
    let mut durability_confirmed = false;
    let mut buffered_outcome = None;
    let outcome_or_error: Result<crate::queue::streaming::StreamOutcome, &'static str> = loop {
        // A terminal outcome can race ahead of the initial dispatch ACK. Once
        // that happens the generation itself is complete: first/inter-chunk
        // progress deadlines are no longer meaningful, and the only valid
        // wait is durability confirmation bounded by the overall deadline.
        let terminal_outcome_buffered = buffered_outcome.is_some();
        let (first_at, last_at) = if terminal_outcome_buffered {
            (None, None)
        } else {
            work_publisher
                .stream_chunk_timing(&request_id)
                .unwrap_or((None, None))
        };

        // Cheap early-fire: if a deadline has already passed at this
        // iteration's start, surface it immediately. This catches the
        // case where the previous iteration was woken by activity but
        // a competing deadline had already fired in real time.
        let now = tokio::time::Instant::now();
        if now >= overall_deadline {
            break Err("overall");
        }
        if !terminal_outcome_buffered && first_at.is_none() && now >= first_chunk_deadline {
            // One-shot republish to pool if we direct-dispatched
            // and haven't already republished. Only extend the deadline
            // when a republish actually happened — `Ok(false)` means the
            // NAK path already republished (StreamCollector.republished
            // is true), in which case waiting another full
            // first_chunk_timeout would double the user-visible latency
            // for no benefit (no new work was published).
            //
            // Single-consumer-pool guard: in pools with exactly one
            // worker the H9 republish lands on the same worker that's
            // already running the original attempt, and the
            // ``publish_cancel`` we'd fire first arrives as a cancel-
            // tombstone on the pool-republished message — the worker
            // then refuses to decode with ``request cancelled before
            // this worker registered; pool-republished attempt is
            // authoritative``. There is no alternative worker to
            // failover *to*, so the fallback can only ever harm
            // throughput here. Extend the deadline to ``overall`` so
            // the original attempt gets the legitimate end-to-end
            // budget; if the worker really is dead the
            // overall_timeout path will surface that.
            let deadline_action = first_chunk_deadline_action(
                supports_first_chunk_pool_republish,
                was_direct_dispatched,
                republished_for_first_chunk,
                single_consumer_lane_at_dispatch,
                work_publisher.as_ref(),
                &request_id,
            );
            if deadline_action == FirstChunkDeadlineAction::RepublishToPool {
                republished_for_first_chunk = true;
                // At-least-once-execution hazard: the original
                // direct-dispatched worker may simply be SLOW (cold
                // start, queue depth) rather than dead. If we republish
                // to the pool without first telling the original to stop,
                // both the original AND the pool worker can run the same
                // generation to completion — double execution and, for
                // metered models, double billing, plus duplicate chunks
                // racing into the same collector. Publish a cancel for
                // the original attempt FIRST so it stops driving the
                // adapter, THEN republish. Cancel is keyed on
                // `cancel.{router_id}.{request_id}`; the pool worker has
                // not started yet, so only the original observes it.
                work_publisher.publish_cancel(&request_id).await;
                match work_publisher
                    .republish_to_pool(&request_id, "first_chunk_timeout")
                    .await
                {
                    Ok(true) => {
                        first_chunk_deadline = tokio::time::Instant::now() + first_chunk_timeout;
                        continue;
                    }
                    Ok(false) => {
                        // NAK path beat us to the republish; there's no
                        // additional work in flight to wait for.
                        tracing::debug!(
                            request_id = %request_id,
                            "first_chunk_timeout — republish already performed by NAK path; surfacing timeout"
                        );
                        break Err("first_chunk");
                    }
                    Err(e) => {
                        telemetry::record_rejected_request(
                            state.demand_tracker.as_ref(),
                            physical_lane,
                            "publish_ack_failed",
                        );
                        state.demand_tracker.record(physical_lane);
                        tracing::warn!(
                            request_id = %request_id,
                            error = %e,
                            "first_chunk_timeout republish to pool failed"
                        );
                        break Err("first_chunk");
                    }
                }
            }
            if deadline_action == FirstChunkDeadlineAction::WaitForOverall {
                // A single-worker NATS lane has no alternate worker, and a
                // dispatcher may declare that it has no safe retained
                // payload / pool fallback at all. In either case, keep the
                // original attempt alive for its governed overall budget.
                // No cancel is sent at the first-chunk boundary.
                republished_for_first_chunk = true;
                first_chunk_deadline = overall_deadline;
                tracing::debug!(
                        request_id = %request_id,
                        pool = %pool,
                        machine_profile = %gpu,
                        bundle = %bundle,
                        supports_pool_republish = supports_first_chunk_pool_republish,
                        "first_chunk_timeout - pool republish unavailable; continuing on overall_timeout"
                );
                continue;
            }
            break Err("first_chunk");
        }
        if !terminal_outcome_buffered {
            if let Some(la) = last_at {
                if la.elapsed() >= inter_chunk_timeout {
                    break Err("inter_chunk");
                }
            }
        }

        let inter_chunk_deadline = if terminal_outcome_buffered {
            None
        } else {
            last_at.map(|la| {
                let elapsed = la.elapsed();
                if elapsed >= inter_chunk_timeout {
                    now
                } else {
                    now + (inter_chunk_timeout - elapsed)
                }
            })
        };

        tokio::select! {
            biased;
            completion = &mut durability_completion, if !durability_confirmed => {
                match completion {
                    Ok(Ok(())) => {
                        durability_confirmed = true;
                        if let Some(outcome) = buffered_outcome.take() {
                            break Ok(outcome);
                        }
                    }
                    Ok(Err(error)) => {
                        cancel_guard.defuse();
                        telemetry::record_queue_result_wait(
                            "generate",
                            telemetry::QueueResultOutcome::DurabilityError,
                            wait_start.elapsed(),
                        );
                        return Err(StreamingDriverErr::DurabilityFailed { message: error });
                    }
                    Err(_) => {
                        cancel_guard.defuse();
                        telemetry::record_queue_result_wait(
                            "generate",
                            telemetry::QueueResultOutcome::DurabilityError,
                            wait_start.elapsed(),
                        );
                        return Err(StreamingDriverErr::DurabilityFailed {
                            message: "dispatch durability monitor stopped before completion"
                                .to_string(),
                        });
                    }
                }
            }
            res = &mut rx, if buffered_outcome.is_none() => {
                match res {
                    Ok(outcome) if durability_confirmed => break Ok(outcome),
                    Ok(outcome) => {
                        buffered_outcome = Some(outcome);
                    }
                    Err(_) => break Err("result_channel_closed"),
                }
            },
            _ = tokio::time::sleep_until(overall_deadline) => {
                break Err("overall");
            }
            _ = tokio::time::sleep_until(first_chunk_deadline),
                if !terminal_outcome_buffered && first_at.is_none() => {
                // Deferred to next loop iteration where the
                // republish-once-on-first-chunk-timeout branch above
                // owns the decision. Breaking here would skip the
                // republish; falling through with `None` re-enters the
                // loop, the early-fire block runs, and the republish
                // decision happens with the freshest state.
            }
            _ = tokio::time::sleep_until(inter_chunk_deadline.unwrap_or(overall_deadline)),
                if !terminal_outcome_buffered && first_at.is_some() => {
                break Err("inter_chunk");
            }
            _ = activity.notified(), if !terminal_outcome_buffered => {},
        }
    };

    let outcome = match outcome_or_error {
        Ok(o) => {
            cancel_guard.defuse();
            o
        }
        Err("result_channel_closed") => {
            cancel_guard.defuse();
            telemetry::record_queue_result_wait(
                "generate",
                telemetry::QueueResultOutcome::ChannelClosed,
                wait_start.elapsed(),
            );
            work_publisher.drop_pending_stream(&request_id);
            return Err(StreamingDriverErr::ResultChannelClosed);
        }
        Err(kind) => {
            // One of the three generation timeouts fired. This is not a
            // client-disconnect cancellation, so defuse the Drop guard and
            // send the worker cancel explicitly.
            let answered = buffered_outcome.is_some()
                || work_publisher
                    .stream_chunk_timing(&request_id)
                    .is_some_and(|(first_chunk_at, _)| first_chunk_at.is_some());
            cancel_guard.defuse();
            telemetry::record_queue_result_wait(
                "generate",
                telemetry::QueueResultOutcome::Timeout,
                wait_start.elapsed(),
            );
            work_publisher.publish_cancel(&request_id).await;
            work_publisher.drop_pending_stream(&request_id);
            return Err(StreamingDriverErr::Timeout { kind, answered });
        }
    };
    let wait_elapsed = wait_start.elapsed();
    telemetry::record_queue_result_wait(
        "generate",
        if outcome.error.is_some() {
            telemetry::QueueResultOutcome::WorkerError
        } else {
            telemetry::QueueResultOutcome::Success
        },
        wait_elapsed,
    );

    // If the worker emitted an error terminal, surface it as a typed
    // failure. The caller chooses the HTTP status / wire envelope.
    if let Some(err) = outcome.error.as_ref() {
        return Err(StreamingDriverErr::WorkerError {
            code: err.client_safe_code().to_string(),
            message: err.client_safe_message().to_string(),
            param: err.client_safe_param().map(str::to_string),
            retry_after_s: err.validated_retry_after_s(),
            reason: err.client_safe_reason(),
            request_id: request_id.clone(),
            attempt_id: outcome.attempt_id.clone(),
        });
    }

    Ok(StreamingDriverOk {
        outcome,
        request_id,
        publish_elapsed,
        wait_elapsed,
    })
}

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
        "context_exceeded" | INPUT_TOO_LONG_ERROR_CODE => oai_type::CONTEXT_LENGTH_EXCEEDED,
        "rate_limit_exceeded" => oai_type::RATE_LIMIT,
        COLD_START_RATE_LIMITED_ERROR_CODE => oai_type::RATE_LIMIT,
        _ => oai_type::SERVER_ERROR,
    }
}

/// Retry semantics for a transient worker-emitted error code: the
/// `Retry-After` header value (seconds, as a string) paired with the
/// canonical SIE error code, or `None` when the code is not a known
/// retryable signal.
///
/// Single source of truth shared by the streaming (OpenAI-envelope) and unary
/// (SIE-native [`build_retryable_error_response`]) paths — the two surfaces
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

/// Build the OpenAI-envelope error response for one of the
/// :class:`StreamingDriverErr` variants. Used by both
/// ``proxy_generate`` (via :func:`queue_mode_streaming_generate`) and
/// ``proxy_chat``.
///
/// Metrics for these failure paths are emitted inside
/// :func:`run_streaming_generate` before the typed error returns —
/// this helper is purely body+headers composition.
fn build_streaming_error_response(err: &StreamingDriverErr) -> Response {
    match err {
        StreamingDriverErr::PublishFailed {
            message,
            retry_after,
        } => build_streaming_publish_failed_for_sse(message, *retry_after),
        StreamingDriverErr::Provisioning {
            requested_model,
            estimate,
        } => provisioning_response(
            requested_model,
            estimate.clone(),
            ProvisioningSurface::OpenAiCompat,
        ),
        StreamingDriverErr::DurabilityFailed { message } => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json_openai_error(
                format!("Queue durability confirmation failed: {message}"),
                oai_type::SERVER_ERROR,
                None,
                oai_code::TRANSPORT_FAILURE,
            )),
        )
            .into_response(),
        StreamingDriverErr::ResultChannelClosed => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(json_openai_error(
                "Result channel closed",
                oai_type::SERVER_ERROR,
                None,
                oai_code::TRANSPORT_FAILURE,
            )),
        )
            .into_response(),
        StreamingDriverErr::Timeout { kind, answered } => {
            // Inter-chunk timeout returns 502 (partial response is
            // corrupt; SDK cannot retry); first-chunk and overall
            // return 504 (gateway/upstream timing).
            let status = if *kind == "inter_chunk" {
                StatusCode::BAD_GATEWAY
            } else {
                StatusCode::GATEWAY_TIMEOUT
            };
            let code = match *kind {
                "first_chunk" => oai_code::FIRST_CHUNK_TIMEOUT,
                "inter_chunk" => oai_code::INTER_CHUNK_TIMEOUT,
                _ => oai_code::OVERALL_TIMEOUT,
            };
            let mut resp = (
                status,
                Json(json_openai_error(
                    format!("Generation aborted: {kind} timeout"),
                    oai_type::SERVER_ERROR,
                    None,
                    code,
                )),
            )
                .into_response();
            if !answered {
                resp.extensions_mut().insert(UnansweredBeforeDeadline);
            }
            resp
        }
        StreamingDriverErr::WorkerError {
            code,
            message,
            param,
            retry_after_s,
            reason,
            request_id,
            attempt_id,
        } => {
            if code == MODEL_LOAD_FAILED_ERROR_CODE {
                let mut resp = build_model_load_failed_response();
                resp.headers_mut().insert(
                    HeaderName::from_static("x-sie-request-id"),
                    HeaderValue::from_str(request_id)
                        .unwrap_or_else(|_| HeaderValue::from_static("")),
                );
                return resp;
            }
            let stable_code = client_safe_worker_error_code(code);
            // OpenAI represents oversized request payloads as the canonical
            // invalid-request discriminator while the SIE code remains on the
            // response header. This is a compatibility rendering of an
            // already-classified safe code, not a second worker allowlist.
            let openai_code = match stable_code {
                PAYLOAD_TOO_LARGE_ERROR_CODE => oai_code::INVALID_REQUEST,
                _ => stable_code,
            };
            let status = worker_error_http_status(stable_code);
            let err_type = worker_error_openai_type(stable_code);
            let mut body = json_openai_error(
                client_safe_worker_error_message(code, message, *reason),
                err_type,
                client_safe_worker_error_param(code, param.as_deref()),
                openai_code,
            );
            // Surface the SIE-native ``attempt_id`` alongside the
            // OpenAI envelope so SIE-aware SDKs can correlate retries.
            if let Some(obj) = body.as_object_mut() {
                if let Some(err_obj) = obj.get_mut("error").and_then(|v| v.as_object_mut()) {
                    err_obj.insert(
                        "attempt_id".to_string(),
                        serde_json::Value::String(attempt_id.clone()),
                    );
                    if let Some(reason) = reason {
                        err_obj.insert("reason".to_string(), json!(reason.as_str()));
                    }
                }
            }
            let mut resp = (status, Json(body)).into_response();
            resp.headers_mut().insert(
                HeaderName::from_static("x-sie-request-id"),
                HeaderValue::from_str(request_id).unwrap_or_else(|_| HeaderValue::from_static("")),
            );
            // 429 responses get a ``Retry-After: 1`` header per the
            // OpenAI contract so SDKs retry with bounded backoff instead of
            // hammering the still-saturated pool — EXCEPT the cold-start
            // quota refusal, whose whole point is an HOURLY ceiling: a
            // 1-second retry hint would re-create the auto-retry hot loop
            // the rail exists to prevent (review finding).
            if status == StatusCode::TOO_MANY_REQUESTS
                && stable_code != COLD_START_RATE_LIMITED_ERROR_CODE
            {
                resp.headers_mut().insert(
                    HeaderName::from_static("retry-after"),
                    HeaderValue::from_static("1"),
                );
            }
            let retryable = worker_error_retry_after(stable_code, *retry_after_s);
            if let Some((retry_after, error_code)) = retryable {
                resp.headers_mut().insert(
                    HeaderName::from_static("retry-after"),
                    HeaderValue::from_str(&retry_after).unwrap_or_else(|_| {
                        HeaderValue::from_static(RESOURCE_EXHAUSTED_RETRY_AFTER)
                    }),
                );
                resp.headers_mut().insert(
                    HeaderName::from_static("x-sie-error-code"),
                    HeaderValue::from_static(error_code),
                );
            } else if stable_code == PAYLOAD_TOO_LARGE_ERROR_CODE {
                resp.headers_mut().insert(
                    HeaderName::from_static("x-sie-error-code"),
                    HeaderValue::from_static(PAYLOAD_TOO_LARGE_ERROR_CODE),
                );
            }
            resp
        }
    }
}

/// SSE-side helper: build a JSON error response for a publish
/// failure that happened *before* any SSE bytes went out. It is the
/// `PublishFailed` arm of :func:`build_streaming_error_response`, and is
/// reachable from outside the SSE driver task (so SSE handlers
/// can return a regular HTTP error response instead of a malformed
/// half-open SSE stream when the queue publish itself fails). A publish
/// that found no ready capacity is answered by [`provisioning_response`].
pub(crate) fn build_streaming_publish_failed_for_sse(
    message: &str,
    retry_after: Option<&'static str>,
) -> Response {
    let mut resp = (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json_openai_error(
            format!("Queue publish failed: {message}"),
            oai_type::SERVER_ERROR,
            None,
            oai_code::TRANSPORT_FAILURE,
        )),
    )
        .into_response();
    if let Some(ra) = retry_after {
        resp.headers_mut().insert(
            HeaderName::from_static("retry-after"),
            HeaderValue::from_static(ra),
        );
    }
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-server-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp
}

#[allow(clippy::too_many_arguments)]
async fn queue_mode_streaming_generate(
    state: &AppState,
    work_publisher: Arc<dyn WorkDispatcher>,
    physical_lane: &PhysicalLane,
    // The model as the caller sent it, which a provisioning answer names.
    requested_model: &str,
    // DISPLAY id (resolved model) — response body, success metrics, audit log.
    model: &str,
    // DISPATCH id (grammar ``:no-spec`` variant when routed) — NATS subject +
    // work item. Equal to ``model`` for non-routed requests.
    dispatch_model: &str,
    bundle: &str,
    engine: &str,
    gpu: &str,
    pool: &str,
    admission_pool: &str,
    bundle_config_hash: &str,
    model_revision: Option<&str>,
    params: &publisher::WorkParams,
    use_msgpack_out: bool,
    token_id: &str,
    content_length: i64,
    start: Instant,
    route: RouteKind,
) -> Response {
    let driver = run_streaming_generate(
        state,
        work_publisher,
        physical_lane,
        requested_model,
        model,
        dispatch_model,
        bundle,
        engine,
        gpu,
        pool,
        admission_pool,
        bundle_config_hash,
        params,
        route,
    )
    .await;

    let StreamingDriverOk {
        outcome,
        request_id,
        publish_elapsed,
        wait_elapsed,
    } = match driver {
        Ok(ok) => ok,
        Err(err) => return build_streaming_error_response(&err),
    };
    let elapsed = start.elapsed();

    let body_bytes = build_generate_success_body_v2(model, &outcome, use_msgpack_out);

    state.registry.record_request("queue").await;

    emit_audit_log(AuditEntry {
        event: "proxy_request".to_string(),
        method: "POST".to_string(),
        endpoint: "generate".to_string(),
        status: 200,
        token_id: token_id.to_string(),
        model: model.to_string(),
        pool: pool.to_string(),
        gpu: gpu.to_string(),
        worker: format!("queue:{}", request_id),
        latency_ms: elapsed.as_millis() as u64,
        body_bytes: content_length,
    });

    let content_type = if use_msgpack_out {
        "application/x-msgpack"
    } else {
        "application/json"
    };
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .body(Body::from(body_bytes))
        .unwrap();
    response.headers_mut().insert(
        HeaderName::from_static("content-type"),
        HeaderValue::from_static(content_type),
    );
    response.headers_mut().insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    response.headers_mut().insert(
        HeaderName::from_static("x-sie-server-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    insert_buffered_generation_model_revision_header(
        response.headers_mut(),
        model_revision,
        bundle_config_hash,
        &outcome,
    );
    insert_stream_execution_identity_header(response.headers_mut(), &outcome);
    insert_stream_execution_binding_header(response.headers_mut(), &outcome);
    response.headers_mut().insert(
        HeaderName::from_static("x-sie-request-id"),
        HeaderValue::from_str(&request_id).unwrap_or_else(|_| HeaderValue::from_static("")),
    );
    insert_duration_header(
        response.headers_mut(),
        "x-queue-publish-time",
        publish_elapsed,
    );
    insert_duration_header(response.headers_mut(), "x-queue-wait-time", wait_elapsed);
    if let Ok(val) = HeaderValue::from_str(&format!("queue:{}", request_id)) {
        response
            .headers_mut()
            .insert(HeaderName::from_static("x-sie-worker"), val);
    }
    response
}

// ── OpenAI-compatible /v1/chat/completions ───────────────────────────

/// Parsed and validated chat-completion request body.
#[derive(Debug)]
struct ChatRequestParams {
    model: String,
    messages: Vec<publisher::ChatMessage>,
    max_new_tokens: u32,
    temperature: Option<f32>,
    top_p: Option<f32>,
    stop: Option<Vec<String>>,
    /// OpenAI ``frequency_penalty`` (range ``[-2.0, 2.0]``). Forwarded
    /// verbatim to the worker's sampling block; absent → worker uses
    /// the sampler default (typically 0.0).
    frequency_penalty: Option<f64>,
    /// OpenAI ``presence_penalty`` (range ``[-2.0, 2.0]``). Same
    /// semantics as :attr:`frequency_penalty`.
    presence_penalty: Option<f64>,
    /// Non-OpenAI sampling knob (Together / Fireworks / vLLM extension).
    /// Integer ``>= 1``; forwarded verbatim to the worker's sampling
    /// block. Absent → model/sampler default (top-k disabled).
    top_k: Option<u32>,
    /// Non-OpenAI sampling knob. Float in ``(0.0, 2.0]`` (``1.0`` = no
    /// penalty); forwarded to SGLang's ``repetition_penalty``. Absent →
    /// sampler default.
    repetition_penalty: Option<f64>,
    /// SGLang ``sampling_params.min_new_tokens``: minimum tokens to emit
    /// before any stop condition can end the response. Integer ``>= 0``;
    /// absent → no minimum. See the field doc on ``ChatCompletionRequest``
    /// in :mod:`openapi.rs` for the canonical use case (anti-stop-first
    /// fix on Qwen3.6 greedy decoding).
    min_tokens: Option<u32>,
    /// Per-request chat-template kwargs from the bounded public contract;
    /// validated before publication and revalidated by the worker.
    chat_template_kwargs: Option<serde_json::Value>,
    /// Routing hints plumbed through to the work envelope.
    routing_key: Option<String>,
    prompt_cache_key: Option<String>,
    /// Translated from OpenAI ``response_format.json_schema`` by
    /// :func:`chat_params_from_json`. ``None`` when the request omits
    /// ``response_format``.
    grammar: Option<publisher::GrammarSpec>,
    /// SIE extension ``schema_in_prompt``: ``false`` stops the worker
    /// from also writing a ``json_schema`` response format into the
    /// rendered prompt. ``None`` leaves it to the serving profile
    /// (default on).
    schema_in_prompt: Option<bool>,
    /// SIE extension ``include_reasoning``: ``true`` asks the worker to
    /// publish the model's reasoning as ``reasoning_content`` on the
    /// message and on stream deltas. Absent or ``false`` keeps it private.
    include_reasoning: Option<bool>,
    /// OpenAI ``reasoning_effort``: one of OpenAI's values, checked against the
    /// route's declaration before publication and resolved by the worker.
    reasoning_effort: Option<String>,
    /// OpenAI ``stream`` flag. ``true`` switches the handler to the
    /// SSE response branch; ``false`` (default) uses the existing
    /// aggregating path. Parsed by :func:`chat_params_from_json`;
    /// validation rejects non-boolean values with 400.
    stream: bool,
    /// OpenAI ``stream_options.include_usage`` — when ``true`` the
    /// SSE stream appends a usage-only chunk (``choices: []``) before
    /// the terminating ``[DONE]`` event. Ignored when
    /// :attr:`stream` is ``false``. Unknown keys inside
    /// ``stream_options`` are rejected by the parser.
    stream_include_usage: bool,
    /// OpenAI ``tools``: validated non-empty array. ``None`` when the
    /// request omitted the field. Each entry is
    /// ``{type: "function", function: {name, description?, parameters?}}``
    /// with the ``function.parameters`` (when present) already
    /// checked by :func:`grammar::validate_tool_parameters`.
    tools: Option<Vec<serde_json::Value>>,
    /// OpenAI ``tool_choice``: one of the literal strings ``"auto"`` /
    /// ``"none"`` / ``"required"`` or
    /// ``{type:"function", function:{name}}``.
    tool_choice: Option<serde_json::Value>,
    /// OpenAI ``parallel_tool_calls`` (default ``true``).
    parallel_tool_calls: Option<bool>,
    /// OpenAI ``seed``: optional signed 64-bit per-request sampling seed.
    /// Forwarded unchanged; reproducibility semantics depend on the active
    /// generation backend and deployment configuration.
    seed: Option<i64>,
    /// OpenAI ``logit_bias``: ``{token_id: bias_float}`` map. Gateway
    /// validates per-value range ``[-100.0, 100.0]`` and caps map size.
    logit_bias: Option<std::collections::BTreeMap<String, f64>>,
    /// OpenAI ``logprobs``: ``true`` requests per-token log-probabilities
    /// on each chunk. Worker forwards as SGLang's ``return_logprob``.
    logprobs: Option<bool>,
    /// OpenAI ``top_logprobs``: how many alternates per position
    /// (``[0, 20]`` per the OpenAI spec; gateway clamps). Implies
    /// ``logprobs: true`` when ``>0``.
    top_logprobs: Option<u32>,
    /// OpenAI ``n``: multi-candidate count. ``1`` is the default.
    /// ``n>1 && stream:true`` rejects with 400. Worker passes through
    /// to SGLang ``sampling_params.n``.
    n: Option<u32>,
    /// OpenAI ``best_of``: generate this many candidates, return the top ``n``
    /// by cumulative logprob. ``best_of >= n``; non-streaming only.
    best_of: Option<u32>,
    /// Multi-LoRA: served-name of a LoRA adapter to apply (SIE extension).
    /// Forwarded to the worker as SGLang ``sampling_params.lora_path``.
    lora_adapter: Option<String>,
}

impl ChatRequestParams {
    /// Whether ``tools`` / ``tool_choice`` make the worker constrain decoding.
    ///
    /// A forced ``tool_choice`` (``"required"`` or a named function) compiles
    /// a forcing grammar, and a ``strict`` function tool compiles a grammar
    /// over its arguments. Speculative decoding bypasses the grammar backend,
    /// so either must route to the grammar-safe profile exactly like
    /// ``response_format``. Mirrors the worker's ``tools_require_grammar``.
    fn tools_require_grammar(&self) -> bool {
        let Some(tools) = self.tools.as_ref().filter(|tools| !tools.is_empty()) else {
            return false;
        };
        if tool_choice_forces(self.tool_choice.as_ref()) {
            return true;
        }
        self.tool_choice
            .as_ref()
            .and_then(serde_json::Value::as_str)
            != Some("none")
            && tools.iter().any(|tool| {
                tool.get("function")
                    .and_then(|function| function.get("strict"))
                    .and_then(serde_json::Value::as_bool)
                    == Some(true)
            })
    }

    /// Whether the request is grammar-constrained: a ``response_format``
    /// grammar, a forced ``tool_choice``, or a ``strict`` tool.
    fn constrains_decoding(&self) -> bool {
        self.grammar.is_some() || self.tools_require_grammar()
    }

    /// The EXACT `WorkParams` a validated chat body dispatches with.
    ///
    /// Extracted from the handler body (not copied) so the managed
    /// cost-estimate dry run (#2435) can derive a chat request's dispatch
    /// params through the same mapping the live route uses. Anything that
    /// influences the reservation ceiling — the messages, the output cap, the
    /// `n`/`best_of` fan-out, the tool schemas, the template kwargs — is
    /// therefore produced ONCE, and an estimate cannot drift from the price the
    /// same body is admitted at.
    ///
    /// Thread the routing hints into both `GenerateParams` (where the HRW
    /// resolver reads them) and `WorkParams` (where they were already carried
    /// since the chat/grammar surfaces for the worker's inert hint path). Clone
    /// is one allocation each and avoids either reader having to fall back on
    /// the other.
    fn into_work_params(self) -> publisher::WorkParams {
        publisher::WorkParams {
            generate: Some(publisher::GenerateParams {
                input: publisher::GenerateInput::Messages {
                    messages: self.messages,
                },
                max_new_tokens: self.max_new_tokens,
                temperature: self.temperature,
                top_p: self.top_p,
                stop: self.stop,
                frequency_penalty: self.frequency_penalty,
                presence_penalty: self.presence_penalty,
                top_k: self.top_k,
                repetition_penalty: self.repetition_penalty,
                min_tokens: self.min_tokens,
                chat_template_kwargs: self.chat_template_kwargs,
                grammar: self.grammar,
                schema_in_prompt: self.schema_in_prompt,
                include_reasoning: self.include_reasoning,
                reasoning_effort: self.reasoning_effort,
                routing_key: self.routing_key.clone(),
                prompt_cache_key: self.prompt_cache_key.clone(),
                tools: self.tools,
                tool_choice: self.tool_choice,
                parallel_tool_calls: self.parallel_tool_calls,
                seed: self.seed,
                logit_bias: self.logit_bias,
                logprobs: self.logprobs,
                top_logprobs: self.top_logprobs,
                n: self.n,
                best_of: self.best_of,
                stream: self.stream,
                lora_adapter: self.lora_adapter.clone(),
                native_prompt: None,
            }),
            routing_key: self.routing_key,
            prompt_cache_key: self.prompt_cache_key,
            ..Default::default()
        }
    }
}

/// Outcome of :func:`chat_params_from_json`. Errors carry an
/// already-built OpenAI-envelope response so the caller can return
/// directly.
#[allow(clippy::large_enum_variant)]
enum ChatParamsResult {
    Ok(ChatRequestParams),
    Err(Response),
}

/// The `(model, WorkParams)` a `/v1/chat/completions` body dispatches with —
/// the read-only seam the managed cost-estimate dry run (#2435) prices from.
///
/// A composition of the two pieces the live handler itself runs
/// ([`chat_params_from_json`] then [`ChatRequestParams::into_work_params`]), so
/// there is no second parser to keep in sync: a body the estimate prices is
/// validated and normalized by exactly the code that would admit it. Errors are
/// the handler's own pre-built OpenAI envelopes, so a malformed body estimates
/// with the same status/`param`/`code` it would be rejected with.
///
/// `dead_code`-allowed because the `sie-gateway` BINARY compiles this module
/// tree independently of the library (see the note in `lib.rs`), and only the
/// downstream composition crate calls this seam.
#[allow(clippy::result_large_err, dead_code)]
pub fn chat_completions_dispatch_inputs(
    body: &serde_json::Value,
) -> Result<(String, publisher::WorkParams), Response> {
    match chat_params_from_json(body) {
        ChatParamsResult::Ok(params) => {
            let model = params.model.clone();
            Ok((model, params.into_work_params()))
        }
        ChatParamsResult::Err(response) => Err(response),
    }
}

/// Extract an inline OpenAI ``image_url`` value into ``(base64, format)``.
///
/// Only base64 ``data:`` URIs are accepted — the gateway never fetches
/// remote ``http(s)`` URLs (SSRF surface + a blocking network call on the
/// request path; clients inline images as data URIs, which the SDK does).
/// The ``url`` may be a bare string or the ``{"url": "data:..."}`` object
/// shape.
///
/// Returns the **base64 payload string** (validated to decode and be
/// non-empty) plus the format hint parsed from the MIME subtype. We keep
/// the base64 *string* rather than raw bytes because the work item travels
/// through the sidecar's ``serde_json::Value``, which can't carry a msgpack
/// ``bin`` — see :struct:`ChatImage`. The worker base64-decodes it.
fn decode_image_data_uri(value: &serde_json::Value) -> Result<(String, Option<String>), String> {
    use base64::Engine as _;

    let url = match value {
        serde_json::Value::String(s) => s.as_str(),
        serde_json::Value::Object(o) => o
            .get("url")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "image_url.url must be a non-empty string".to_string())?,
        _ => return Err("image_url must be a string or an object with a 'url'".to_string()),
    };
    if url.is_empty() {
        return Err("image_url.url must be a non-empty string".to_string());
    }
    let rest = url
        .strip_prefix("data:")
        .ok_or_else(|| "image content must be an inline base64 'data:' URI; remote URL fetching is not supported".to_string())?;
    let (header, payload) = rest
        .split_once(',')
        .ok_or_else(|| "malformed image data URI (missing ',')".to_string())?;
    let mut params = header.split(';');
    let mime = params.next().unwrap_or("");
    if !mime.starts_with("image/") {
        // Reject ``data:text/...`` and ``data:;base64,...`` — only image media types.
        return Err("image data URI must have an image/* media type".to_string());
    }
    if !params.any(|p| p == "base64") {
        return Err("image data URI must be base64-encoded".to_string());
    }
    let format = mime
        .split_once('/')
        .map(|(_, sub)| sub.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let payload = payload.trim();
    // Validate at the edge (reject malformed base64 / empty image) so the
    // client gets a clean 400, but transport the base64 string itself.
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|e| format!("invalid base64 image data: {e}"))?;
    if decoded.is_empty() {
        return Err("image data URI decoded to empty bytes".to_string());
    }
    Ok((payload.to_string(), format))
}

/// Extract an inline OpenAI ``video_url`` value into ``(base64, container)``.
///
/// Stricter than images because the engine decodes video with FFmpeg, which
/// picks its demuxer by content: only the ``{"url": "data:video/<subtype>;base64,..."}``
/// object shape with no other keys, no whitespace in the payload, and a
/// container identified by its magic bytes (MP4/MOV, WebM/Matroska, AVI) —
/// never by the declared media type, so a playlist or concat script labelled
/// ``video/mp4`` is refused. Remote URLs are never fetched.
fn decode_video_data_uri(value: &serde_json::Value) -> Result<(String, String), String> {
    use base64::Engine as _;

    let url = match value {
        serde_json::Value::Object(o) if o.len() == 1 => o
            .get("url")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "video_url must be an object with only a non-empty 'url'".to_string())?,
        _ => return Err("video_url must be an object with only a non-empty 'url'".to_string()),
    };
    let rest = url.strip_prefix("data:").ok_or_else(|| {
        "video content must be an inline base64 'data:' URI; remote URL fetching is not supported".to_string()
    })?;
    let (header, payload) = rest
        .split_once(',')
        .ok_or_else(|| "malformed video data URI (missing ',')".to_string())?;
    let mut params = header.split(';');
    let mime = params.next().unwrap_or("");
    match mime.split_once('/') {
        Some(("video", subtype)) if !subtype.is_empty() => {}
        _ => return Err("video data URI must have a video/<subtype> media type".to_string()),
    }
    if !params.any(|p| p == "base64") {
        return Err("video data URI must be base64-encoded".to_string());
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|e| format!("invalid base64 video data: {e}"))?;
    let container = if decoded.get(4..8) == Some(b"ftyp") {
        "mp4"
    } else if decoded.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        "mkv"
    } else if decoded.starts_with(b"RIFF") && decoded.get(8..12) == Some(b"AVI ") {
        "avi"
    } else {
        return Err("video data must be an MP4/MOV, WebM/Matroska, or AVI container".to_string());
    };
    Ok((payload.to_string(), container.to_string()))
}

/// Validate an OpenAI ``/v1/chat/completions`` request body against
/// the chat-completions supported subset.
///
/// Accepted fields:
///
/// * ``model`` (required, string)
/// * ``messages`` (required, non-empty array of ``{role, content}``)
/// * ``max_completion_tokens`` (preferred) or ``max_tokens``
/// * ``temperature``, ``top_p``, ``stop``
/// * ``frequency_penalty`` / ``presence_penalty`` — forwarded to the
///   worker; validated against OpenAI's ``[-2.0, 2.0]`` range.
/// * ``response_format`` — ``json_schema`` translates to a SIE grammar;
///   ``json_object`` (loose JSON) translates to a built-in generic
///   schema (``{"type": "object", ...}``).
/// * ``tools`` / ``tool_choice`` / ``parallel_tool_calls`` — validated and
///   forwarded; ``function.parameters`` is checked by
///   :func:`grammar::validate_tool_parameters` (see the `ChatRequestParams`
///   field docs above).
/// * ``logprobs`` / ``top_logprobs`` — validated and forwarded; the worker
///   emits per-token log-probabilities via SGLang ``return_logprob`` and
///   the gateway plumbs them onto each chunk / the aggregate body.
/// * ``seed`` — validated as a signed 64-bit integer and forwarded unchanged;
///   reproducibility semantics depend on the active generation backend and
///   deployment configuration.
/// * ``logit_bias`` (range/size-validated, forwarded), ``n`` (default
///   ``1``; both ``n>1`` non-streaming and streaming paths supported),
///   ``stream`` / ``stream_options``.
/// * ``user`` (debug-log only), ``safety_identifier`` (silent),
///   ``prompt_cache_key`` (plumbed), ``routing_key`` (plumbed)
/// * ``metadata`` (object), ``store`` (boolean), ``service_tier`` (string) —
///   accepted for OpenAI SDK compatibility and ignored: type-checked, never
///   forwarded, no effect on the request.
///
/// Any field outside this set surfaces as 400 with
/// ``code: "unsupported_field"`` and ``param`` set to the offending field
/// name.
fn chat_params_from_json(body: &serde_json::Value) -> ChatParamsResult {
    let bad = |msg: &str, param: Option<&str>, code: &'static str| -> ChatParamsResult {
        ChatParamsResult::Err(
            (
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    msg.to_string(),
                    oai_type::INVALID_REQUEST,
                    param,
                    code,
                )),
            )
                .into_response(),
        )
    };
    let unsupported = |param: &str| -> ChatParamsResult {
        bad(
            &format!("'{param}' is not supported by this endpoint"),
            Some(param),
            oai_code::UNSUPPORTED_FIELD,
        )
    };

    let Some(obj) = body.as_object() else {
        return bad(
            "request body must be a JSON object",
            None,
            oai_code::INVALID_REQUEST,
        );
    };

    // -- required: model
    let model = match obj.get("model").and_then(|v| v.as_str()) {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => {
            return bad(
                "field 'model' is required",
                Some("model"),
                oai_code::INVALID_REQUEST,
            );
        }
    };

    // -- required: messages
    let messages_val = match obj.get("messages") {
        Some(v) => v,
        None => {
            return bad(
                "field 'messages' is required",
                Some("messages"),
                oai_code::INVALID_REQUEST,
            );
        }
    };
    let messages_arr = match messages_val.as_array() {
        Some(a) if !a.is_empty() => a,
        Some(_) => {
            return bad(
                "'messages' must be a non-empty array",
                Some("messages"),
                oai_code::INVALID_REQUEST,
            );
        }
        None => {
            return bad(
                "'messages' must be a non-empty array",
                Some("messages"),
                oai_code::INVALID_REQUEST,
            );
        }
    };
    let mut messages: Vec<publisher::ChatMessage> = Vec::with_capacity(messages_arr.len());
    // Cap total images per request so an oversized vision request fails here —
    // before decoding every part and publishing the work — rather than at the
    // worker. Mirrors the worker's ``_MAX_IMAGES_PER_REQUEST``.
    const MAX_IMAGES_PER_REQUEST: usize = 16;
    let mut total_images: usize = 0;
    // The engine samples each video's frames on its request loop and a flat
    // ``video_data`` list is only unambiguous for one clip under ``n > 1``.
    // Mirrors the worker's ``_MAX_VIDEOS_PER_REQUEST``.
    const MAX_VIDEOS_PER_REQUEST: usize = 1;
    let mut total_videos: usize = 0;
    // ``tool`` is allowed so the multi-turn tool-use loop works: the
    // caller replays the assistant's tool_call request and the tool
    // result back into ``messages`` for the model's final answer.
    // ``developer`` is OpenAI's newer name for ``system``; accept it and fold
    // it to ``system`` below so the wire stays on the 4-role set the worker's
    // chat template understands (Qwen has no ``developer`` slot).
    const ALLOWED_ROLES: &[&str] = &["system", "user", "assistant", "tool", "developer"];
    for (idx, item) in messages_arr.iter().enumerate() {
        let Some(item_obj) = item.as_object() else {
            return bad(
                &format!("messages[{idx}] must be an object"),
                Some(&format!("messages[{idx}]")),
                oai_code::INVALID_REQUEST,
            );
        };
        let role = match item_obj.get("role").and_then(|v| v.as_str()) {
            // Normalize ``developer`` → ``system`` at the gateway.
            Some("developer") => "system".to_string(),
            Some(r) if ALLOWED_ROLES.contains(&r) => r.to_string(),
            Some(other) => {
                return bad(
                    &format!(
                        "messages[{idx}].role must be one of {:?}, got {other:?}",
                        ALLOWED_ROLES
                    ),
                    Some(&format!("messages[{idx}].role")),
                    oai_code::INVALID_REQUEST,
                );
            }
            None => {
                return bad(
                    &format!("messages[{idx}].role is required and must be a string"),
                    Some(&format!("messages[{idx}].role")),
                    oai_code::INVALID_REQUEST,
                );
            }
        };
        // Assistant tool-call requests carry ``tool_calls`` (OpenAI shape).
        // M13: validate each entry's inner shape rather than accepting any
        // JSON array — SDKs that drop the ``id`` / ``function.name`` /
        // ``function.arguments`` fields would otherwise produce wire frames
        // the worker has no way to interpret.
        let tool_calls: Option<Vec<serde_json::Value>> = match item_obj.get("tool_calls") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::Array(arr)) => {
                for (tci, tc) in arr.iter().enumerate() {
                    let Some(tc_obj) = tc.as_object() else {
                        return bad(
                            &format!("messages[{idx}].tool_calls[{tci}] must be an object"),
                            Some(&format!("messages[{idx}].tool_calls[{tci}]")),
                            oai_code::INVALID_REQUEST,
                        );
                    };
                    // ``id`` — non-empty string
                    match tc_obj.get("id").and_then(|v| v.as_str()) {
                        Some(s) if !s.is_empty() => {}
                        _ => {
                            return bad(
                                &format!(
                                    "messages[{idx}].tool_calls[{tci}].id is required and must be a non-empty string"
                                ),
                                Some(&format!("messages[{idx}].tool_calls[{tci}].id")),
                                oai_code::INVALID_REQUEST,
                            );
                        }
                    }
                    // ``type`` — must be the literal string "function"
                    match tc_obj.get("type").and_then(|v| v.as_str()) {
                        Some("function") => {}
                        Some(other) => {
                            return bad(
                                &format!(
                                    "messages[{idx}].tool_calls[{tci}].type must be \"function\", got {other:?}"
                                ),
                                Some(&format!("messages[{idx}].tool_calls[{tci}].type")),
                                oai_code::INVALID_REQUEST,
                            );
                        }
                        None => {
                            return bad(
                                &format!(
                                    "messages[{idx}].tool_calls[{tci}].type is required and must be \"function\""
                                ),
                                Some(&format!("messages[{idx}].tool_calls[{tci}].type")),
                                oai_code::INVALID_REQUEST,
                            );
                        }
                    }
                    // ``function`` — object with name (string) + arguments (string)
                    let Some(func) = tc_obj.get("function").and_then(|v| v.as_object()) else {
                        return bad(
                            &format!(
                                "messages[{idx}].tool_calls[{tci}].function is required and must be an object"
                            ),
                            Some(&format!("messages[{idx}].tool_calls[{tci}].function")),
                            oai_code::INVALID_REQUEST,
                        );
                    };
                    match func.get("name").and_then(|v| v.as_str()) {
                        Some(s) if !s.is_empty() => {}
                        _ => {
                            return bad(
                                &format!(
                                    "messages[{idx}].tool_calls[{tci}].function.name is required and must be a non-empty string"
                                ),
                                Some(&format!(
                                    "messages[{idx}].tool_calls[{tci}].function.name"
                                )),
                                oai_code::INVALID_REQUEST,
                            );
                        }
                    }
                    // OpenAI ships ``arguments`` as a JSON-string (not an
                    // object). Require a string; the worker is responsible
                    // for further parsing.
                    match func.get("arguments") {
                        Some(serde_json::Value::String(_)) => {}
                        _ => {
                            return bad(
                                &format!(
                                    "messages[{idx}].tool_calls[{tci}].function.arguments is required and must be a JSON-string"
                                ),
                                Some(&format!(
                                    "messages[{idx}].tool_calls[{tci}].function.arguments"
                                )),
                                oai_code::INVALID_REQUEST,
                            );
                        }
                    }
                }
                Some(arr.clone())
            }
            Some(_) => {
                return bad(
                    &format!("messages[{idx}].tool_calls must be an array"),
                    Some(&format!("messages[{idx}].tool_calls")),
                    oai_code::INVALID_REQUEST,
                );
            }
        };
        // M13: ``tool_call_id`` is required when role == "tool" (it ties
        // the result back to the prior assistant tool_call), and is
        // forbidden on every other role. Today the parser silently
        // accepted it on any role, which let malformed tool-loop replays
        // through.
        let tool_call_id = match item_obj.get("tool_call_id") {
            None | Some(serde_json::Value::Null) => {
                if role == "tool" {
                    return bad(
                        &format!(
                            "messages[{idx}].tool_call_id is required on role:\"tool\" messages"
                        ),
                        Some(&format!("messages[{idx}].tool_call_id")),
                        oai_code::INVALID_REQUEST,
                    );
                }
                None
            }
            Some(serde_json::Value::String(s)) => {
                if role != "tool" {
                    return bad(
                        &format!(
                            "messages[{idx}].tool_call_id is only valid on role:\"tool\" messages (got role:{role:?})"
                        ),
                        Some(&format!("messages[{idx}].tool_call_id")),
                        oai_code::INVALID_REQUEST,
                    );
                }
                if s.is_empty() {
                    return bad(
                        &format!("messages[{idx}].tool_call_id must be a non-empty string"),
                        Some(&format!("messages[{idx}].tool_call_id")),
                        oai_code::INVALID_REQUEST,
                    );
                }
                Some(s.clone())
            }
            Some(_) => {
                return bad(
                    &format!("messages[{idx}].tool_call_id must be a string"),
                    Some(&format!("messages[{idx}].tool_call_id")),
                    oai_code::INVALID_REQUEST,
                );
            }
        };
        // ``content`` is required EXCEPT on an assistant message that
        // carries tool_calls (OpenAI sends content:null there). Tool and
        // normal messages still require a string content.
        // Images decoded from this message's ``image_url`` content parts.
        // Whether the model may actually accept them is gated after model
        // resolution (mirrors the grammar/tools capability gates) — parsing
        // here is capability-agnostic because the model isn't resolved yet.
        let mut message_images: Vec<publisher::ChatImage> = Vec::new();
        let mut message_videos: Vec<publisher::ChatVideo> = Vec::new();
        // Ordered text↔image layout, preserving the parts' original order so
        // the worker can interleave placeholders (vs. images-first). Only the
        // placeholder positions depend on this; bytes still ride
        // ``message_images`` in order. Populated only for the Array branch and
        // only forwarded when the message has ≥1 image (#1294).
        let mut content_parts: Vec<publisher::ContentPart> = Vec::new();
        let content = match item_obj.get("content") {
            Some(serde_json::Value::String(c)) => c.clone(),
            // OpenAI multimodal content-parts. Concatenate ``text`` parts and
            // decode ``image_url`` parts into ``message_images`` (the vision
            // capability gate runs after model resolution); record the ordered
            // layout in ``content_parts`` so interleaving survives to the worker.
            //
            // M13: parts with missing/non-string ``text`` (or no ``type``)
            // previously slipped through via ``filter_map`` — they now
            // reject as ``invalid_request`` so SDK bugs surface early.
            Some(serde_json::Value::Array(parts)) => {
                let mut text = String::new();
                for (pi, part) in parts.iter().enumerate() {
                    let Some(part_obj) = part.as_object() else {
                        return bad(
                            &format!("messages[{idx}].content[{pi}] must be an object"),
                            Some(&format!("messages[{idx}].content[{pi}]")),
                            oai_code::INVALID_REQUEST,
                        );
                    };
                    let ptype = match part_obj.get("type").and_then(|v| v.as_str()) {
                        Some(t) => t,
                        None => {
                            return bad(
                                &format!(
                                    "messages[{idx}].content[{pi}].type is required and must be a string"
                                ),
                                Some(&format!("messages[{idx}].content[{pi}].type")),
                                oai_code::INVALID_REQUEST,
                            );
                        }
                    };
                    match ptype {
                        "text" | "input_text" => match part_obj.get("text") {
                            Some(serde_json::Value::String(t)) => {
                                text.push_str(t);
                                content_parts
                                    .push(publisher::ContentPart::Text { text: t.clone() });
                            }
                            Some(_) => {
                                return bad(
                                    &format!("messages[{idx}].content[{pi}].text must be a string"),
                                    Some(&format!("messages[{idx}].content[{pi}].text")),
                                    oai_code::INVALID_REQUEST,
                                );
                            }
                            None => {
                                return bad(
                                    &format!(
                                        "messages[{idx}].content[{pi}].text is required for text content parts"
                                    ),
                                    Some(&format!("messages[{idx}].content[{pi}].text")),
                                    oai_code::INVALID_REQUEST,
                                );
                            }
                        },
                        "image_url" | "input_image" => {
                            let Some(image_url) = part_obj.get("image_url") else {
                                return bad(
                                    &format!(
                                        "messages[{idx}].content[{pi}].image_url is required for image content parts"
                                    ),
                                    Some(&format!("messages[{idx}].content[{pi}].image_url")),
                                    oai_code::INVALID_REQUEST,
                                );
                            };
                            total_images += 1;
                            if total_images > MAX_IMAGES_PER_REQUEST {
                                return bad(
                                    &format!(
                                        "too many images ({total_images}); maximum is {MAX_IMAGES_PER_REQUEST} per request"
                                    ),
                                    Some(&format!("messages[{idx}].content[{pi}].image_url")),
                                    oai_code::INVALID_REQUEST,
                                );
                            }
                            match decode_image_data_uri(image_url) {
                                Ok((data, format)) => {
                                    // Large work items (multi-MB images) are offloaded to
                                    // the object store by ``publish_generate`` and bounded
                                    // by the request body cap, so no inline-size gate here.
                                    message_images.push(publisher::ChatImage { data, format });
                                    content_parts.push(publisher::ContentPart::Image);
                                }
                                Err(reason) => {
                                    return bad(
                                        &format!("messages[{idx}].content[{pi}]: {reason}"),
                                        Some(&format!("messages[{idx}].content[{pi}].image_url")),
                                        oai_code::INVALID_REQUEST,
                                    );
                                }
                            }
                        }
                        "video_url" => {
                            let Some(video_url) = part_obj.get("video_url") else {
                                return bad(
                                    &format!(
                                        "messages[{idx}].content[{pi}].video_url is required for video content parts"
                                    ),
                                    Some(&format!("messages[{idx}].content[{pi}].video_url")),
                                    oai_code::INVALID_REQUEST,
                                );
                            };
                            total_videos += 1;
                            if total_videos > MAX_VIDEOS_PER_REQUEST {
                                return bad(
                                    &format!(
                                        "too many videos ({total_videos}); maximum is {MAX_VIDEOS_PER_REQUEST} per request"
                                    ),
                                    Some(&format!("messages[{idx}].content[{pi}].video_url")),
                                    oai_code::INVALID_REQUEST,
                                );
                            }
                            match decode_video_data_uri(video_url) {
                                Ok((data, format)) => {
                                    message_videos.push(publisher::ChatVideo {
                                        data,
                                        format: Some(format),
                                    });
                                    content_parts.push(publisher::ContentPart::Video);
                                }
                                Err(reason) => {
                                    return bad(
                                        &format!("messages[{idx}].content[{pi}]: {reason}"),
                                        Some(&format!("messages[{idx}].content[{pi}].video_url")),
                                        oai_code::INVALID_REQUEST,
                                    );
                                }
                            }
                        }
                        other => {
                            return bad(
                                &format!(
                                    "messages[{idx}].content[{pi}]: unsupported content part type '{other}'"
                                ),
                                Some(&format!("messages[{idx}].content[{pi}].type")),
                                oai_code::UNSUPPORTED_FIELD,
                            );
                        }
                    }
                }
                text
            }
            // OpenAI sends content:null on an assistant message that carries
            // tool_calls; ``get`` returns Some(Null) (not None), so match both.
            None | Some(serde_json::Value::Null) if role == "assistant" && tool_calls.is_some() => {
                String::new()
            }
            _ => {
                return bad(
                    &format!("messages[{idx}].content must be a string or content-part array"),
                    Some(&format!("messages[{idx}].content")),
                    oai_code::UNSUPPORTED_FIELD,
                );
            }
        };
        let has_images = !message_images.is_empty();
        let has_videos = !message_videos.is_empty();
        messages.push(publisher::ChatMessage {
            role,
            content,
            tool_calls,
            tool_call_id,
            images: if has_images {
                Some(message_images)
            } else {
                None
            },
            // Forward the ordered layout only for multimodal messages — a
            // text-only message keeps ``content_parts: None`` and renders from
            // ``content`` as before (no wire bloat, no behavior change).
            content_parts: if has_images || has_videos {
                Some(content_parts)
            } else {
                None
            },
            videos: if has_videos {
                Some(message_videos)
            } else {
                None
            },
        });
    }

    // -- token budget: max_completion_tokens preferred, fall back to max_tokens.
    // OpenAI treats max_tokens as optional (defaults server-side), so an
    // OpenAI-compatible surface must not hard-require it — generic clients
    // like Open WebUI omit it. When absent, default to a sane cap rather
    // than 400. Override the default via SIE_GATEWAY_DEFAULT_MAX_TOKENS.
    //
    // M1 hardening: present-but-invalid values (e.g. ``"16"``, ``-1``,
    // ``1.5``) must reject rather than silently falling back to the
    // default. Only the truly-absent / explicit-null case uses the
    // default. Inlined per-field rather than via a closure to avoid
    // ``clippy::result_large_err`` on a closure returning the large
    // ``ChatParamsResult`` error variant (mirrors the pattern used by
    // the penalty validation block below).
    let max_completion: Option<u32> = match obj.get("max_completion_tokens") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_u64() {
            Some(n) if (1..=u32::MAX as u64).contains(&n) => Some(n as u32),
            _ => {
                return bad(
                    "'max_completion_tokens' must be a positive integer",
                    Some("max_completion_tokens"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    };
    let max_tokens_legacy: Option<u32> = match obj.get("max_tokens") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_u64() {
            Some(n) if (1..=u32::MAX as u64).contains(&n) => Some(n as u32),
            _ => {
                return bad(
                    "'max_tokens' must be a positive integer",
                    Some("max_tokens"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    };
    let max_new_tokens = match (max_completion, max_tokens_legacy) {
        (Some(n), _) => n,
        (None, Some(n)) => n,
        (None, None) => {
            // The compile-time default is already a small positive u32;
            // the conversion below is total in practice.
            u32::try_from(default_max_tokens()).unwrap_or(u32::MAX)
        }
    };

    // -- sampling. Range-validate so NaN / inf / out-of-range samplers
    // never reach the worker.
    //
    // M1 hardening: present-but-non-numeric values (e.g. ``"0.5"``, bool,
    // object) must reject rather than being silently dropped via
    // ``and_then(as_f64)``. Only the truly-absent / explicit-null case
    // is accepted as "no override".
    let temperature = match obj.get("temperature") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && f >= 0.0 && f <= f32::MAX as f64 => Some(f as f32),
            _ => {
                return bad(
                    "'temperature' must be a finite number >= 0",
                    Some("temperature"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    };
    let top_p = match obj.get("top_p") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && f > 0.0 && f <= 1.0 => Some(f as f32),
            _ => {
                return bad(
                    "'top_p' must be a number in (0, 1]",
                    Some("top_p"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    };
    let stop = match obj.get("stop") {
        None => None,
        Some(v) => {
            // OpenAI accepts a string or array of strings. We accept
            // both; non-string scalars are rejected.
            if let Some(s) = v.as_str() {
                Some(vec![s.to_string()])
            } else if let Some(arr) = v.as_array() {
                let mut out: Vec<String> = Vec::with_capacity(arr.len());
                for entry in arr {
                    let Some(s) = entry.as_str() else {
                        return bad(
                            "'stop' must be a string or array of strings",
                            Some("stop"),
                            oai_code::INVALID_REQUEST,
                        );
                    };
                    out.push(s.to_string());
                }
                if out.is_empty() {
                    None
                } else {
                    Some(out)
                }
            } else {
                return bad(
                    "'stop' must be a string or array of strings",
                    Some("stop"),
                    oai_code::INVALID_REQUEST,
                );
            }
        }
    };

    // -- penalties: validate range [-2.0, 2.0] per OpenAI spec, then
    //    forward to the worker via :class:`ChatRequestParams`. NaN /
    //    null / non-numeric inputs reject as 400; absent → None →
    //    worker uses its default (typically 0.0 for penalties).
    //
    // Inlined per-field rather than via a closure to avoid
    // ``clippy::result_large_err`` on a closure returning the
    // large ``ChatParamsResult`` error variant. The branch logic is
    // simple enough that the duplication is cheaper than wrapping the
    // helper in ``Box<ChatParamsResult>``.
    let mut frequency_penalty: Option<f64> = None;
    if let Some(val) = obj.get("frequency_penalty") {
        if !val.is_null() {
            match val.as_f64() {
                Some(f) if f.is_finite() && (-2.0..=2.0).contains(&f) => {
                    frequency_penalty = Some(f);
                }
                _ => {
                    return bad(
                        "'frequency_penalty' must be a number in [-2.0, 2.0]",
                        Some("frequency_penalty"),
                        oai_code::INVALID_REQUEST,
                    );
                }
            }
        }
    }
    let mut presence_penalty: Option<f64> = None;
    if let Some(val) = obj.get("presence_penalty") {
        if !val.is_null() {
            match val.as_f64() {
                Some(f) if f.is_finite() && (-2.0..=2.0).contains(&f) => {
                    presence_penalty = Some(f);
                }
                _ => {
                    return bad(
                        "'presence_penalty' must be a number in [-2.0, 2.0]",
                        Some("presence_penalty"),
                        oai_code::INVALID_REQUEST,
                    );
                }
            }
        }
    }

    // -- top_k: non-OpenAI sampling knob (Together / Fireworks / vLLM).
    //    Integer >= 1; absent → model default (top-k disabled). Sent as
    //    a JSON integer; floats / non-integers / values < 1 reject.
    let mut top_k: Option<u32> = None;
    if let Some(val) = obj.get("top_k") {
        if !val.is_null() {
            match val.as_i64() {
                Some(k) if (1..=u32::MAX as i64).contains(&k) => {
                    top_k = Some(k as u32);
                }
                _ => {
                    return bad(
                        "'top_k' must be an integer >= 1",
                        Some("top_k"),
                        oai_code::INVALID_REQUEST,
                    );
                }
            }
        }
    }
    // -- repetition_penalty: non-OpenAI multiplicative penalty. Float in
    //    (0.0, 2.0] (1.0 = no penalty); absent → sampler default.
    let mut repetition_penalty: Option<f64> = None;
    if let Some(val) = obj.get("repetition_penalty") {
        if !val.is_null() {
            match val.as_f64() {
                Some(f) if f.is_finite() && f > 0.0 && f <= 2.0 => {
                    repetition_penalty = Some(f);
                }
                _ => {
                    return bad(
                        "'repetition_penalty' must be a number in (0.0, 2.0]",
                        Some("repetition_penalty"),
                        oai_code::INVALID_REQUEST,
                    );
                }
            }
        }
    }
    // -- min_tokens: SGLang ``sampling_params.min_new_tokens``. Integer
    //    >= 0; values >= u32::MAX or negative reject. Absent → no
    //    minimum. Workaround for stop-first artefacts (e.g. Qwen3.6
    //    greedy decoding occasionally emits the stop token first).
    let mut min_tokens: Option<u32> = None;
    if let Some(val) = obj.get("min_tokens") {
        if !val.is_null() {
            match val.as_i64() {
                Some(k) if (0..=u32::MAX as i64).contains(&k) => {
                    min_tokens = Some(k as u32);
                }
                _ => {
                    return bad(
                        "'min_tokens' must be an integer >= 0",
                        Some("min_tokens"),
                        oai_code::INVALID_REQUEST,
                    );
                }
            }
        }
    }
    // -- chat_template_kwargs: bounded kwargs for the tokenizer's
    //    ``apply_chat_template``. The worker merges them under the model
    //    YAML defaults at render time. Unknown keys reject here rather than
    //    crossing the queue as arbitrary tokenizer arguments.
    let mut chat_template_kwargs: Option<serde_json::Value> = None;
    if let Some(val) = obj.get("chat_template_kwargs") {
        if !val.is_null() {
            let Some(kwargs) = val.as_object() else {
                return bad(
                    "'chat_template_kwargs' must be an object",
                    Some("chat_template_kwargs"),
                    oai_code::INVALID_REQUEST,
                );
            };
            for key in kwargs.keys() {
                if !matches!(key.as_str(), "enable_thinking" | "guardian_config") {
                    return bad(
                        &format!("unsupported chat_template_kwargs key: {key}"),
                        Some(&format!("chat_template_kwargs.{key}")),
                        oai_code::UNSUPPORTED_FIELD,
                    );
                }
            }
            if let Some(enable_thinking) = kwargs.get("enable_thinking") {
                if !enable_thinking.is_boolean() {
                    return bad(
                        "'chat_template_kwargs.enable_thinking' must be a boolean",
                        Some("chat_template_kwargs.enable_thinking"),
                        oai_code::INVALID_REQUEST,
                    );
                }
            }
            if let Some(guardian_config) = kwargs.get("guardian_config") {
                let Some(guardian) = guardian_config.as_object() else {
                    return bad(
                        "'chat_template_kwargs.guardian_config' must be an object",
                        Some("chat_template_kwargs.guardian_config"),
                        oai_code::INVALID_REQUEST,
                    );
                };
                for key in guardian.keys() {
                    if key != "risk_name" {
                        return bad(
                            &format!("unsupported chat_template_kwargs.guardian_config key: {key}"),
                            Some(&format!("chat_template_kwargs.guardian_config.{key}")),
                            oai_code::UNSUPPORTED_FIELD,
                        );
                    }
                }
                match guardian
                    .get("risk_name")
                    .and_then(|risk_name| risk_name.as_str())
                {
                    Some(risk_name)
                        if !risk_name.is_empty() && risk_name.chars().count() <= 128 => {}
                    _ => {
                        return bad(
                            "'chat_template_kwargs.guardian_config.risk_name' must be a non-empty string of at most 128 characters",
                            Some("chat_template_kwargs.guardian_config.risk_name"),
                            oai_code::INVALID_REQUEST,
                        );
                    }
                }
            }
            chat_template_kwargs = Some(val.clone());
        }
    }

    // -- n: parsed and surfaced on :class:`ChatRequestParams.n` so the
    //    wire envelope (``GenerateParams.n``) drives the worker's
    //    candidate fan-out. ``n=1`` (or absent) is the implicit default;
    //    ``n>1`` is supported on both the non-streaming and streaming
    //    paths (see :func:`build_chat_completion_body` and the SSE
    //    per-``choice_index`` interleave).
    let n: Option<u32> = match obj.get("n") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_u64() {
            Some(0) => {
                return bad(
                    "'n' must be a positive integer",
                    Some("n"),
                    oai_code::INVALID_REQUEST,
                );
            }
            Some(n) if n <= 128 => Some(n as u32),
            Some(_) => {
                return bad(
                    "'n' must be in [1, 128]",
                    Some("n"),
                    oai_code::INVALID_REQUEST,
                );
            }
            None => {
                return bad(
                    "'n' must be an integer",
                    Some("n"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    };

    // OpenAI ``best_of``: generate N candidates, return the top ``n``. Range
    // [1, 128]; cross-field rules (best_of >= n, non-streaming) checked below.
    let best_of: Option<u32> = match obj.get("best_of") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_u64() {
            Some(b) if (1..=128).contains(&b) => Some(b as u32),
            _ => {
                return bad(
                    "'best_of' must be an integer in [1, 128]",
                    Some("best_of"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    };

    // Multi-LoRA: optional served-name of a LoRA adapter (SIE extension).
    // Non-empty string; the worker resolves it against the model's loaded
    // adapters (unknown name → error chunk).
    let lora_adapter: Option<String> = match obj.get("lora_adapter") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(_) => {
            return bad(
                "'lora_adapter' must be a non-empty string",
                Some("lora_adapter"),
                oai_code::INVALID_REQUEST,
            );
        }
    };

    // -- inert / accept-and-drop
    let _ = obj.get("user");
    // ``safety_identifier`` is intentionally NOT logged at any level
    // (decision 0.2 in plan §0). We just acknowledge its presence by
    // not rejecting it.
    let _ = obj.get("safety_identifier");
    // ``metadata`` / ``store`` / ``service_tier`` — standard OpenAI SDK
    // clients send these and SIE has no use for them. They are
    // type-checked, then dropped: never forwarded to the worker.
    for (fname, well_typed, expected) in [
        (
            "metadata",
            serde_json::Value::is_object as fn(&serde_json::Value) -> bool,
            "an object",
        ),
        ("store", serde_json::Value::is_boolean, "a boolean"),
        ("service_tier", serde_json::Value::is_string, "a string"),
    ] {
        if obj
            .get(fname)
            .is_some_and(|v| !v.is_null() && !well_typed(v))
        {
            return bad(
                &format!("'{fname}' must be {expected}"),
                Some(fname),
                oai_code::INVALID_REQUEST,
            );
        }
    }
    // ``seed`` — validate once across every generation route and preserve the
    // signed value on the worker wire. ``null`` and absent are both no-ops.
    let seed = match parse_seed_field(obj.get("seed")) {
        Ok(seed) => seed,
        Err(resp) => return ChatParamsResult::Err(resp),
    };
    // ``logprobs`` / ``top_logprobs`` — when ``logprobs: true`` the
    // worker forwards SGLang's ``return_logprob`` flag. ``top_logprobs``
    // ranges over ``[0, 20]`` per OpenAI's spec.
    let logprobs: Option<bool> = match obj.get("logprobs") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Bool(b)) => Some(*b),
        Some(_) => {
            return bad(
                "'logprobs' must be a boolean",
                Some("logprobs"),
                oai_code::INVALID_REQUEST,
            );
        }
    };
    let top_logprobs: Option<u32> = match obj.get("top_logprobs") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_u64() {
            Some(n) if n <= 20 => Some(n as u32),
            _ => {
                return bad(
                    "'top_logprobs' must be an integer in [0, 20]",
                    Some("top_logprobs"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    };
    // OpenAI rule: ``top_logprobs`` requires ``logprobs: true``.
    if matches!(top_logprobs, Some(n) if n > 0) && !matches!(logprobs, Some(true)) {
        return bad(
            "'top_logprobs' requires 'logprobs: true'",
            Some("top_logprobs"),
            oai_code::INVALID_REQUEST,
        );
    }
    // ``logit_bias`` — ``{token_id: bias_float}`` map. Gateway caps
    // the map size and per-value range so a giant or out-of-range
    // payload cannot DoS the worker's sampler.
    const MAX_LOGIT_BIAS_KEYS: usize = 1024;
    let logit_bias: Option<std::collections::BTreeMap<String, f64>> = match obj.get("logit_bias") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => {
            let Some(map) = v.as_object() else {
                return bad(
                    "'logit_bias' must be an object",
                    Some("logit_bias"),
                    oai_code::INVALID_REQUEST,
                );
            };
            if map.len() > MAX_LOGIT_BIAS_KEYS {
                return bad(
                    &format!("'logit_bias' has too many entries (max {MAX_LOGIT_BIAS_KEYS})"),
                    Some("logit_bias"),
                    oai_code::INVALID_REQUEST,
                );
            }
            let mut out = std::collections::BTreeMap::new();
            for (k, val) in map.iter() {
                if k.parse::<i64>().is_err() {
                    return bad(
                        &format!(
                            "'logit_bias' keys must be token-id integers as strings (got {k:?})"
                        ),
                        Some("logit_bias"),
                        oai_code::INVALID_REQUEST,
                    );
                }
                let f = val.as_f64().filter(|f| f.is_finite());
                let Some(f) = f else {
                    return bad(
                        "'logit_bias' values must be finite numbers",
                        Some("logit_bias"),
                        oai_code::INVALID_REQUEST,
                    );
                };
                if !(-100.0..=100.0).contains(&f) {
                    return bad(
                        "'logit_bias' values must be in [-100.0, 100.0]",
                        Some("logit_bias"),
                        oai_code::INVALID_REQUEST,
                    );
                }
                out.insert(k.clone(), f);
            }
            if out.is_empty() {
                None
            } else {
                Some(out)
            }
        }
    };
    let routing_key = obj
        .get("routing_key")
        .and_then(|v| v.as_str())
        .map(String::from);
    let prompt_cache_key = obj
        .get("prompt_cache_key")
        .and_then(|v| v.as_str())
        .map(String::from);

    // -- streaming (SSE). ``stream`` and ``stream_options`` are
    //    accepted; ``stream_options.include_usage`` is the only
    //    sub-key currently in the OpenAI spec and anything else
    //    inside that object is rejected explicitly so unknown future
    //    knobs surface as ``unsupported_field`` instead of being
    //    silently ignored.
    let stream = match obj.get("stream") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(_) => {
            return bad(
                "'stream' must be a boolean",
                Some("stream"),
                oai_code::INVALID_REQUEST,
            );
        }
    };
    let mut stream_include_usage = false;
    if let Some(opts) = obj.get("stream_options") {
        if !opts.is_null() {
            let Some(opts_obj) = opts.as_object() else {
                return bad(
                    "'stream_options' must be a JSON object",
                    Some("stream_options"),
                    oai_code::INVALID_REQUEST,
                );
            };
            for key in opts_obj.keys() {
                if key != "include_usage" {
                    return bad(
                        &format!("'stream_options.{key}' is not supported by this endpoint"),
                        Some(&format!("stream_options.{key}")),
                        oai_code::UNSUPPORTED_FIELD,
                    );
                }
            }
            if let Some(iu) = opts_obj.get("include_usage") {
                match iu {
                    serde_json::Value::Bool(b) => stream_include_usage = *b,
                    serde_json::Value::Null => {}
                    _ => {
                        return bad(
                            "'stream_options.include_usage' must be a boolean",
                            Some("stream_options.include_usage"),
                            oai_code::INVALID_REQUEST,
                        );
                    }
                }
            }
        }
    }
    // ``stream_options`` with ``stream:false`` is OpenAI-legal (the
    // options are simply ignored). We mirror that behaviour rather
    // than rejecting, so SDKs that always set both knobs together
    // still parse on the non-streaming path.

    // -- explicit rejects: unsupported features.
    //
    // ``response_format`` is handled separately below. ``tools``,
    // ``tool_choice``, ``parallel_tool_calls`` are validated further
    // below and plumbed through. The legacy OpenAI ``functions`` /
    // ``function_call`` keys remain rejected with a deprecation hint —
    // OpenAI itself recommends migrating to ``tools`` / ``tool_choice``.
    for &fname in &[
        "functions",
        "function_call",
        "modalities",
        "audio",
        "prediction",
        "verbosity",
    ] {
        if obj.contains_key(fname) {
            let message = if fname == "functions" || fname == "function_call" {
                format!("'{fname}' is deprecated by OpenAI; use 'tools' / 'tool_choice' instead")
            } else {
                format!("'{fname}' is not supported by this endpoint")
            };
            return ChatParamsResult::Err(
                (
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        message,
                        oai_type::INVALID_REQUEST,
                        Some(fname),
                        oai_code::UNSUPPORTED_FIELD,
                    )),
                )
                    .into_response(),
            );
        }
    }

    // -- tools / tool_choice / parallel_tool_calls (OpenAI tool calling).
    let tools = match obj.get("tools") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match validate_chat_tools(v) {
            Ok(t) => Some(t),
            Err(resp) => return ChatParamsResult::Err(resp),
        },
    };
    let tool_choice = match obj.get("tool_choice") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match validate_chat_tool_choice(v) {
            Ok(c) => Some(c),
            Err(resp) => return ChatParamsResult::Err(resp),
        },
    };
    let parallel_tool_calls = match obj.get("parallel_tool_calls") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Bool(b)) => Some(*b),
        Some(_) => {
            return bad(
                "'parallel_tool_calls' must be a boolean",
                Some("parallel_tool_calls"),
                oai_code::INVALID_REQUEST,
            );
        }
    };
    // SIE extension: ``schema_in_prompt: false`` keeps a ``json_schema``
    // response format out of the rendered prompt (the grammar still
    // constrains decoding). Absent or ``null`` → the profile decides.
    let schema_in_prompt = match obj.get("schema_in_prompt") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Bool(b)) => Some(*b),
        Some(_) => {
            return bad(
                "'schema_in_prompt' must be a boolean",
                Some("schema_in_prompt"),
                oai_code::INVALID_REQUEST,
            );
        }
    };
    // SIE extension: ``include_reasoning: true`` makes the model's reasoning
    // public as ``reasoning_content``. Absent or ``null`` keeps it private.
    let include_reasoning = match obj.get("include_reasoning") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Bool(b)) => Some(*b),
        Some(_) => {
            return bad(
                "'include_reasoning' must be a boolean",
                Some("include_reasoning"),
                oai_code::INVALID_REQUEST,
            );
        }
    };
    let reasoning_effort = match obj.get("reasoning_effort") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(value))
            if REASONING_EFFORT_VALUES.contains(&value.as_str()) =>
        {
            Some(value.clone())
        }
        Some(_) => {
            return bad(
                &reasoning_effort_malformed_message(),
                Some("reasoning_effort"),
                oai_code::INVALID_REQUEST,
            );
        }
    };
    // ``tool_choice`` without ``tools`` is meaningless; OpenAI itself
    // returns a 400 in that case. We mirror the behaviour so SDKs that
    // accidentally send ``tool_choice: "auto"`` on a plain chat call
    // see the rejection early rather than at a fictitious worker
    // capability check.
    if tool_choice.is_some() && tools.is_none() {
        return bad(
            "'tool_choice' requires 'tools' to be set",
            Some("tool_choice"),
            oai_code::INVALID_REQUEST,
        );
    }

    // Translate ``response_format`` → :class:`GrammarSpec`.
    // The translator runs after the reject-list so a future
    // ``response_format`` interaction with one of the rejected fields
    // (e.g. ``response_format`` + ``tools``) is still caught by the
    // simpler reject path above.
    let grammar = match obj.get("response_format") {
        None => None,
        Some(v) => match translate_response_format(v) {
            Ok(g) => g,
            Err(resp) => return ChatParamsResult::Err(resp),
        },
    };

    // Forced ``tool_choice`` ("required" / named function) and
    // ``response_format`` both drive constrained decoding on the worker;
    // they would compile two competing grammars onto one request. Reject
    // the combination early with a clear 400 rather than letting the
    // worker silently drop one. ``"auto"`` / ``"none"`` don't force a
    // grammar, so they remain compatible with ``response_format``.
    if tool_choice_forces(tool_choice.as_ref()) && grammar.is_some() {
        return bad(
            "'tool_choice' (\"required\" or a named function) cannot be combined with \
             'response_format' — both constrain decoding",
            Some("tool_choice"),
            oai_code::INVALID_REQUEST,
        );
    }

    // -- accept-list: any other key not in the known set is rejected.
    const ACCEPTED: &[&str] = &[
        "model",
        "messages",
        "max_completion_tokens",
        "max_tokens",
        "temperature",
        "top_p",
        "stop",
        "frequency_penalty",
        "presence_penalty",
        "top_k",
        "repetition_penalty",
        "min_tokens",
        "chat_template_kwargs",
        "n",
        "best_of",
        "lora_adapter",
        "user",
        "safety_identifier",
        "metadata",
        "store",
        "service_tier",
        "seed",
        "logprobs",
        "top_logprobs",
        "logit_bias",
        "prompt_cache_key",
        "routing_key",
        "response_format",
        "schema_in_prompt",
        "include_reasoning",
        "reasoning_effort",
        "stream",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "stream_options",
    ];
    for key in obj.keys() {
        if !ACCEPTED.contains(&key.as_str()) {
            return unsupported(key);
        }
    }

    // ``n>1`` is supported both non-streaming (terminal ``candidates[]`` → a
    // multi-entry ``choices`` array) and streaming (the worker fans the
    // candidates out as per-``choice_index`` SSE delta chunks). No reject.

    // ``best_of``: must be >= n, and (mirroring OpenAI) is non-streaming only.
    if let Some(b) = best_of {
        if b > 1 && stream {
            return bad(
                "'best_of' > 1 is not supported with stream:true (mirrors OpenAI)",
                Some("best_of"),
                oai_code::UNSUPPORTED_FIELD,
            );
        }
        if b < n.unwrap_or(1) {
            return bad(
                "'best_of' must be >= 'n'",
                Some("best_of"),
                oai_code::INVALID_REQUEST,
            );
        }
    }

    ChatParamsResult::Ok(ChatRequestParams {
        model,
        messages,
        max_new_tokens,
        temperature,
        top_p,
        stop,
        frequency_penalty,
        presence_penalty,
        top_k,
        repetition_penalty,
        min_tokens,
        chat_template_kwargs,
        routing_key,
        prompt_cache_key,
        grammar,
        schema_in_prompt,
        include_reasoning,
        reasoning_effort,
        stream,
        stream_include_usage,
        tools,
        tool_choice,
        parallel_tool_calls,
        seed,
        logit_bias,
        logprobs,
        top_logprobs,
        n,
        best_of,
        lora_adapter,
    })
}

/// Validate the OpenAI ``tools`` array.
///
/// Spec contract:
///
/// * Must be a non-empty JSON array.
/// * Each entry must be ``{type: "function", function: {name: string,
///   description?: string, parameters?: object}}``.
/// * ``function.name`` must match the OpenAI pattern
///   ``^[a-zA-Z0-9_-]{1,64}$``.
/// * ``function.parameters`` (when present) is checked as sent by
///   :func:`grammar::validate_tool_parameters`: the same size, depth,
///   node and unsupported-keyword caps as ``response_format.json_schema``,
///   but without ``$ref`` expansion, since tool schemas are never
///   compiled into a grammar.
///
/// Returns the original `Vec<Value>` (one entry per tool) on success
/// so the caller can plumb it verbatim through the wire envelope —
/// the worker doesn't need a richer Rust-side type today, and a
/// `Vec<Value>` keeps the JSON-shape boundary minimal.
#[allow(clippy::result_large_err)]
fn validate_chat_tools(v: &serde_json::Value) -> Result<Vec<serde_json::Value>, Response> {
    let bad = |msg: String, param: &str, code: &'static str| -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                msg,
                oai_type::INVALID_REQUEST,
                Some(param),
                code,
            )),
        )
            .into_response()
    };
    let Some(arr) = v.as_array() else {
        return Err(bad(
            "'tools' must be an array".to_string(),
            "tools",
            oai_code::INVALID_REQUEST,
        ));
    };
    if arr.is_empty() {
        return Err(bad(
            "'tools' must contain at least one entry".to_string(),
            "tools",
            oai_code::INVALID_REQUEST,
        ));
    }
    // Sanity-cap the array size before walking; an attacker that sneaks
    // past ``MAX_PROXY_BODY`` with a thousand tiny tools would still
    // cost a thousand schema walks. 64 is plenty in practice.
    if arr.len() > 64 {
        return Err(bad(
            format!("'tools' length {} exceeds limit (64)", arr.len()),
            "tools",
            oai_code::INVALID_REQUEST,
        ));
    }
    for (i, tool) in arr.iter().enumerate() {
        let Some(obj) = tool.as_object() else {
            return Err(bad(
                format!("tools[{i}] must be an object"),
                &format!("tools[{i}]"),
                oai_code::INVALID_REQUEST,
            ));
        };
        let kind = obj.get("type").and_then(|v| v.as_str());
        if kind != Some("function") {
            return Err(bad(
                format!("tools[{i}].type must be \"function\""),
                &format!("tools[{i}].type"),
                oai_code::INVALID_REQUEST,
            ));
        }
        let Some(func) = obj.get("function").and_then(|v| v.as_object()) else {
            return Err(bad(
                format!("tools[{i}].function must be an object"),
                &format!("tools[{i}].function"),
                oai_code::INVALID_REQUEST,
            ));
        };
        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
            return Err(bad(
                format!("tools[{i}].function.name must be a string"),
                &format!("tools[{i}].function.name"),
                oai_code::INVALID_REQUEST,
            ));
        };
        if name.is_empty() {
            return Err(bad(
                format!("tools[{i}].function.name must be non-empty"),
                &format!("tools[{i}].function.name"),
                oai_code::INVALID_REQUEST,
            ));
        }
        if name.len() > 64
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(bad(
                format!("tools[{i}].function.name must match ^[a-zA-Z0-9_-]{{1,64}}$"),
                &format!("tools[{i}].function.name"),
                oai_code::INVALID_REQUEST,
            ));
        }
        if let Some(desc) = func.get("description") {
            if !desc.is_string() && !desc.is_null() {
                return Err(bad(
                    format!("tools[{i}].function.description must be a string"),
                    &format!("tools[{i}].function.description"),
                    oai_code::INVALID_REQUEST,
                ));
            }
        }
        if let Some(strict) = func.get("strict") {
            if !strict.is_boolean() && !strict.is_null() {
                return Err(bad(
                    format!("tools[{i}].function.strict must be a boolean"),
                    &format!("tools[{i}].function.strict"),
                    oai_code::INVALID_REQUEST,
                ));
            }
        }
        if let Some(params) = func.get("parameters") {
            if !params.is_null() {
                let path = format!("tools[{i}].function.parameters");
                if let Err(rejection) = super::grammar::validate_tool_parameters(params, &path) {
                    return Err(bad(
                        format!("{path}: {}", rejection.message),
                        &rejection.param,
                        rejection.code,
                    ));
                }
            }
        }
    }
    Ok(arr.clone())
}

/// Whether a validated OpenAI ``tool_choice`` forces a call: ``"required"`` or a
/// named function ``{type:"function", function:{name}}``. The worker compiles a
/// forcing grammar for either.
fn tool_choice_forces(tool_choice: Option<&serde_json::Value>) -> bool {
    match tool_choice {
        Some(serde_json::Value::String(choice)) => choice == "required",
        Some(serde_json::Value::Object(_)) => true,
        _ => false,
    }
}

/// Validate OpenAI ``tool_choice``: ``"auto"`` / ``"none"`` /
/// ``"required"`` or ``{type:"function", function:{name}}``. Returns
/// the value unchanged on success so the caller can plumb it verbatim.
#[allow(clippy::result_large_err)]
fn validate_chat_tool_choice(v: &serde_json::Value) -> Result<serde_json::Value, Response> {
    let bad = |msg: String| -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                msg,
                oai_type::INVALID_REQUEST,
                Some("tool_choice"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response()
    };
    if let Some(s) = v.as_str() {
        return match s {
            "auto" | "none" | "required" => Ok(v.clone()),
            other => Err(bad(format!(
                "'tool_choice' string must be one of \"auto\", \"none\", \"required\" — got {other:?}"
            ))),
        };
    }
    let Some(obj) = v.as_object() else {
        return Err(bad("'tool_choice' must be a string or object".to_string()));
    };
    if obj.get("type").and_then(|v| v.as_str()) != Some("function") {
        return Err(bad("'tool_choice.type' must be \"function\"".to_string()));
    }
    let func = match obj.get("function").and_then(|v| v.as_object()) {
        Some(f) => f,
        None => {
            return Err(bad(
                "'tool_choice.function' must be an object with a 'name'".to_string(),
            ));
        }
    };
    let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
        return Err(bad(
            "'tool_choice.function.name' must be a string".to_string()
        ));
    };
    if name.is_empty() {
        return Err(bad(
            "'tool_choice.function.name' must be non-empty".to_string()
        ));
    }
    Ok(v.clone())
}

/// Every ``response_format.type`` [`translate_response_format`] accepts, in
/// the order its refusals list them. Keep in step with its match arms.
const RESPONSE_FORMAT_TYPES: &[&str] = &["json_schema", "json_object", "regex", "grammar"];

/// [`RESPONSE_FORMAT_TYPES`] as the refusal message lists them:
/// ``"json_schema", "json_object", "regex", "grammar"``.
fn supported_response_format_types() -> String {
    RESPONSE_FORMAT_TYPES
        .iter()
        .map(|t| format!("{t:?}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Translate the OpenAI ``response_format`` field into a
/// :class:`GrammarSpec`. Returns ``Ok(None)`` only for the (unusual)
/// case of an explicit JSON ``null``; otherwise the function either
/// produces a grammar or surfaces a 400.
///
/// Supported shape (matches OpenAI's August-2024 Structured Outputs
/// release):
///
/// ```jsonc
/// {
///   "type": "json_schema",
///   "json_schema": {
///     "name": "...",
///     "strict": true,
///     "schema": { ... }
///   }
/// }
/// ```
///
/// ``response_format.type == "json_object"`` (loose JSON without a
/// schema) is accepted and translated to a built-in generic JSON
/// schema (``{"type": "object", "additionalProperties": true}``). This
/// matches OpenAI's documented behaviour: any syntactically-valid JSON
/// object output. The grammar is tagged with ``label = "json_object"``
/// so cache/observability can distinguish it from caller-supplied
/// schemas.
#[allow(clippy::result_large_err)]
fn translate_response_format(
    v: &serde_json::Value,
) -> Result<Option<crate::queue::publisher::GrammarSpec>, Response> {
    let bad = |msg: String, param: &str, code: &'static str| -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                msg,
                oai_type::INVALID_REQUEST,
                Some(param),
                code,
            )),
        )
            .into_response()
    };

    if v.is_null() {
        return Ok(None);
    }
    let Some(obj) = v.as_object() else {
        return Err(bad(
            "'response_format' must be a JSON object".to_string(),
            "response_format",
            oai_code::INVALID_REQUEST,
        ));
    };
    let type_str = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
    match type_str {
        "json_schema" => {}
        "json_object" => {
            // OpenAI ``json_object`` mode: constrain output to any
            // syntactically-valid JSON object. We back this with a
            // built-in generic schema and the existing ``json_schema``
            // worker path; no schema walker traversal is needed because
            // the schema is trusted-internal. Tag it with
            // ``label = "json_object"`` so cache observability surfaces
            // the loose mode distinctly.
            let generic_schema = json!({
                "type": "object",
                "additionalProperties": true,
            });
            return Ok(Some(crate::queue::publisher::GrammarSpec::JsonSchema {
                value: generic_schema,
                label: Some("json_object".to_string()),
                strict: None,
            }));
        }
        "regex" => {
            // SIE/vLLM-style extension: constrain output to a regex over the
            // vocabulary. Reuse `parse_grammar` (length caps + reject metrics)
            // by handing it the `{regex: ...}` wrapper it already understands.
            let Some(regex) = obj.get("regex").and_then(|r| r.as_str()) else {
                return Err(bad(
                    "'response_format.regex' is required and must be a string".to_string(),
                    "response_format.regex",
                    oai_code::INVALID_REQUEST,
                ));
            };
            let mut wrapped = serde_json::Map::new();
            wrapped.insert("regex".to_string(), json!(regex));
            return match super::grammar::parse_grammar(&serde_json::Value::Object(wrapped)) {
                super::grammar::GrammarParseResult::Ok(g) => Ok(Some(g)),
                super::grammar::GrammarParseResult::Err(resp) => Err(resp),
            };
        }
        "grammar" => {
            // SIE/vLLM-style extension: a context-free grammar. `syntax`
            // selects the surface dialect (`ebnf` default, or `lark`); both
            // map to the `ebnf` sampling param (SGLang's backends accept Lark
            // there too), so we forward the source verbatim via the existing
            // `{ebnf: ...}` wrapper.
            let Some(grammar) = obj.get("grammar").and_then(|g| g.as_str()) else {
                return Err(bad(
                    "'response_format.grammar' is required and must be a string".to_string(),
                    "response_format.grammar",
                    oai_code::INVALID_REQUEST,
                ));
            };
            if let Some(syntax) = obj.get("syntax") {
                let ok = syntax.as_str().is_some_and(|s| s == "ebnf" || s == "lark");
                if !ok {
                    return Err(bad(
                        "'response_format.syntax' must be \"ebnf\" or \"lark\"".to_string(),
                        "response_format.syntax",
                        oai_code::INVALID_REQUEST,
                    ));
                }
            }
            let mut wrapped = serde_json::Map::new();
            wrapped.insert("ebnf".to_string(), json!(grammar));
            return match super::grammar::parse_grammar(&serde_json::Value::Object(wrapped)) {
                super::grammar::GrammarParseResult::Ok(g) => Ok(Some(g)),
                super::grammar::GrammarParseResult::Err(resp) => Err(resp),
            };
        }
        "" => {
            return Err(bad(
                format!(
                    "'response_format.type' is required; supported types: {}",
                    supported_response_format_types()
                ),
                "response_format.type",
                oai_code::INVALID_REQUEST,
            ));
        }
        other => {
            return Err(bad(
                format!(
                    "'response_format.type' = {other:?} is not supported; supported types: {}",
                    supported_response_format_types()
                ),
                "response_format.type",
                oai_code::UNSUPPORTED_FIELD,
            ));
        }
    }

    let Some(js) = obj.get("json_schema").and_then(|v| v.as_object()) else {
        return Err(bad(
            "'response_format.json_schema' must be an object".to_string(),
            "response_format.json_schema",
            oai_code::INVALID_REQUEST,
        ));
    };
    let Some(schema) = js.get("schema") else {
        return Err(bad(
            "'response_format.json_schema.schema' is required".to_string(),
            "response_format.json_schema.schema",
            oai_code::INVALID_REQUEST,
        ));
    };
    let label = js.get("name").and_then(|v| v.as_str()).map(String::from);
    let strict = js.get("strict").and_then(|v| v.as_bool());

    // Run the schema through the shared safety-cap walker so chat
    // requests cannot bypass depth / size / reject-list limits. The
    // input shape is ``{json_schema: <schema>}`` — same wrapper the
    // SIE-native grammar parser sees — so we synthesise that shape
    // here.
    let mut wrapped = serde_json::Map::new();
    wrapped.insert("json_schema".to_string(), schema.clone());
    if let Some(name) = js.get("name") {
        wrapped.insert("label".to_string(), name.clone());
    }
    if let Some(s) = js.get("strict") {
        wrapped.insert("strict".to_string(), s.clone());
    }
    match super::grammar::parse_grammar_at(
        &serde_json::Value::Object(wrapped),
        "response_format.json_schema.schema",
    ) {
        super::grammar::GrammarParseResult::Ok(g) => {
            // ``parse_grammar`` builds a :class:`GrammarSpec` from the
            // wrapped form. Re-attach the OpenAI label/strict in case
            // the wrapper above dropped them (it shouldn't, but
            // defence-in-depth — the strict flag has wire effect).
            match g {
                crate::queue::publisher::GrammarSpec::JsonSchema { value, .. } => {
                    Ok(Some(crate::queue::publisher::GrammarSpec::JsonSchema {
                        value,
                        label,
                        strict,
                    }))
                }
                other => Ok(Some(other)),
            }
        }
        super::grammar::GrammarParseResult::Err(resp) => Err(resp),
    }
}

/// Compose the OpenAI ``chat.completion`` response body from an
/// aggregated :class:`StreamOutcome`.
///
/// Returns ``Err(Response)`` with a 500 ``malformed_worker_response``
/// envelope when the worker's terminal chunk omitted the ``usage``
/// block — the OpenAI envelope requires it, and synthesising one would
/// silently lose accounting accuracy.
#[allow(clippy::result_large_err)]
fn build_chat_completion_body(
    model: &str,
    request_id: &str,
    outcome: &crate::queue::streaming::StreamOutcome,
    include_reasoning: bool,
) -> Result<Vec<u8>, Response> {
    let Some(usage) = outcome.usage.as_ref() else {
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json_openai_error(
                "worker terminal chunk omitted required 'usage' block",
                oai_type::SERVER_ERROR,
                None,
                oai_code::MALFORMED_WORKER_RESPONSE,
            )),
        )
            .into_response());
    };
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // OpenAI logprobs envelope (`{content: [...], refusal: null}`) or null.
    let logprobs_value = |lps: Option<&Vec<Value>>| match lps {
        Some(content) => json!({ "content": content, "refusal": Value::Null }),
        None => Value::Null,
    };
    let choices: Vec<Value> = if outcome.candidates.is_empty() {
        // Single-candidate path (`n == 1`, the default). When the worker
        // collected tool calls, surface them on ``message.tool_calls`` with
        // ``content: null`` (per the OpenAI non-streaming contract); else the
        // assistant text.
        let mut message = serde_json::Map::new();
        message.insert("role".to_string(), json!("assistant"));
        if let Some(tcs) = outcome.tool_calls.as_ref() {
            message.insert("content".to_string(), Value::Null);
            let arr: Vec<Value> = tcs
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": tc.kind,
                        "function": { "name": tc.name, "arguments": tc.arguments }
                    })
                })
                .collect();
            message.insert("tool_calls".to_string(), Value::Array(arr));
        } else {
            message.insert("content".to_string(), json!(outcome.text));
        }
        if let Some(reasoning) = outcome.reasoning.get(&0).filter(|_| include_reasoning) {
            message.insert("reasoning_content".to_string(), json!(reasoning));
        }
        vec![json!({
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": map_chat_finish_reason(&outcome.finish_reason),
            "logprobs": logprobs_value(outcome.logprobs.as_ref()),
        })]
    } else {
        // Multi-candidate path (`n > 1`): one ``choices[]`` entry per
        // candidate, each with its own text, finish_reason, logprobs, and
        // (H5 non-streaming) tool_calls. ``usage`` is the worker's
        // aggregate (prompt counted once, completion summed). When a
        // candidate's ``tool_calls`` is populated, the OpenAI non-
        // streaming contract says ``message.content`` is ``null`` and
        // ``message.tool_calls`` carries the array.
        outcome
            .candidates
            .iter()
            .enumerate()
            .map(|(i, cand)| {
                let mut message = serde_json::Map::new();
                message.insert("role".to_string(), json!("assistant"));
                if let Some(tcs) = cand.tool_calls.as_ref() {
                    if !tcs.is_empty() {
                        message.insert("content".to_string(), Value::Null);
                        message.insert("tool_calls".to_string(), Value::Array(tcs.clone()));
                    } else {
                        message.insert("content".to_string(), json!(cand.text));
                    }
                } else {
                    message.insert("content".to_string(), json!(cand.text));
                }
                let reasoning = cand
                    .reasoning_content
                    .as_ref()
                    .or_else(|| outcome.reasoning.get(&(i as u32)))
                    .filter(|_| include_reasoning);
                if let Some(reasoning) = reasoning {
                    message.insert("reasoning_content".to_string(), json!(reasoning));
                }
                json!({
                    "index": i,
                    "message": Value::Object(message),
                    "finish_reason": map_chat_finish_reason(
                        cand.finish_reason.as_deref().unwrap_or(&outcome.finish_reason),
                    ),
                    "logprobs": logprobs_value(cand.logprobs.as_ref()),
                })
            })
            .collect()
    };
    let body = json!({
        "id": format!("chatcmpl-{}", request_id),
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": choices,
        // OpenAI `system_fingerprint`: a stable per-(model, gateway-build)
        // backend-config identifier (see `system_fingerprint`). Present and
        // identical in shape on both the blocking and streaming responses.
        "system_fingerprint": system_fingerprint(model),
        "usage": usage
    });
    Ok(serde_json::to_vec(&body).unwrap_or_default())
}

/// Map a SIE-native ``finish_reason`` onto the OpenAI vocabulary.
///
/// SIE-native values include ``stop``, ``length``, ``error``,
/// ``cancelled``. OpenAI accepts ``stop`` | ``length`` | ``tool_calls``
/// | ``content_filter`` | ``function_call``. Unknown SIE values map to
/// ``stop`` so SDKs that strictly validate the enum still parse the
/// response.
fn map_chat_finish_reason(sie: &str) -> &'static str {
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

/// Resolve a request's ``model`` string into the canonical model id + its
/// bundle, applying the registry rules and OpenAI-shaped error envelopes.
/// Shared by `/v1/chat/completions` and `/v1/completions`.
// The Err variant is a fully-built HTTP error Response (large by nature); these
// resolution helpers return it for the caller to `return` directly, mirroring
// the handlers' own pattern.
#[allow(clippy::result_large_err)]
pub(crate) fn resolve_model_and_bundle(
    state: &AppState,
    model_spec: &str,
    ext: &axum::http::Extensions,
) -> Result<(ResolvedModelSpec, String), Response> {
    resolve_model_and_bundle_with_aliases(state, &state.model_aliases(), model_spec, ext)
}

/// [`resolve_model_and_bundle`] against one alias map the caller already
/// read, so a caller that resolves the spec again sees the same aliases even
/// when the control plane replaces them in between.
#[allow(clippy::result_large_err)]
pub(crate) fn resolve_model_and_bundle_with_aliases(
    state: &AppState,
    aliases: &std::collections::HashMap<String, String>,
    model_spec: &str,
    ext: &axum::http::Extensions,
) -> Result<(ResolvedModelSpec, String), Response> {
    let resolved = resolve_model_spec_with_aliases(aliases, model_spec, |m| {
        state.model_registry.resolve_canonical_model_name(m)
    });
    let ResolvedModelSpec {
        bundle: bundle_override,
        model: model_name,
        ..
    } = resolved.clone();
    let bundle_override_ref = if bundle_override.is_empty() {
        None
    } else {
        Some(bundle_override.as_str())
    };
    // #1841 org-scoped visibility (mirrors resolve_routing for the OpenAI body
    // routes): a custom model hidden from this caller is treated as absent — the
    // identical MODEL_NOT_FOUND 404 the block below emits, echoing the CALLER's
    // string under the same template so neither the id nor the wording can tell
    // "hidden from you" apart from "does not exist" (#2542). Gates the RESOLVED
    // id. No-op in OSS (policy None).
    if state
        .model_access_policy
        .as_ref()
        .is_some_and(|p| !p.visible(&model_name, ext))
    {
        return Err((
            StatusCode::NOT_FOUND,
            Json(unknown_model_openai_body(
                model_spec,
                &not_found_hint(state, ext, model_spec),
            )),
        )
            .into_response());
    }
    // #2542 deployment serving policy on the RESOLVED id (mirrors `resolve_routing`
    // for the OpenAI body routes): the authoritative refusal for a model this
    // deployment does not serve. Decided post-alias/`__`/case, so a registry alias
    // pointing at a refused model cannot slip past an edge gate that only ever saw
    // the caller's raw string. After `visible` (the no-oracle 404 wins), before the
    // sealed branch. No-op in OSS (policy None).
    if let Some(refusal) = state
        .model_access_policy
        .as_ref()
        .and_then(|p| p.serving_refusal(&model_name, ext))
    {
        return Err(refusal);
    }
    // #1841 sealed dispatch (OpenAI body routes): an org-registered custom model
    // has no catalog bundle, so short-circuit with the synthetic sealed bundle
    // rather than dead-ending at MODEL_NOT_FOUND below. The engine/pool override
    // happens in `resolve_generation_route`, which re-consults the same policy on
    // the same id. Ownership is already proven by `visible()` above.
    if let Some(route) = state
        .model_access_policy
        .as_ref()
        .and_then(|p| p.sealed_route(&model_name, ext))
    {
        return Ok((resolved, route.bundle));
    }
    if !alias_lora_is_declared(state, &resolved) {
        return Err((
            StatusCode::NOT_FOUND,
            Json(unknown_model_openai_body(
                model_spec,
                &not_found_hint(state, ext, model_spec),
            )),
        )
            .into_response());
    }
    let bundle = if state.model_registry.model_exists(&model_name) {
        match state
            .model_registry
            .resolve_bundle(&model_name, bundle_override_ref)
        {
            Ok(b) => b,
            Err(ResolveError::ModelNotFound(e)) => {
                return Err((
                    StatusCode::NOT_FOUND,
                    Json(json_openai_error(
                        e.to_string(),
                        oai_type::MODEL_NOT_FOUND,
                        Some("model"),
                        oai_code::MODEL_NOT_FOUND,
                    )),
                )
                    .into_response());
            }
            Err(ResolveError::BundleConflict(e)) => {
                return Err((
                    StatusCode::CONFLICT,
                    Json(json_openai_error(
                        e.to_string(),
                        oai_type::INVALID_REQUEST,
                        Some("model"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response());
            }
        }
    } else if state.model_registry.has_any_models() {
        return Err((
            StatusCode::NOT_FOUND,
            // The caller's string, never the resolved one — see the
            // visibility gate above (#2542).
            Json(unknown_model_openai_body(
                model_spec,
                &not_found_hint(state, ext, model_spec),
            )),
        )
            .into_response());
    } else if bundle_override.is_empty() {
        "default".to_string()
    } else {
        bundle_override
    };
    Ok((resolved, bundle))
}

/// The routing context resolved from request headers + the model's bundle:
/// machine profile, effective pool, bundle config hash, the bound work
/// publisher, plus audit fields. Produced by [`resolve_generation_route`].
struct ResolvedRoute {
    dispatch_model: String,
    require_execution_authority_v1: bool,
    fallback_reason: Option<FallbackTrigger>,
    physical_lane: PhysicalLane,
    bundle: String,
    gpu: String,
    engine: String,
    admission_pool: String,
    effective_pool: String,
    effective_machine_profile: String,
    bundle_config_hash: String,
    model_revision: Option<String>,
    work_publisher: Arc<dyn WorkDispatcher>,
    token_id: String,
    content_length: i64,
}

/// Resolve GPU/pool routing from headers, validate them, pick the effective
/// pool (or surface an OpenAI-shaped 503 provisioning response), and bind the
/// work publisher. Shared by the chat + completions handlers; the OpenAI-shaped
/// errors are identical across both. `requested_model` is the model as the
/// caller sent it, which a provisioning response names.
#[allow(clippy::result_large_err, clippy::too_many_arguments)]
async fn resolve_generation_route(
    state: &AppState,
    hdr: &HeaderMap,
    bundle: &str,
    requested_model: &str,
    customer_model: &str,
    dispatch_model: &str,
    request_intent: GenerationRequestIntent,
    explicit_bundle_override: &str,
    ext: &axum::http::Extensions,
    bridge_allowed: bool,
    token_limit: (u32, &'static str),
    metric_labels_slot: Option<&telemetry::MetricLabelsSlot>,
) -> Result<ResolvedRoute, Response> {
    let bridge_allowed =
        bridge_allowed && generation_bridge_allowed(state, ext, customer_model, request_intent);
    let bridge = ext.get::<RemoteFallbackOverride>();
    let dispatch_model = bridge.map_or(dispatch_model, |RemoteFallbackOverride(plan)| {
        plan.model.as_str()
    });
    let bundle = bridge.map_or(bundle, |RemoteFallbackOverride(plan)| plan.bundle.as_str());
    if let Some(response) =
        generation_token_cap_response(state, dispatch_model, token_limit.0, token_limit.1, None)
    {
        return Err(response);
    }
    // #1841 sealed dispatch: an org-registered custom model routes to its own
    // sealed sandbox, not a catalog bundle. Force the synthetic (gpu, pool) =
    // ("sealed", "sealed") so `resolve_effective_pool` below matches the registered
    // sealed worker lane (header-based profile/pool resolution would pick a catalog
    // pool), and pin `engine = "sealed"` (the dispatcher's sole routing
    // discriminator) instead of the bundle-derived engine — a bundle-less "sealed"
    // would otherwise fall back to DEFAULT_ENGINE and mis-route to the shared
    // catalog lane, a silent isolation failure. Ownership is already proven by the
    // visibility gate in `resolve_model_and_bundle`; re-consulting the same policy
    // on the same id is a pure, cheap id-shape check.
    let sealed = state
        .model_access_policy
        .as_ref()
        .and_then(|p| p.sealed_route(customer_model, ext));
    let governed = match (&sealed, bridge) {
        (Some(_), _) => None,
        (None, Some(RemoteFallbackOverride(plan))) => {
            governed_bridge_route(state, ext, customer_model, request_intent, plan)?
        }
        (None, None) => {
            governed_generation_route(state, customer_model, dispatch_model, request_intent)?
        }
    };
    if let Some(route) = governed.as_ref() {
        if !explicit_bundle_override.is_empty() && explicit_bundle_override != route.bundle {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    format!(
                        "Bundle override '{}' conflicts with the deployment route for this model",
                        explicit_bundle_override
                    ),
                    oai_type::INVALID_REQUEST,
                    Some("model"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
        match state
            .model_registry
            .resolve_bundle(&route.model, Some(&route.bundle))
        {
            Ok(resolved) if resolved == route.bundle => {}
            _ => {
                return Err(governed_generation_route_failure(
                    customer_model,
                    request_intent,
                    "compiled bundle is incompatible with the physical model",
                ));
            }
        }
    }
    let bundle = governed
        .as_ref()
        .map_or_else(|| bundle.to_string(), |route| route.bundle.clone());
    // Machine-profile + pool resolution, shared with the primitive path via
    // `resolve_profile_and_pool`. Errors are rendered here in the OpenAI
    // envelope (`json_openai_error`), preserving the compat surface.
    // #1841: a sealed custom-model route carries its own machine profile + pool,
    // so it short-circuits catalog profile/pool resolution entirely.
    let (gpu, pool_name, gpu_configured) = if let Some(route) = &sealed {
        (route.machine_profile.clone(), route.pool.clone(), true)
    } else if let Some(route) = governed.as_ref() {
        let route = governed_profile_and_pool(state, hdr, route)?;
        (route.gpu, route.pool_name, route.gpu_configured)
    } else if let Some(RemoteFallbackOverride(plan)) = bridge {
        (String::new(), plan.pool.clone(), true)
    } else {
        match resolve_profile_and_pool(state, hdr, customer_model).await {
            Ok(ProfilePoolRoute {
                gpu,
                pool_name,
                gpu_configured,
            }) => (gpu, pool_name, gpu_configured),
            Err(ProfilePoolError::InvalidHeader { header }) => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        format!("{header} header must be valid UTF-8"),
                        oai_type::INVALID_REQUEST,
                        Some(header),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response());
            }
            Err(ProfilePoolError::InvalidPool) => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        "Invalid pool name: only [A-Za-z0-9_-] are allowed (max 128 chars)"
                            .to_string(),
                        oai_type::INVALID_REQUEST,
                        Some("X-SIE-Pool"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response());
            }
            Err(ProfilePoolError::PoolMismatch { message }) => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        message,
                        oai_type::INVALID_REQUEST,
                        Some("X-SIE-Pool"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response());
            }
        }
    };

    if !gpu_configured {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json_openai_error(
                format!("GPU type '{gpu}' is not configured in this cluster."),
                oai_type::SERVER_ERROR,
                Some("X-SIE-MACHINE-PROFILE"),
                oai_code::TRANSPORT_FAILURE,
            )),
        )
            .into_response());
    }

    let Some(work_publisher_arc) = state.work_publisher.clone() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json_openai_error(
                "Rust gateway is queue-only, but NATS JetStream is unavailable",
                oai_type::SERVER_ERROR,
                None,
                oai_code::TRANSPORT_FAILURE,
            )),
        )
            .into_response());
    };

    let Some(hash_pool) = queue_pool_for_request(Some(&state.pool_manager), &pool_name).await
    else {
        let requested_pool = normalize_pool_name(&pool_name);
        return Err(build_pool_not_found_response_for_surface(
            &requested_pool,
            ProvisioningSurface::OpenAiCompat,
        ));
    };
    let (bundle_config_hash, model_revision, uses_catalog_scope, served_by) = state
        .model_registry
        .serving_execution_evidence(&bundle, &hash_pool, dispatch_model);
    ServingDisclosure::record_evidence(ext, served_by.clone());
    FallbackAttempt::record_model(ext, dispatch_model, "generate");
    if let Some(RemoteFallbackOverride(plan)) = bridge {
        if plan.config_hash != bundle_config_hash
            || served_by.as_ref() != Some(&plan.served_by)
            || plan.revision != model_revision
        {
            return Err(endpoint_error_response(
                "generate",
                StatusCode::SERVICE_UNAVAILABLE,
                err_code::QUEUE_UNAVAILABLE,
                oai_type::SERVER_ERROR,
                oai_code::TRANSPORT_FAILURE,
                None,
                "Bridge execution evidence changed before dispatch",
            ));
        }
    }
    if let Some(response) =
        remote_control_response("generate", hdr, served_by.as_ref(), &bundle_config_hash)
    {
        return Err(response);
    }
    if !catalog_execution_hash_is_ready(&bundle_config_hash, uses_catalog_scope) {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json_openai_error(
                "Model execution evidence is unavailable while configuration converges",
                oai_type::SERVER_ERROR,
                None,
                oai_code::TRANSPORT_FAILURE,
            )),
        )
            .into_response());
    }
    // #1841: pin the sealed engine marker (see the top-of-fn note); a bundle-less
    // "sealed" bundle has no BundleInfo, so the else-branch would yield DEFAULT_ENGINE.
    let engine = match &sealed {
        Some(route) => route.engine.clone(),
        None => state
            .model_registry
            .get_bundle_info(&bundle)
            .map(|info| info.engine)
            .unwrap_or_else(|| crate::types::bundle::DEFAULT_ENGINE.to_string()),
    };
    if let Some(plan) = threshold_remote_plan_for_request(
        state,
        hdr,
        ext,
        customer_model,
        "generate",
        None,
        bridge_allowed,
        explicit_bundle_override,
        Some(request_intent),
    ) {
        let mut remote_ext = ext.clone();
        remote_ext.insert(RemoteFallbackOverride(plan));
        return Box::pin(resolve_generation_route(
            state,
            hdr,
            &bundle,
            requested_model,
            customer_model,
            dispatch_model,
            request_intent,
            explicit_bundle_override,
            &remote_ext,
            bridge_allowed,
            token_limit,
            metric_labels_slot,
        ))
        .await;
    }

    let lookup = resolve_effective_pool_for_model(
        &state.registry,
        Some(&state.pool_manager),
        &bundle,
        &gpu,
        &pool_name,
        &bundle_config_hash,
        dispatch_model,
    )
    .await;
    let demand_pool = lookup.demand_pool.clone();
    let admission_pool = lookup.admission_pool.clone();
    let pending_demand_profiles = lookup.pending_demand_profiles.clone();
    for profile in &pending_demand_profiles {
        if let Some(lane) = state
            .demand_tracker
            .resolve_lane(&demand_pool, profile, &bundle)
        {
            state.demand_tracker.record(&lane);
        }
    }
    let effective_route = match lookup.resolution {
        PoolResolution::Route(route) => route,
        PoolResolution::PoolNotFound(pool) => {
            return Err(build_pool_not_found_response_for_surface(
                &pool,
                ProvisioningSurface::OpenAiCompat,
            ));
        }
        PoolResolution::Provisioning => {
            let trigger = cold_fallback_trigger(
                state,
                dispatch_model,
                &demand_pool,
                &pending_demand_profiles,
                &bundle,
                &bundle_config_hash,
                &admission_pool,
            )
            .await;
            let estimate = ProvisioningEstimate::new(
                state,
                cold_lane_targets(
                    &demand_pool,
                    &pending_demand_profiles,
                    &bundle,
                    dispatch_model,
                ),
                RouteKind::Compatibility,
            );
            let refusal = build_provisioning_response_for_surface(
                requested_model,
                estimate,
                ProvisioningSurface::OpenAiCompat,
            );
            let attempt = ext.get::<FallbackAttempt>();
            let plan = fallback_plan_for_request(
                state,
                hdr,
                ext,
                customer_model,
                bridge_allowed,
                explicit_bundle_override,
                trigger,
                request_intent,
            );
            let Some(plan) = plan else {
                return Err(refusal);
            };
            let attempt = attempt.expect("bridge requires request record");
            assert!(attempt.begin(refusal, trigger));
            let mut remote_ext = ext.clone();
            remote_ext.insert(RemoteFallbackOverride(plan.clone()));
            return Box::pin(resolve_generation_route(
                state,
                hdr,
                &plan.bundle,
                requested_model,
                customer_model,
                &plan.model,
                request_intent,
                "",
                &remote_ext,
                false,
                token_limit,
                metric_labels_slot,
            ))
            .await;
        }
    };
    let effective_pool = effective_route.pool_name;
    let effective_machine_profile = effective_route.machine_profile;
    let Some(physical_lane) =
        state
            .demand_tracker
            .resolve_lane(&demand_pool, &effective_machine_profile, &bundle)
    else {
        error!(
            pool = %demand_pool,
            machine_profile = %effective_machine_profile,
        bundle = %bundle,
            "resolved generation route is absent from configured physical KEDA lane catalog"
        );
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json_openai_error(
                "Resolved worker lane is not configured for autoscaling".to_string(),
                oai_type::SERVER_ERROR,
                None,
                oai_code::TRANSPORT_FAILURE,
            )),
        )
            .into_response());
    };

    // The HTTP metrics middleware installed this shared slot before the handler
    // consumed the request body. Fill it after canonical routing so all three
    // OpenAI generation surfaces report the profile actually used. Rejections
    // before a route exists intentionally remain `unknown`.
    if let Some(slot) = metric_labels_slot {
        slot.set(telemetry::MetricLabels {
            machine_profile: effective_machine_profile.clone(),
            model: customer_model.to_string(),
        });
    }

    if let Some(resp) = capped_lane_admission_response(
        state,
        &admission_pool,
        &demand_pool,
        &effective_machine_profile,
        &bundle,
        requested_model,
        dispatch_model,
        ProvisioningSurface::OpenAiCompat,
        RouteKind::Compatibility,
    )
    .await
    {
        return Err(resp);
    }

    if transport_lane_provisioning(
        state,
        &effective_pool,
        &effective_machine_profile,
        &bundle,
        dispatch_model,
    ) {
        if let Some(plan) = fallback_plan_for_request(
            state,
            hdr,
            ext,
            customer_model,
            bridge_allowed,
            explicit_bundle_override,
            FallbackTrigger::Provisioning,
            request_intent,
        ) {
            let target = lane_wake_target(
                &effective_pool,
                &effective_machine_profile,
                &bundle,
                dispatch_model,
            );
            let estimate =
                ProvisioningEstimate::new(state, vec![target.clone()], RouteKind::Compatibility);
            let woken = warm_local_model(
                state,
                work_publisher_arc.as_ref(),
                &physical_lane,
                target,
                &engine,
                &bundle_config_hash,
            )
            .await;
            let refusal = build_provisioning_response_for_surface(
                requested_model,
                estimate,
                ProvisioningSurface::OpenAiCompat,
            );
            if !woken {
                return Err(refusal);
            }
            let attempt = ext
                .get::<FallbackAttempt>()
                .expect("plan requires a request record");
            assert!(attempt.begin(refusal, FallbackTrigger::Provisioning));
            let mut remote_ext = ext.clone();
            remote_ext.insert(RemoteFallbackOverride(plan.clone()));
            return Box::pin(resolve_generation_route(
                state,
                hdr,
                &plan.bundle,
                requested_model,
                customer_model,
                &plan.model,
                request_intent,
                "",
                &remote_ext,
                false,
                token_limit,
                metric_labels_slot,
            ))
            .await;
        }
    }

    if fallback_plan_for_request(
        state,
        hdr,
        ext,
        customer_model,
        bridge_allowed,
        explicit_bundle_override,
        FallbackTrigger::Saturated,
        request_intent,
    )
    .is_some()
        || fallback_plan_for_request(
            state,
            hdr,
            ext,
            customer_model,
            bridge_allowed,
            explicit_bundle_override,
            FallbackTrigger::Unhealthy,
            request_intent,
        )
        .is_some()
    {
        if let Some(trigger) = local_spill_trigger(
            state,
            dispatch_model,
            &effective_pool,
            &effective_machine_profile,
            &bundle,
            &bundle_config_hash,
            &admission_pool,
        )
        .await
        {
            if let Some(plan) = fallback_plan_for_request(
                state,
                hdr,
                ext,
                customer_model,
                bridge_allowed,
                explicit_bundle_override,
                trigger,
                request_intent,
            ) {
                state.demand_tracker.record(&physical_lane);
                let attempt = ext
                    .get::<FallbackAttempt>()
                    .expect("plan requires a request record");
                assert!(attempt.begin(local_spill_refusal("generate", trigger), trigger));
                let mut remote_ext = ext.clone();
                remote_ext.insert(RemoteFallbackOverride(plan.clone()));
                return Box::pin(resolve_generation_route(
                    state,
                    hdr,
                    &plan.bundle,
                    requested_model,
                    customer_model,
                    &plan.model,
                    request_intent,
                    "",
                    &remote_ext,
                    false,
                    token_limit,
                    metric_labels_slot,
                ))
                .await;
            }
        }
    }

    if let Some(plan) = fallback_plan_for_request(
        state,
        hdr,
        ext,
        customer_model,
        bridge_allowed,
        explicit_bundle_override,
        FallbackTrigger::ModelLoading,
        request_intent,
    ) {
        let admitted = state
            .pool_manager
            .admitted_worker_names_for_capped_lane(
                &admission_pool,
                &effective_machine_profile,
                &bundle,
            )
            .await;
        let loaded = state.registry.ring_snapshot_for_admitted(
            dispatch_model,
            &effective_pool,
            &effective_machine_profile,
            &bundle,
            &bundle_config_hash,
            admitted.as_ref(),
        );
        if loaded.is_empty() {
            if let Ok(target) = execution_authority_target(
                state,
                dispatch_model,
                &effective_pool,
                &effective_machine_profile,
                &bundle,
                &bundle_config_hash,
                &admission_pool,
                None,
            )
            .await
            {
                let refusal = model_loading_refusal("generate");
                if !warm_local_model(
                    state,
                    work_publisher_arc.as_ref(),
                    &physical_lane,
                    target,
                    &engine,
                    &bundle_config_hash,
                )
                .await
                {
                    return Err(refusal);
                }
                let attempt = ext
                    .get::<FallbackAttempt>()
                    .expect("plan requires a request record");
                assert!(attempt.begin(refusal, FallbackTrigger::ModelLoading));
                let mut remote_ext = ext.clone();
                remote_ext.insert(RemoteFallbackOverride(plan.clone()));
                return Box::pin(resolve_generation_route(
                    state,
                    hdr,
                    &plan.bundle,
                    requested_model,
                    customer_model,
                    &plan.model,
                    request_intent,
                    "",
                    &remote_ext,
                    false,
                    token_limit,
                    metric_labels_slot,
                ))
                .await;
            }
        }
    }

    let token_id = request_token_id(hdr);
    let content_length = hdr
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(-1);

    Ok(ResolvedRoute {
        dispatch_model: dispatch_model.to_string(),
        require_execution_authority_v1: forbid_requires_execution_authority(
            state,
            hdr,
            customer_model,
        ) || bridge.is_some(),
        fallback_reason: bridged_fallback_reason(ext),
        physical_lane,
        bundle,
        gpu,
        engine,
        admission_pool,
        effective_pool,
        effective_machine_profile,
        bundle_config_hash,
        model_revision,
        work_publisher: work_publisher_arc,
        token_id,
        content_length,
    })
}

/// Rewrite a grammar-constrained request's dispatch model id to the model's
/// declared ``grammar_profile`` variant (e.g. ``no-spec``), in place.
///
/// Shared by every grammar-capable surface (``/v1/chat/completions`` and the
/// native ``/v1/generate`` path) so they route identically. NEXTN/MTP
/// speculative decoding bypasses SGLang's Outlines grammar FSM (leaks
/// out-of-schema keys, truncates mid-JSON), so a model whose default profile is
/// speculative points ``grammar_profile`` at a non-speculative profile. The
/// target is resolved off the request's *base* model
/// (``ModelRegistry::grammar_route_variant``). An explicit sibling variant may
/// name a profile-scoped non-speculative twin that preserves its context,
/// hardware launch shape, and thinking mode; otherwise it uses the model-wide
/// fallback. The grammar-safe variant itself is a no-op (same bundle/pool/lane
/// — only the worker-loaded model changes). Call this BEFORE the capability/LoRA
/// gates and resolve those gates against the routed variant: the variant
/// preserves the base capabilities but narrows the profile-scoped LoRA
/// allow-list, so a gate run against the base would accept an adapter the
/// dispatched profile does not serve. The rewritten (DISPATCH) id governs only
/// the NATS subject + work item; the caller keeps the requested (DISPLAY) id for
/// the response body, success metrics, and audit log. Invoke ONLY when a grammar
/// is present. Keeps the requested id when no profile is declared. A declared
/// grammar profile whose variant is absent from the registry returns
/// [`GrammarProfileUnavailable`]: serving the grammar on the requested profile
/// would bypass the grammar backend, so callers reject the request with
/// ``400 unsupported_field`` instead.
///
/// Both grammar-capable surfaces (``/v1/generate`` and ``/v1/chat/completions``)
/// now route *before* their capability/LoRA gates so those validate against the
/// routed variant. This is safe because grammar capabilities are model/task-level
/// (identical across a model's profiles), so the gate verdict is the same on the
/// base and the routed variant.
/// `pub` so the managed cost-estimate dry run (#2435) applies the SAME rewrite
/// before rating. `profile` is a rate-key dimension and this rewrite decides it
/// for every grammar-constrained generation, so an estimate that skipped it
/// would quote `profile="default"` for a request admission holds under
/// `profile="{grammar_profile}"` — a different price, or a confident 200 for a
/// request the live path finds unpriced.
pub fn route_grammar_to_profile(
    registry: &crate::state::model_registry::ModelRegistry,
    model: &mut String,
) -> Result<(), GrammarProfileUnavailable> {
    use crate::state::model_registry::GrammarRoute;
    match registry.grammar_route_variant(model) {
        GrammarRoute::Rewrite(variant) => {
            tracing::info!(
                base = %model,
                variant = %variant,
                "routing grammar-constrained request to non-speculative profile variant"
            );
            *model = variant;
            Ok(())
        }
        GrammarRoute::Keep => Ok(()),
        GrammarRoute::MissingVariant(grammar_profile) => {
            tracing::error!(
                base = %model,
                grammar_profile = %grammar_profile,
                "declared grammar_profile variant not in registry; rejecting grammar-constrained request"
            );
            Err(GrammarProfileUnavailable { grammar_profile })
        }
    }
}

/// A model routes grammar-constrained requests to a profile variant that the
/// registry does not hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrammarProfileUnavailable {
    pub grammar_profile: String,
}

impl GrammarProfileUnavailable {
    fn message(&self, display_model: &str) -> String {
        format!(
            "grammar-constrained generation for model '{display_model}' requires profile '{}', which is not served",
            self.grammar_profile
        )
    }
}

#[utoipa::path(
    post,
    path = "/v1/chat/completions",
    tag = "inference",
    description = "OpenAI-compatible chat completions. This surface supports the blocking, \
                   non-streaming subset of the OpenAI Chat Completions API. \
                   See the ``messages``-shaped /v1/generate work-item shape for the \
                   underlying contract.",
    request_body = crate::openapi::ChatCompletionRequest,
    params(
        ("X-SIE-MACHINE-PROFILE" = Option<String>, Header, description = "Preferred GPU or machine profile"),
        ("X-SIE-Pool" = Option<String>, Header, description = "Explicit pool routing override"),
        ("X-SIE-SDK-Version" = Option<String>, Header, description = "Client SDK version for skew warnings")
    ),
    responses(
        (status = 200, description = "Chat completion response", body = crate::openapi::ChatCompletionResponse),
        (status = 400, description = "Invalid or unsupported request", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 404, description = "Model not found", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 413, description = "Request body is too large", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 500, description = "Worker emitted malformed response", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 503, description = "Provisioning in progress, queue unavailable, or model loading", body = crate::openapi::OpenAIErrorEnvelope),
    )
)]
pub async fn proxy_chat(State(state): State<Arc<AppState>>, mut req: Request) -> Response {
    if let Some(response) = invalid_remote_header_response("generate", req.headers()) {
        return response;
    }
    check_sdk_version(req.headers());
    let disclosure = ServingDisclosure::install(&mut req);
    let fallback = FallbackAttempt::install(&mut req);
    let metric_labels_slot = req
        .extensions()
        .get::<telemetry::MetricLabelsSlot>()
        .cloned();

    // M5: extract the inbound W3C trace context and open a
    // gateway-side span as its child. Poll-scoped instrumentation keeps
    // the span current while the handler runs so `publish_generate_streaming`
    // picks up *this* span's context when it calls
    // `inject_current_context` to populate the work envelope.
    //
    // When no `traceparent` header is present the extracted context
    // is empty and the span we open becomes a new trace root. Either
    // way the envelope carries a valid traceparent the worker can
    // continue. We attach via `tracing-opentelemetry`'s set_parent
    // so the structured logs emitted on the existing `tracing::*`
    // call-sites become part of the same OTel span tree.
    let parent_cx = managed_request_parent(&req);
    let chat_span = tracing::info_span!(
        "gateway.proxy_chat",
        http.route = "/v1/chat/completions",
        sie.routing_key_kind = tracing::field::Empty,
        sie.model = tracing::field::Empty,
        sie.request_id = tracing::field::Empty,
    );
    {
        use tracing_opentelemetry::OpenTelemetrySpanExt;
        let _ = chat_span.set_parent(parent_cx);
    }
    // Poll-scoped instrumentation is thread-hop-safe. A guard returned by
    // `Span::enter()` must not cross the handler's awaits because Tokio may
    // resume the future on a different worker thread.
    async move {
        let mut response = proxy_chat_inner(state, req, metric_labels_slot).await;
        disclosure.stamp(response.status(), response.headers_mut());
        fallback.finish(response)
    }
    .instrument(chat_span)
    .await
}

async fn proxy_chat_inner(
    state: Arc<AppState>,
    req: Request,
    metric_labels_slot: Option<telemetry::MetricLabelsSlot>,
) -> Response {
    let max_chat_body = compat_request_body_limit("/v1/chat/completions");
    let hdr = req.headers().clone();
    let (parts, body) = req.into_parts(); // keep extensions (caller identity) for the #1841 gate
    let body_bytes = match to_bytes(body, max_chat_body).await {
        Ok(b) => b,
        Err(e) => {
            let (status, _, message) = request_body_error(&e, max_chat_body);
            return (
                status,
                Json(json_openai_error(
                    message,
                    oai_type::INVALID_REQUEST,
                    None,
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response();
        }
    };

    let body_json: serde_json::Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    format!("invalid JSON: {e}"),
                    oai_type::INVALID_REQUEST,
                    None,
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response();
        }
    };

    let mut params = match chat_params_from_json(&body_json) {
        ChatParamsResult::Ok(p) => p,
        ChatParamsResult::Err(resp) => {
            return resp;
        }
    };

    // -- model registry resolution (mirrors proxy_request, but the
    //    model comes from the body rather than the path). Shared with
    //    /v1/completions via resolve_model_and_bundle.
    let (resolved, bundle) =
        match resolve_model_and_bundle(&state, &params.model, &parts.extensions) {
            Ok(resolved) => resolved,
            Err(resp) => return resp,
        };
    let model_name = resolved.model.clone();

    // Grammar routing (follow-up: chat-path gate ordering). Resolve the model's
    // declared ``grammar_profile`` variant and compute the DISPATCH id BEFORE the
    // capability/LoRA gates below, so the gates validate against — and the work
    // item dispatches to — the profile the request actually runs on. The
    // profile-scoped LoRA allow-list is narrowed per variant, so gating the base
    // would accept an adapter the ``:no-spec`` profile does not serve. The
    // DISPLAY id (``model_name``) stays the requested model for the response
    // body, success metrics, and audit log. Equal to ``model_name`` unless a
    // grammar is present and a variant exists. See ``route_grammar_to_profile``.
    // A forced ``tool_choice`` or a ``strict`` tool also compiles a grammar on
    // the worker (see ``ChatRequestParams::tools_require_grammar``).
    let mut dispatch_model = model_name.clone();
    let constrains_decoding = params.constrains_decoding();
    if constrains_decoding {
        if let Err(unavailable) =
            route_grammar_to_profile(&state.model_registry, &mut dispatch_model)
        {
            let param = if params.grammar.is_some() {
                "response_format"
            } else {
                "tools"
            };
            return (
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    unavailable.message(&model_name),
                    oai_type::INVALID_REQUEST,
                    Some(param),
                    oai_code::UNSUPPORTED_FIELD,
                )),
            )
                .into_response();
        }
    }
    if let Err(refusal) =
        select_alias_generate_lora(&state, &resolved, &dispatch_model, &mut params.lora_adapter)
    {
        return refusal.response("chat", &params.model, false);
    }
    ServingDisclosure::record(&state, &parts.extensions, &dispatch_model);
    if let Some(response) =
        unsupported_operation_response(&state, "chat", "generate", &dispatch_model, &model_name)
    {
        return response;
    }

    // -- per-request max_output_tokens cap from model config + grammar capability.
    //    Gates resolve against the routed DISPATCH model so the profile-scoped
    //    LoRA allow-list and capabilities match the profile that will serve.
    if let Some(info) = state.model_registry.get_model_info(&dispatch_model) {
        if let Some(response) = unsupported_streaming_response(
            &state.model_registry,
            &dispatch_model,
            &model_name,
            params.stream,
        ) {
            return response;
        }
        // Multi-LoRA: pre-validate the requested adapter against the
        // *selected profile's* advertised served-names — not the union
        // across profiles. The chat path has no explicit profile
        // parameter; profile selection happens via the model spec
        // (``model:profile`` resolves to a variant entry whose
        // ``profile_configs`` only holds the resolved profile under
        // ``"default"``), so looking up ``"default"`` here works for
        // both the base entry (default profile) and any variant entry
        // (which was narrowed at construction time). Closes M10:
        // previously a chat request for model ``M`` (profile
        // ``default``) could pass an adapter that was only configured
        // for profile ``a100``, then fail opaquely on the worker.
        // The LoRA an alias pins was checked against this profile above.
        if let Some(req_lora) = params
            .lora_adapter
            .as_deref()
            .filter(|_| resolved.lora.is_none())
        {
            match validate_lora_for_profile(&info, "default", req_lora) {
                LoraValidation::Ok => {}
                // ``"default"`` is always considered a known profile by
                // ``validate_lora_for_profile`` (workers synthesize a
                // default at load time), so ``UnknownProfile`` cannot
                // be returned on the chat path — collapse both
                // rejection arms into the same ``unknown_lora_adapter``
                // response that's been the chat-gate contract since A.
                LoraValidation::UnknownProfile | LoraValidation::UnknownAdapter => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json_openai_error(
                            format!("unknown lora_adapter '{req_lora}' for model '{model_name}'"),
                            oai_type::INVALID_REQUEST,
                            Some("lora_adapter"),
                            oai_code::UNKNOWN_LORA_ADAPTER,
                        )),
                    )
                        .into_response();
                }
            }
        }
        if let Some(g) = params.grammar.as_ref() {
            if let Err(resp) = super::grammar::check_capability(
                g,
                info.info_extras.grammar_capabilities.as_deref(),
                &model_name,
            ) {
                return resp;
            }
        }
        // Tool-calling capability gate. ``tools`` requires
        // ``tasks.generate.capabilities.tools: true`` on the model
        // YAML; older models without that flag (or non-generation
        // models) reject with 400 ``unsupported_field`` so SDKs see a
        // clear failure rather than a silent passthrough that
        // produces garbled output.
        if params.tools.is_some() {
            let supported = info.info_extras.tools_supported.unwrap_or(false);
            if !supported {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        format!("Model '{model_name}' does not support tool calling"),
                        oai_type::INVALID_REQUEST,
                        Some("tools"),
                        oai_code::UNSUPPORTED_FIELD,
                    )),
                )
                    .into_response();
            }
        }
        if let Some(value) = params.reasoning_effort.as_deref() {
            if let Some(message) = info.reasoning_effort_refusal(value, &model_name) {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        message,
                        oai_type::INVALID_REQUEST,
                        Some("reasoning_effort"),
                        oai_code::UNSUPPORTED_FIELD,
                    )),
                )
                    .into_response();
            }
        }
        // Vision capability gate. ``image_url`` content parts were decoded
        // into ``ChatMessage.images`` capability-agnostically (the model
        // wasn't resolved yet); reject here unless the model YAML declares
        // ``inputs.image: true``. Mirrors the grammar validation gates.
        let has_images = params
            .messages
            .iter()
            .any(|m| m.images.as_ref().is_some_and(|imgs| !imgs.is_empty()));
        if has_images {
            // Vision *generation* requires both image input AND a generation
            // task — ``inputs.image`` alone is also set by encode-only image
            // models (CLIP/SigLIP), which must not accept a chat image request.
            let image_supported = info.info_extras.supports_vision_generation();
            if !image_supported {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        format!("Model '{model_name}' does not support image input"),
                        oai_type::INVALID_REQUEST,
                        Some("messages"),
                        oai_code::UNSUPPORTED_FIELD,
                    )),
                )
                    .into_response();
            }
        }
        let has_videos = params
            .messages
            .iter()
            .any(|m| m.videos.as_ref().is_some_and(|videos| !videos.is_empty()));
        if has_videos && !info.info_extras.supports_video_generation() {
            return (
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    format!("Model '{model_name}' does not support video input"),
                    oai_type::INVALID_REQUEST,
                    Some("messages"),
                    oai_code::UNSUPPORTED_FIELD,
                )),
            )
                .into_response();
        }
    } else if params.grammar.is_some() {
        // No model info means we cannot determine grammar capabilities;
        // safer to reject than to publish work the model cannot honour.
        return (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                format!("Model '{model_name}' does not support grammar (no model info)"),
                oai_type::INVALID_REQUEST,
                Some("response_format"),
                oai_code::UNSUPPORTED_FIELD,
            )),
        )
            .into_response();
    } else if params.tools.is_some() {
        // Same defensive rejection for ``tools`` when the model is
        // unknown — safer than publishing work the model cannot
        // honour.
        return (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                format!("Model '{model_name}' does not support tool calling (no model info)"),
                oai_type::INVALID_REQUEST,
                Some("tools"),
                oai_code::UNSUPPORTED_FIELD,
            )),
        )
            .into_response();
    } else if params.reasoning_effort.is_some() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                format!("Model '{model_name}' does not support reasoning_effort"),
                oai_type::INVALID_REQUEST,
                Some("reasoning_effort"),
                oai_code::UNSUPPORTED_FIELD,
            )),
        )
            .into_response();
    } else if params
        .messages
        .iter()
        .any(|m| m.images.as_ref().is_some_and(|imgs| !imgs.is_empty()))
    {
        // Same defensive rejection for image input when the model is
        // unknown — safer than publishing vision work the model can't honour.
        return (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                format!("Model '{model_name}' does not support image input (no model info)"),
                oai_type::INVALID_REQUEST,
                Some("messages"),
                oai_code::UNSUPPORTED_FIELD,
            )),
        )
            .into_response();
    } else if params
        .messages
        .iter()
        .any(|m| m.videos.as_ref().is_some_and(|videos| !videos.is_empty()))
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                format!("Model '{model_name}' does not support video input (no model info)"),
                oai_type::INVALID_REQUEST,
                Some("messages"),
                oai_code::UNSUPPORTED_FIELD,
            )),
        )
            .into_response();
    }

    // -- headers → GPU/pool routing, effective-pool selection, publisher bind.
    //    Shared with /v1/completions via resolve_generation_route.
    let ResolvedRoute {
        dispatch_model,
        require_execution_authority_v1,
        fallback_reason,
        physical_lane,
        bundle,
        gpu,
        engine,
        admission_pool,
        effective_pool,
        effective_machine_profile,
        bundle_config_hash,
        model_revision,
        work_publisher: work_publisher_arc,
        token_id,
        content_length,
    } = match resolve_generation_route(
        &state,
        &hdr,
        &bundle,
        &params.model,
        &model_name,
        &dispatch_model,
        if constrains_decoding {
            GenerationRequestIntent::Grammar
        } else {
            GenerationRequestIntent::Default
        },
        &resolved.bundle,
        &parts.extensions,
        // A remote profile does not serve the LoRA an alias pins.
        resolved.lora.is_none() && !native_request_has_profile_selector(&body_bytes, false),
        (params.max_new_tokens, "max_completion_tokens"),
        metric_labels_slot.as_ref(),
    )
    .await
    {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let start = Instant::now();

    // Copied out BEFORE the params are consumed into `WorkParams` below.
    let requested_model = params.model.clone();
    let stream = params.stream;
    let stream_include_usage = params.stream_include_usage;
    let include_reasoning = params.include_reasoning == Some(true);
    let mut work_params = params.into_work_params();
    work_params.require_execution_authority_v1 = require_execution_authority_v1;
    work_params.fallback_reason = fallback_reason;

    // SSE branch — when `stream: true` we hand off to the SSE
    // response builder. The non-streaming aggregating path below is
    // untouched. The SSE builder uses the same streaming pipeline
    // (chunk envelopes on `_INBOX.{router_id}.{request_id}`,
    // `StreamCollector`, cancel guard, first-chunk-timeout
    // republish-to-pool) but installs a broadcast tap on the
    // collector so each chunk is forwarded to the HTTP client as it
    // arrives instead of being aggregated.
    if stream {
        return super::sse::build_sse_response(super::sse::SseParams {
            prefetch_first_output: parts
                .extensions
                .get::<FallbackAttempt>()
                .is_some_and(FallbackAttempt::active),
            local_serving_model: FallbackAttempt::defer_local_stream(&parts.extensions),
            state: state.as_ref(),
            work_publisher: work_publisher_arc,
            physical_lane: physical_lane.clone(),
            requested_model,
            model: model_name.clone(),
            dispatch_model: dispatch_model.clone(),
            bundle: bundle.clone(),
            engine: engine.clone(),
            gpu: effective_machine_profile.clone(),
            pool: effective_pool.clone(),
            admission_pool: admission_pool.clone(),
            bundle_config_hash: bundle_config_hash.clone(),
            work_params,
            endpoint: super::sse::SseEndpoint::Chat {
                include_usage: stream_include_usage,
                include_reasoning,
            },
            route: RouteKind::Compatibility,
        })
        .await;
    }

    let driver = run_streaming_generate(
        &state,
        work_publisher_arc,
        &physical_lane,
        &requested_model,
        &model_name,
        &dispatch_model,
        &bundle,
        &engine,
        &effective_machine_profile,
        &effective_pool,
        &admission_pool,
        &bundle_config_hash,
        &work_params,
        RouteKind::Compatibility,
    )
    .await;

    let StreamingDriverOk {
        outcome,
        request_id,
        publish_elapsed,
        wait_elapsed,
    } = match driver {
        Ok(ok) => ok,
        Err(err) => return build_streaming_error_response(&err),
    };
    let elapsed = start.elapsed();

    let body_bytes =
        match build_chat_completion_body(&model_name, &request_id, &outcome, include_reasoning) {
            Ok(b) => b,
            Err(resp) => return resp,
        };

    state.registry.record_request("queue").await;
    emit_audit_log(AuditEntry {
        event: "proxy_request".to_string(),
        method: "POST".to_string(),
        endpoint: "chat".to_string(),
        status: 200,
        token_id,
        model: model_name.clone(),
        pool: effective_pool.clone(),
        gpu: gpu.clone(),
        worker: format!("queue:{request_id}"),
        latency_ms: elapsed.as_millis() as u64,
        body_bytes: content_length,
    });

    let mut response = Response::builder()
        .status(StatusCode::OK)
        .body(Body::from(body_bytes))
        .unwrap();
    response.headers_mut().insert(
        HeaderName::from_static("content-type"),
        HeaderValue::from_static("application/json"),
    );
    response.headers_mut().insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    response.headers_mut().insert(
        HeaderName::from_static("x-sie-server-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    insert_buffered_generation_model_revision_header(
        response.headers_mut(),
        model_revision.as_deref(),
        &bundle_config_hash,
        &outcome,
    );
    insert_stream_execution_identity_header(response.headers_mut(), &outcome);
    insert_stream_execution_binding_header(response.headers_mut(), &outcome);
    response.headers_mut().insert(
        HeaderName::from_static("x-sie-request-id"),
        HeaderValue::from_str(&request_id).unwrap_or_else(|_| HeaderValue::from_static("")),
    );
    insert_duration_header(
        response.headers_mut(),
        "x-queue-publish-time",
        publish_elapsed,
    );
    insert_duration_header(response.headers_mut(), "x-queue-wait-time", wait_elapsed);
    if let Ok(val) = HeaderValue::from_str(&format!("queue:{request_id}")) {
        response
            .headers_mut()
            .insert(HeaderName::from_static("x-sie-worker"), val);
    }
    response
}

/// Parsed, validated `/v1/completions` (legacy OpenAI Completions) request.
/// Raw-prompt continuation — no chat template — via `GenerateInput::Prompt`.
struct CompletionsParams {
    model: String,
    prompt: String,
    max_new_tokens: u32,
    temperature: Option<f32>,
    top_p: Option<f32>,
    stop: Option<Vec<String>>,
    frequency_penalty: Option<f64>,
    presence_penalty: Option<f64>,
    seed: Option<i64>,
    stream: bool,
    /// OpenAI ``stream_options.include_usage`` — when ``true`` the SSE stream
    /// emits a trailing usage-only ``text_completion`` chunk before ``[DONE]``.
    /// Unknown / non-boolean ``stream_options`` are rejected by the parser.
    stream_include_usage: bool,
}

impl CompletionsParams {
    /// The EXACT `WorkParams` a validated `/v1/completions` body dispatches
    /// with. Extracted (not copied) for the same reason as
    /// [`ChatRequestParams::into_work_params`] — see #2435.
    fn into_work_params(self) -> publisher::WorkParams {
        publisher::WorkParams {
            generate: Some(publisher::GenerateParams {
                input: publisher::GenerateInput::Prompt {
                    prompt: self.prompt,
                },
                max_new_tokens: self.max_new_tokens,
                temperature: self.temperature,
                top_p: self.top_p,
                stop: self.stop,
                frequency_penalty: self.frequency_penalty,
                presence_penalty: self.presence_penalty,
                seed: self.seed,
                ..Default::default()
            }),
            ..Default::default()
        }
    }
}

enum CompletionsParamsResult {
    Ok(CompletionsParams),
    Err(Response),
}

/// The `(model, WorkParams)` a `/v1/completions` body dispatches with. See
/// [`chat_completions_dispatch_inputs`], including the `dead_code` note.
#[allow(clippy::result_large_err, dead_code)]
pub fn completions_dispatch_inputs(
    body: &serde_json::Value,
) -> Result<(String, publisher::WorkParams), Response> {
    match completions_params_from_json(body) {
        CompletionsParamsResult::Ok(params) => {
            let model = params.model.clone();
            Ok((model, params.into_work_params()))
        }
        CompletionsParamsResult::Err(response) => Err(response),
    }
}

/// Parse + validate a `/v1/completions` body. MVP scope: a single `prompt`
/// string (or 1-element array), non-streaming, single-candidate; `echo`,
/// `suffix`, `logprobs`, `best_of` are out of scope. Errors use the OpenAI
/// envelope so SDKs surface a precise `param`/`code`.
///
/// Validation is strict (H3 hardening): unrecognized top-level fields,
/// known-out-of-scope fields (``echo`` / ``suffix`` / ``logprobs`` /
/// ``best_of``), and present-but-wrong-type sampler / token-cap values
/// all surface as 400 rather than being silently coerced.
fn completions_params_from_json(body: &serde_json::Value) -> CompletionsParamsResult {
    let bad = |msg: &str, param: Option<&str>, code: &'static str| {
        CompletionsParamsResult::Err(
            (
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    msg.to_string(),
                    oai_type::INVALID_REQUEST,
                    param,
                    code,
                )),
            )
                .into_response(),
        )
    };
    let Some(obj) = body.as_object() else {
        return bad(
            "request body must be a JSON object",
            None,
            oai_code::INVALID_REQUEST,
        );
    };

    // -- explicit reject-list: known-out-of-scope OpenAI fields. Surface
    //    these as ``unsupported_field`` so SDKs route on a stable code
    //    rather than discovering silent drops empirically.
    for &fname in &["echo", "suffix", "logprobs", "best_of"] {
        if obj.contains_key(fname) {
            return bad(
                &format!("'{fname}' is not supported by this endpoint"),
                Some(fname),
                oai_code::UNSUPPORTED_FIELD,
            );
        }
    }

    let model = match obj.get("model").and_then(|v| v.as_str()) {
        Some(m) if !m.is_empty() => m.to_string(),
        _ => {
            return bad(
                "field \"model\" is required",
                Some("model"),
                oai_code::INVALID_REQUEST,
            )
        }
    };

    let prompt = match obj.get("prompt") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(a)) if a.len() == 1 => match a[0].as_str() {
            Some(s) => s.to_string(),
            None => {
                return bad(
                    "'prompt' array entries must be strings",
                    Some("prompt"),
                    oai_code::INVALID_REQUEST,
                )
            }
        },
        Some(serde_json::Value::Array(_)) => {
            return bad(
                "batched array prompts are not supported; send one prompt string",
                Some("prompt"),
                oai_code::UNSUPPORTED_FIELD,
            );
        }
        _ => {
            return bad(
                "field \"prompt\" is required and must be a string",
                Some("prompt"),
                oai_code::INVALID_REQUEST,
            )
        }
    };

    // ``stream`` must be a boolean when present; non-bool values must not
    // silently coerce to ``false`` (H3).
    let stream = match obj.get("stream") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(_) => {
            return bad(
                "'stream' must be a boolean",
                Some("stream"),
                oai_code::INVALID_REQUEST,
            );
        }
    };
    // ``stream_options.include_usage`` — same contract as chat: the only
    // recognised key, boolean, and OpenAI-legal (ignored) with ``stream:false``.
    let mut stream_include_usage = false;
    if let Some(opts) = obj.get("stream_options") {
        if !opts.is_null() {
            let Some(opts_obj) = opts.as_object() else {
                return bad(
                    "'stream_options' must be a JSON object",
                    Some("stream_options"),
                    oai_code::INVALID_REQUEST,
                );
            };
            for key in opts_obj.keys() {
                if key != "include_usage" {
                    return bad(
                        &format!("'stream_options.{key}' is not supported by this endpoint"),
                        Some(&format!("stream_options.{key}")),
                        oai_code::UNSUPPORTED_FIELD,
                    );
                }
            }
            match opts_obj.get("include_usage") {
                None | Some(serde_json::Value::Null) => {}
                Some(serde_json::Value::Bool(b)) => stream_include_usage = *b,
                Some(_) => {
                    return bad(
                        "'stream_options.include_usage' must be a boolean",
                        Some("stream_options.include_usage"),
                        oai_code::INVALID_REQUEST,
                    );
                }
            }
        }
    }
    // ``n``: single-candidate only on this endpoint. Reject any non-integer
    // and any value outside ``n == 1``. ``n=1`` is accepted as a no-op
    // (it is the implicit default).
    match obj.get("n") {
        None | Some(serde_json::Value::Null) => {}
        Some(v) => match v.as_u64() {
            Some(1) => {}
            Some(0) => {
                return bad(
                    "'n' must be a positive integer",
                    Some("n"),
                    oai_code::INVALID_REQUEST,
                );
            }
            Some(_) => {
                return bad(
                    "'n' > 1 is not yet supported on /v1/completions",
                    Some("n"),
                    oai_code::UNSUPPORTED_FIELD,
                );
            }
            None => {
                return bad(
                    "'n' must be an integer",
                    Some("n"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    }

    // OpenAI's documented default for completions is 16. ``max_tokens``
    // must be a positive integer when present — silently falling back to
    // the default on a present-but-invalid value would hide caller bugs.
    let max_new_tokens = match obj.get("max_tokens") {
        None | Some(serde_json::Value::Null) => 16u32,
        Some(v) => match v.as_u64() {
            Some(n) if (1..=u32::MAX as u64).contains(&n) => n as u32,
            _ => {
                return bad(
                    "'max_tokens' must be a positive integer",
                    Some("max_tokens"),
                    oai_code::INVALID_REQUEST,
                )
            }
        },
    };

    // -- samplers: reject present-but-invalid values rather than silently
    //    dropping them on the floor.
    let temperature = match obj.get("temperature") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && f >= 0.0 && f <= f32::MAX as f64 => Some(f as f32),
            _ => {
                return bad(
                    "'temperature' must be a finite number >= 0",
                    Some("temperature"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    };
    let top_p = match obj.get("top_p") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && f > 0.0 && f <= 1.0 => Some(f as f32),
            _ => {
                return bad(
                    "'top_p' must be a number in (0, 1]",
                    Some("top_p"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    };
    let frequency_penalty = match obj.get("frequency_penalty") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && (-2.0..=2.0).contains(&f) => Some(f),
            _ => {
                return bad(
                    "'frequency_penalty' must be a number in [-2.0, 2.0]",
                    Some("frequency_penalty"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    };
    let presence_penalty = match obj.get("presence_penalty") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && (-2.0..=2.0).contains(&f) => Some(f),
            _ => {
                return bad(
                    "'presence_penalty' must be a number in [-2.0, 2.0]",
                    Some("presence_penalty"),
                    oai_code::INVALID_REQUEST,
                );
            }
        },
    };
    let seed = match parse_seed_field(obj.get("seed")) {
        Ok(seed) => seed,
        Err(resp) => return CompletionsParamsResult::Err(resp),
    };
    // ``stop`` accepts a single string or an array of strings; any
    // mixed-type array (e.g. ``["x", 1]``) rejects rather than silently
    // dropping the bad entry.
    let stop = match obj.get("stop") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(vec![s.clone()]),
        Some(serde_json::Value::Array(a)) => {
            let mut out = Vec::with_capacity(a.len());
            for entry in a {
                let Some(s) = entry.as_str() else {
                    return bad(
                        "'stop' must be a string or array of strings",
                        Some("stop"),
                        oai_code::INVALID_REQUEST,
                    );
                };
                out.push(s.to_string());
            }
            if out.is_empty() {
                None
            } else {
                Some(out)
            }
        }
        Some(_) => {
            return bad(
                "'stop' must be a string or array of strings",
                Some("stop"),
                oai_code::INVALID_REQUEST,
            )
        }
    };

    // -- allow-list: any other top-level key surfaces as
    //    ``unsupported_field`` so unknown OpenAI extensions / typos
    //    fail loudly.
    const ACCEPTED: &[&str] = &[
        "model",
        "prompt",
        "max_tokens",
        "temperature",
        "top_p",
        "stop",
        "frequency_penalty",
        "presence_penalty",
        "seed",
        "stream",
        "stream_options",
        "n",
    ];
    for key in obj.keys() {
        if !ACCEPTED.contains(&key.as_str()) {
            return bad(
                &format!("'{key}' is not supported by this endpoint"),
                Some(key),
                oai_code::UNSUPPORTED_FIELD,
            );
        }
    }

    CompletionsParamsResult::Ok(CompletionsParams {
        model,
        prompt,
        max_new_tokens,
        temperature,
        top_p,
        stop,
        frequency_penalty,
        presence_penalty,
        seed,
        stream,
        stream_include_usage,
    })
}

/// Build the OpenAI `text_completion` body from the aggregated outcome.
#[allow(clippy::result_large_err)]
fn build_text_completion_body(
    model: &str,
    request_id: &str,
    outcome: &crate::queue::streaming::StreamOutcome,
) -> Result<Vec<u8>, Response> {
    let Some(usage) = outcome.usage.as_ref() else {
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json_openai_error(
                "worker terminal chunk omitted required 'usage' block",
                oai_type::SERVER_ERROR,
                None,
                oai_code::MALFORMED_WORKER_RESPONSE,
            )),
        )
            .into_response());
    };
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // H3: ``logprobs`` is now rejected at the input parser, so the
    // response body no longer carries the always-null ``logprobs`` field.
    let body = json!({
        "id": format!("cmpl-{}", request_id),
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "text": outcome.text,
            "index": 0,
            "finish_reason": map_chat_finish_reason(&outcome.finish_reason),
        }],
        "system_fingerprint": system_fingerprint(model),
        "usage": usage
    });
    Ok(serde_json::to_vec(&body).unwrap_or_default())
}

#[utoipa::path(
    post,
    path = "/v1/completions",
    tag = "inference",
    description = "OpenAI-compatible legacy Completions. Raw-prompt continuation \
                   (no chat template). Non-streaming, single-candidate subset.",
    responses(
        (status = 200, description = "Text completion response"),
        (status = 400, description = "Invalid or unsupported request", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 404, description = "Model not found", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 500, description = "Worker emitted malformed response", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 503, description = "Provisioning in progress, queue unavailable, or model loading", body = crate::openapi::OpenAIErrorEnvelope),
    )
)]
/// `/v1/completions` — legacy OpenAI Completions. Reuses the shared model/route
/// resolution + generation driver; differs from chat only in the request parse
/// (raw `prompt` → `GenerateInput::Prompt`) and the `text_completion` body.
pub async fn proxy_completions(State(state): State<Arc<AppState>>, mut req: Request) -> Response {
    if let Some(response) = invalid_remote_header_response("generate", req.headers()) {
        return response;
    }
    let disclosure = ServingDisclosure::install(&mut req);
    let fallback = FallbackAttempt::install(&mut req);
    let mut response = proxy_completions_inner(state, req).await;
    disclosure.stamp(response.status(), response.headers_mut());
    fallback.finish(response)
}

async fn proxy_completions_inner(state: Arc<AppState>, req: Request) -> Response {
    check_sdk_version(req.headers());
    let metric_labels_slot = req
        .extensions()
        .get::<telemetry::MetricLabelsSlot>()
        .cloned();

    let max_completions_body = compat_request_body_limit("/v1/completions");
    let hdr = req.headers().clone();
    let (parts, body) = req.into_parts(); // keep extensions (caller identity) for the #1841 gate
    let body_bytes = match to_bytes(body, max_completions_body).await {
        Ok(b) => b,
        Err(e) => {
            let (status, _, message) = request_body_error(&e, max_completions_body);
            return (
                status,
                Json(json_openai_error(
                    message,
                    oai_type::INVALID_REQUEST,
                    None,
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response();
        }
    };
    let body_json: serde_json::Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    format!("invalid JSON: {e}"),
                    oai_type::INVALID_REQUEST,
                    None,
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response();
        }
    };

    let params = match completions_params_from_json(&body_json) {
        CompletionsParamsResult::Ok(p) => p,
        CompletionsParamsResult::Err(resp) => return resp,
    };

    let (resolved, bundle) =
        match resolve_model_and_bundle(&state, &params.model, &parts.extensions) {
            Ok(resolved) => resolved,
            Err(resp) => return resp,
        };
    let model_name = resolved.model.clone();
    ServingDisclosure::record(&state, &parts.extensions, &model_name);
    if let Some(response) =
        unsupported_operation_response(&state, "chat", "generate", &model_name, &model_name)
    {
        return response;
    }

    if let Some(response) = unsupported_streaming_response(
        &state.model_registry,
        &model_name,
        &model_name,
        params.stream,
    ) {
        return response;
    }

    let ResolvedRoute {
        dispatch_model,
        require_execution_authority_v1,
        fallback_reason,
        physical_lane,
        bundle,
        gpu,
        engine,
        admission_pool,
        effective_pool,
        effective_machine_profile,
        bundle_config_hash,
        model_revision,
        work_publisher: work_publisher_arc,
        token_id,
        content_length,
    } = match resolve_generation_route(
        &state,
        &hdr,
        &bundle,
        &params.model,
        &model_name,
        &model_name,
        GenerationRequestIntent::Default,
        &resolved.bundle,
        &parts.extensions,
        // A remote profile does not serve the LoRA an alias pins.
        resolved.lora.is_none() && !native_request_has_profile_selector(&body_bytes, false),
        (params.max_new_tokens, "max_tokens"),
        metric_labels_slot.as_ref(),
    )
    .await
    {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let start = Instant::now();

    // Copied out BEFORE the params are consumed into `WorkParams` below.
    let requested_model = params.model.clone();
    let stream = params.stream;
    let stream_include_usage = params.stream_include_usage;
    let mut work_params = params.into_work_params();
    work_params.require_execution_authority_v1 = require_execution_authority_v1;
    work_params.fallback_reason = fallback_reason;
    if let Err(refusal) = select_alias_lora(&state, &resolved, &dispatch_model, &mut work_params) {
        return refusal.response("chat", &requested_model, false);
    }

    // SSE streaming → emit `text_completion` chunks. Single-candidate
    // (completions rejects n>1), so no per-candidate interleave.
    if stream {
        return super::sse::build_sse_response(super::sse::SseParams {
            prefetch_first_output: parts
                .extensions
                .get::<FallbackAttempt>()
                .is_some_and(FallbackAttempt::active),
            local_serving_model: FallbackAttempt::defer_local_stream(&parts.extensions),
            state: state.as_ref(),
            work_publisher: work_publisher_arc,
            physical_lane: physical_lane.clone(),
            requested_model,
            model: model_name.clone(),
            // /v1/completions does not accept grammar, so it never routes:
            // dispatch == display.
            dispatch_model: dispatch_model.clone(),
            bundle: bundle.clone(),
            engine: engine.clone(),
            gpu: effective_machine_profile.clone(),
            pool: effective_pool.clone(),
            admission_pool: admission_pool.clone(),
            bundle_config_hash: bundle_config_hash.clone(),
            work_params,
            endpoint: super::sse::SseEndpoint::Completion {
                include_usage: stream_include_usage,
            },
            route: RouteKind::Compatibility,
        })
        .await;
    }

    let driver = run_streaming_generate(
        &state,
        work_publisher_arc,
        &physical_lane,
        &requested_model,
        &model_name,
        &dispatch_model,
        &bundle,
        &engine,
        &effective_machine_profile,
        &effective_pool,
        &admission_pool,
        &bundle_config_hash,
        &work_params,
        RouteKind::Compatibility,
    )
    .await;

    let StreamingDriverOk {
        outcome,
        request_id,
        publish_elapsed,
        wait_elapsed,
    } = match driver {
        Ok(ok) => ok,
        Err(err) => return build_streaming_error_response(&err),
    };
    let elapsed = start.elapsed();

    let body_bytes = match build_text_completion_body(&model_name, &request_id, &outcome) {
        Ok(b) => b,
        Err(resp) => return resp,
    };

    state.registry.record_request("queue").await;
    emit_audit_log(AuditEntry {
        event: "proxy_request".to_string(),
        method: "POST".to_string(),
        endpoint: "completions".to_string(),
        status: 200,
        token_id,
        model: model_name.clone(),
        pool: effective_pool.clone(),
        gpu: gpu.clone(),
        worker: format!("queue:{request_id}"),
        latency_ms: elapsed.as_millis() as u64,
        body_bytes: content_length,
    });

    let mut response = Response::builder()
        .status(StatusCode::OK)
        .body(Body::from(body_bytes))
        .unwrap();
    let h = response.headers_mut();
    h.insert(
        HeaderName::from_static("content-type"),
        HeaderValue::from_static("application/json"),
    );
    h.insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    insert_buffered_generation_model_revision_header(
        h,
        model_revision.as_deref(),
        &bundle_config_hash,
        &outcome,
    );
    insert_stream_execution_identity_header(h, &outcome);
    insert_stream_execution_binding_header(h, &outcome);
    if let Ok(val) = HeaderValue::from_str(&request_id) {
        h.insert(HeaderName::from_static("x-sie-request-id"), val);
    }
    insert_duration_header(h, "x-queue-publish-time", publish_elapsed);
    insert_duration_header(h, "x-queue-wait-time", wait_elapsed);
    response
}

/// Read a duration-in-seconds env var, falling back to ``default``.
/// Used by the streaming timeout taxonomy. Invalid values are silently
/// treated as missing so a typo in an env var doesn't fail-closed.
#[cfg(test)]
fn env_seconds_or(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| *v > 0.0)
        .unwrap_or(default)
}

/// Effective deadlines for one generation request after applying the shared
/// environment, request-option, model-profile, and fallback precedence.
#[derive(Debug, Clone, Copy)]
pub struct GenerationTimeoutConfig {
    pub first_chunk: Duration,
    pub inter_chunk: Duration,
    pub overall: Duration,
}

/// Per-process snapshot of the streaming-timeout environment overrides.
///
/// These three env vars are read once at first use rather than on every
/// request: `generation_timeout_config` runs on the generation hot path
/// and previously did three `std::env::var` syscalls per request (each an
/// allocation plus a libc lookup). Env vars don't change after process
/// start, so a `LazyLock` is both correct and cheaper. An invalid or
/// non-positive value is treated as "unset" (matches the prior
/// `.filter(|v| *v > 0.0)` semantics) so a typo fails open to the
/// profile-runtime or hard default rather than fail-closed.
struct TimeoutEnvOverrides {
    first_chunk_s: Option<f64>,
    inter_chunk_s: Option<f64>,
    overall_s: Option<f64>,
}

static TIMEOUT_ENV_OVERRIDES: std::sync::LazyLock<TimeoutEnvOverrides> =
    std::sync::LazyLock::new(|| {
        let read = |key: &str| -> Option<f64> {
            std::env::var(key)
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| *v > 0.0)
        };
        TimeoutEnvOverrides {
            first_chunk_s: read("SIE_GATEWAY_FIRST_CHUNK_TIMEOUT_S"),
            inter_chunk_s: read("SIE_GATEWAY_INTER_CHUNK_TIMEOUT_S"),
            overall_s: read("SIE_GATEWAY_OVERALL_TIMEOUT_S"),
        }
    });

/// Resolve the generation timeout policy used by the HTTP stream driver.
/// Alternate dispatchers use the same result to bound downstream execution.
pub fn generation_timeout_config(
    model_registry: &crate::state::model_registry::ModelRegistry,
    model: &str,
    params: &publisher::WorkParams,
    max_new_tokens: u32,
) -> GenerationTimeoutConfig {
    let derived_overall = ((max_new_tokens as u64) / 10).saturating_add(30).min(300) as f64;
    let profile_name = params
        .options
        .as_ref()
        .and_then(|opts| opts.get("profile"))
        .and_then(Value::as_str)
        .unwrap_or("default");

    let runtime = model_registry
        .get_model_info(model)
        .and_then(|entry| entry.profile_configs.get(profile_name).cloned())
        .and_then(|profile| profile.adapter_options)
        .and_then(|opts| opts.get("runtime").cloned())
        .and_then(|runtime| match runtime {
            Value::Object(map) => Some(map),
            _ => None,
        });

    let request_seconds = |key: &str| -> Option<f64> {
        params
            .options
            .as_ref()
            .and_then(|options| options.get(key))
            .and_then(|value| {
                value
                    .as_f64()
                    .or_else(|| value.as_u64().map(|value| value as f64))
            })
            .filter(|value| *value > 0.0)
    };

    let runtime_seconds = |key: &str| -> Option<f64> {
        runtime
            .as_ref()
            .and_then(|rt| rt.get(key))
            .and_then(|v| v.as_f64().or_else(|| v.as_u64().map(|u| u as f64)))
            .filter(|v| *v > 0.0)
    };

    // Precedence: environment override > request option > profile runtime >
    // hard default. Request options are already structurally validated.
    // Env overrides are read once at process start (see
    // `TIMEOUT_ENV_OVERRIDES`) instead of three `std::env::var` syscalls
    // per request.
    let env = &*TIMEOUT_ENV_OVERRIDES;
    let first_chunk = env
        .first_chunk_s
        .or_else(|| request_seconds("first_chunk_timeout_s"))
        .or_else(|| runtime_seconds("first_chunk_timeout_s"))
        .unwrap_or(30.0);
    let inter_chunk = env
        .inter_chunk_s
        .or_else(|| request_seconds("inter_chunk_timeout_s"))
        .or_else(|| runtime_seconds("inter_chunk_timeout_s"))
        .unwrap_or(10.0);
    let overall = env
        .overall_s
        .or_else(|| request_seconds("overall_timeout_s"))
        .or_else(|| runtime_seconds("overall_timeout_s"))
        .unwrap_or(derived_overall);

    let (first_chunk, overall) =
        enforce_first_chunk_invariant(first_chunk, overall, model, profile_name);

    GenerationTimeoutConfig {
        first_chunk: timeout_from_secs(first_chunk),
        inter_chunk: timeout_from_secs(inter_chunk),
        overall: timeout_from_secs(overall),
    }
}

/// Invariant: `overall >= first_chunk`. If a misconfiguration
/// declares the inverse, the first-chunk policy would be dead code (the
/// overall deadline would fire before first-chunk could). The
/// pure-function shape keeps the runtime guard testable without
/// constructing an `AppState`; a profile-time check belongs on the
/// worker, where the YAML is loaded.
///
/// Returns `(clamped_first_chunk, overall)`. On violation, `first_chunk`
/// is clamped down to `overall` so the request still makes progress, and
/// a warning is logged so the misconfiguration is visible.
pub(crate) fn enforce_first_chunk_invariant(
    first_chunk: f64,
    overall: f64,
    model: &str,
    profile: &str,
) -> (f64, f64) {
    if first_chunk > overall {
        tracing::warn!(
            model = %model,
            profile = %profile,
            first_chunk_s = first_chunk,
            overall_s = overall,
            "generation timeout misconfigured: first_chunk > overall; clamping first_chunk \
             to overall. Adjust the profile or env override so overall_timeout_s >= \
             first_chunk_timeout_s."
        );
        (overall, overall)
    } else {
        (first_chunk, overall)
    }
}

fn build_model_load_failed_response() -> Response {
    let mut resp = (
        StatusCode::BAD_GATEWAY,
        Json(json!({
            "error": {
                "code": MODEL_LOAD_FAILED_ERROR_CODE,
                "message": MODEL_LOAD_FAILED_PUBLIC_MESSAGE,
                "error_class": MODEL_LOAD_FAILED_ERROR_CODE,
                "attempts": 1,
                "permanent": true,
            }
        })),
    )
        .into_response();
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-error-code"),
        HeaderValue::from_static(MODEL_LOAD_FAILED_ERROR_CODE),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-error-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-server-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp
}

fn build_result_payload_too_large_response(endpoint: &str, message: &str) -> Response {
    let mut resp = endpoint_error_response(
        endpoint,
        StatusCode::PAYLOAD_TOO_LARGE,
        err_code::PAYLOAD_TOO_LARGE,
        oai_type::INVALID_REQUEST,
        oai_code::INVALID_REQUEST,
        None,
        message,
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-error-code"),
        HeaderValue::from_static(err_code::PAYLOAD_TOO_LARGE),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-server-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp
}

fn result_payload_too_large_error(
    results: &[publisher::WorkResult],
) -> Option<&publisher::WorkResult> {
    results
        .iter()
        .find(|result| result.error_code.as_deref() == Some(PAYLOAD_TOO_LARGE_ERROR_CODE))
}

fn result_transport_failure_error(
    results: &[publisher::WorkResult],
) -> Option<&publisher::WorkResult> {
    results
        .iter()
        .find(|result| result.error_code.as_deref() == Some(oai_code::TRANSPORT_FAILURE))
}

fn build_result_transport_failure_response(endpoint: &str) -> Response {
    let mut resp = endpoint_error_response(
        endpoint,
        StatusCode::SERVICE_UNAVAILABLE,
        oai_code::TRANSPORT_FAILURE,
        oai_type::SERVER_ERROR,
        oai_code::TRANSPORT_FAILURE,
        None,
        "Worker result transport validation failed",
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-error-code"),
        HeaderValue::from_static(oai_code::TRANSPORT_FAILURE),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-server-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp
}

/// Return the retryable error code shared by every failed item, or
/// ``None`` if the batch is mixed / non-retryable.
///
/// Mixed batches go through the legacy ``all_items_failed`` 500 path so
/// callers can inspect per-item codes; unanimous retryable batches get
/// the dedicated 503 + ``Retry-After`` contract that the SDK already
/// understands. The set of codes that count as retryable here mirrors
/// the SDK's auto-retry table — see ``sie_sdk.client._shared``.
fn retryable_error_code(code: &str) -> Option<&'static str> {
    match code {
        RESOURCE_EXHAUSTED_ERROR_CODE => Some(RESOURCE_EXHAUSTED_ERROR_CODE),
        MODEL_LOADING_ERROR_CODE => Some(MODEL_LOADING_ERROR_CODE),
        LORA_LOADING_ERROR_CODE => Some(LORA_LOADING_ERROR_CODE),
        QUEUE_FULL_ERROR_CODE => Some(QUEUE_FULL_ERROR_CODE),
        _ => None,
    }
}

fn unanimous_retryable_error_code(errors: &[&publisher::WorkResult]) -> Option<&'static str> {
    let first = errors.first()?.error_code.as_deref()?;
    let canonical = retryable_error_code(first)?;
    if errors
        .iter()
        .all(|r| r.error_code.as_deref() == Some(canonical))
    {
        Some(canonical)
    } else {
        None
    }
}

/// Return the caller-fixable terminal code shared by every failed item. Mixed
/// batches keep their per-item 500 envelope; only homogeneous failures can be
/// translated without hiding a different sibling error.
fn unanimous_terminal_client_error(
    errors: &[&publisher::WorkResult],
) -> Option<(StatusCode, &'static str)> {
    let first = errors.first()?.error_code.as_deref()?;
    let (status, canonical) = match first {
        INVALID_INPUT_ERROR_CODE => (StatusCode::BAD_REQUEST, INVALID_INPUT_ERROR_CODE),
        INPUT_TOO_LONG_ERROR_CODE => (StatusCode::BAD_REQUEST, INPUT_TOO_LONG_ERROR_CODE),
        PAYLOAD_TOO_LARGE_ERROR_CODE => {
            (StatusCode::PAYLOAD_TOO_LARGE, PAYLOAD_TOO_LARGE_ERROR_CODE)
        }
        COLD_START_RATE_LIMITED_ERROR_CODE => (
            StatusCode::TOO_MANY_REQUESTS,
            COLD_START_RATE_LIMITED_ERROR_CODE,
        ),
        _ => return None,
    };
    errors
        .iter()
        .all(|result| result.error_code.as_deref() == Some(canonical))
        .then_some((status, canonical))
}

fn unanimous_worker_error_message(errors: &[&publisher::WorkResult], code: &str) -> Option<String> {
    let first = errors.first()?;
    if first.error_code.as_deref() != Some(code)
        || !errors
            .iter()
            .all(|result| result.error_code.as_deref() == Some(code))
    {
        return None;
    }
    Some(
        first
            .error
            .as_deref()
            .unwrap_or("Invalid input")
            .to_string(),
    )
}

fn build_invalid_input_response(message: &str) -> Response {
    build_terminal_client_error_response(StatusCode::BAD_REQUEST, INVALID_INPUT_ERROR_CODE, message)
}

fn unanimous_client_error_code(errors: &[&publisher::WorkResult]) -> Option<&'static str> {
    let first = errors.first()?.error_code.as_deref()?;
    let canonical = match first {
        "invalid_request" => "invalid_request",
        "unsupported_field" => "unsupported_field",
        _ => return None,
    };
    if errors
        .iter()
        .all(|result| result.error_code.as_deref() == Some(first))
    {
        Some(canonical)
    } else {
        None
    }
}

fn batch_direct_fallback_delay(request_timeout_s: f64) -> Duration {
    let timeout_s = if request_timeout_s.is_finite() && request_timeout_s > 0.0 {
        request_timeout_s
    } else {
        30.0
    };
    Duration::from_secs_f64((timeout_s / 3.0).clamp(1.0, 10.0))
}

/// Build a native error response for a unanimous caller-fixable worker
/// rejection. The body and version headers match gateway-owned 400/413 errors,
/// preserving the local HTTP and queued-sidecar contract.
fn build_terminal_client_error_response(
    status: StatusCode,
    code: &'static str,
    message: &str,
) -> Response {
    let mut resp = (status, Json(json_detail(code, message))).into_response();
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-error-code"),
        HeaderValue::from_static(code),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-error-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-server-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp
}

/// The longest valid retry hint the failed results carry, if any.
fn longest_worker_retry_after(errors: &[&publisher::WorkResult]) -> Option<u16> {
    errors
        .iter()
        .filter_map(|result| result.retry_after_s)
        .filter(|seconds| (1..=60).contains(seconds))
        .max()
        .map(|seconds| seconds as u16)
}

/// Build a ``503 + <code>`` response that mirrors the worker-side HTTP
/// contract (see ``packages/sie_server/src/sie_server/api/helpers.py``).
///
///   * status:  503 Service Unavailable
///   * body:    ``{"error": {"code": <code>, "message": <upstream message>}}``
///   * headers: a bounded worker ``Retry-After`` hint (default 5),
///     ``X-SIE-Error-Code: <code>``, plus the
///     standard ``X-SIE-*`` version pair.
///
/// The worker is **not** marked unhealthy — these codes are transient
/// per-request signals, not worker-health signals.
fn build_retryable_error_response(
    code: &'static str,
    message: &str,
    worker_retry_after_s: Option<u16>,
) -> Response {
    // Retry hint via the shared `worker_error_retry_after` classifier — the
    // same source of truth the streaming path uses.
    let retry_after = worker_error_retry_after(code, worker_retry_after_s)
        .map(|(retry_after, _)| retry_after)
        .unwrap_or_else(|| {
            // Defensive default. Should be unreachable given the
            // ``unanimous_retryable_error_code`` allow-list (the only caller
            // pathway), but if a future code is added there without here, fall
            // back to the most conservative retry hint we know rather than
            // panicking in production. The ``debug_assert!`` ensures any such
            // mismatch fails loudly in tests / dev builds.
            debug_assert!(
                false,
                "build_retryable_error_response called with unmapped code: {code}"
            );
            MODEL_LOADING_RETRY_AFTER.to_string()
        });
    service_unavailable_with_code(code, message, &retry_after)
}

/// A `503` with the worker contract's error envelope, `Retry-After`,
/// `X-SIE-Error-Code` and version headers.
fn service_unavailable_with_code(code: &str, message: &str, retry_after: &str) -> Response {
    let mut resp = (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({
            "error": {
                "code": code,
                "message": message,
            },
        })),
    )
        .into_response();
    resp.headers_mut().insert(
        HeaderName::from_static("retry-after"),
        HeaderValue::from_str(retry_after).unwrap_or_else(|_| HeaderValue::from_static("5")),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-error-code"),
        HeaderValue::from_str(code).unwrap_or_else(|_| HeaderValue::from_static("ERROR")),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-server-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp
}

/// Build a gateway-owned timeout response for a queued request whose worker
/// result did not arrive within the configured request deadline.
///
/// Worker-emitted `MODEL_LOADING` still uses the retryable 503 worker contract.
/// This path is different: the gateway already accepted/published the request
/// and timed out waiting for the NATS Core result, so surface an explicit
/// gateway timeout instead of pretending the model is still loading.
///
/// * status:  504 Gateway Timeout
/// * body:    `{"detail": {"code": "GATEWAY_TIMEOUT", "message": ...}}`
/// * headers: `Retry-After: 5`, `X-SIE-Error-Code: GATEWAY_TIMEOUT`, plus the
///   standard `X-SIE-*` version pair.
fn build_queue_result_timeout_response(model: &str, timeout_secs: f64) -> Response {
    let mut resp = (
        StatusCode::GATEWAY_TIMEOUT,
        Json(json_detail(
            err_code::GATEWAY_TIMEOUT,
            format!(
                "Timed out waiting {:.1}s for queued result from model '{}'. The request was published, but no worker result reached the gateway before the deadline.",
                timeout_secs, model
            ),
        )),
    )
        .into_response();
    resp.headers_mut().insert(
        HeaderName::from_static("retry-after"),
        HeaderValue::from_static(GATEWAY_TIMEOUT_RETRY_AFTER),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-error-code"),
        HeaderValue::from_static(err_code::GATEWAY_TIMEOUT),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-sie-server-version"),
        HeaderValue::from_static(GATEWAY_VERSION),
    );
    resp
}

/// Outcome of the per-profile LoRA adapter validation gate.
///
/// Extracted from the chat and generate handlers so the decision logic
/// is unit-testable without spinning up a router. Reflects the M10
/// scoping discipline: validation MUST run against the selected
/// profile, never the union across profiles.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LoraValidation {
    /// Adapter is advertised on the selected profile — request passes
    /// the gate. Worker still validates redundantly.
    Ok,
    /// The selected ``profile_name`` is not declared on the model.
    /// Returns ``400 invalid_request`` with ``param: "profile"``.
    UnknownProfile,
    /// The selected profile exists but doesn't advertise the requested
    /// adapter (or the model declares no adapters at all). Returns
    /// ``400 unknown_lora_adapter`` with ``param: "lora_adapter"``.
    UnknownAdapter,
}

/// Decide whether a request carrying ``lora_adapter = Some(req)`` for
/// the given ``profile_name`` should be admitted to the queue. Pure
/// function over the resolved model entry; the calling site is
/// responsible for turning the outcome into an HTTP response and
/// emitting the right metric.
///
/// ``"default"`` is always treated as a valid profile name even when
/// it's not explicitly declared on the model, because workers
/// synthesize a default profile at load time (matches the gateway's
/// ``generation_timeout_config`` behavior).
pub(crate) fn validate_lora_for_profile(
    entry: &crate::types::model::ModelEntry,
    profile_name: &str,
    req: &str,
) -> LoraValidation {
    let profile_known = profile_name == "default" || entry.profile_names.contains(profile_name);
    if !profile_known {
        return LoraValidation::UnknownProfile;
    }
    let allowed = entry
        .lora_adapters_for_profile(profile_name)
        .is_some_and(|names| names.iter().any(|n| n == req));
    if allowed {
        LoraValidation::Ok
    } else {
        LoraValidation::UnknownAdapter
    }
}

/// The caller's ``options.lora`` or ``options.lora_id`` as ``(param, value)``
/// when it is set and names no LoRA that the selected profile
/// (``options.profile``, else ``default``) of the model ``entry`` returns
/// declares. ``options.lora_id`` names a LoRA to load: a
/// ``loadtime.lora_paths`` source or a ``runtime.lora_id``. ``options.lora``
/// selects a loaded LoRA, so a ``lora_paths`` served name and a
/// ``runtime.lora`` also qualify. ``entry`` is called only when the options
/// select a LoRA; a model it does not return is not checked.
/// The 400 `endpoint` answers when `options` select a LoRA adapter that
/// `model` does not declare.
pub(crate) fn undeclared_lora_refusal(
    state: &AppState,
    endpoint: &str,
    model: &str,
    display_model: &str,
    options: Option<&Value>,
) -> Option<Response> {
    let (key, value) =
        undeclared_lora_option(options, || state.model_registry.get_model_info(model))?;
    Some(endpoint_error_response(
        endpoint,
        StatusCode::BAD_REQUEST,
        err_code::INVALID_REQUEST,
        oai_type::INVALID_REQUEST,
        oai_code::UNKNOWN_LORA_ADAPTER,
        Some(key),
        format!(
            "'{key}' must name a LoRA adapter that model '{display_model}' declares; {value} is not one of them."
        ),
    ))
}

pub(crate) fn undeclared_lora_option(
    options: Option<&Value>,
    entry: impl FnOnce() -> Option<crate::types::model::ModelEntry>,
) -> Option<(&'static str, Value)> {
    let options = options?.as_object()?;
    let requested: Vec<(&'static str, bool, &Value)> = [
        ("options.lora_adapter", "lora_adapter", true),
        ("options.lora", "lora", true),
        ("options.lora_id", "lora_id", false),
    ]
    .into_iter()
    .filter_map(|(param, key, served_names)| {
        let value = options.get(key).filter(|value| !value.is_null())?;
        Some((param, served_names, value))
    })
    .collect();
    if requested.is_empty() {
        return None;
    }
    let entry = entry()?;
    let profile_name = options
        .get("profile")
        .and_then(Value::as_str)
        .unwrap_or("default");
    let adapter_options = entry
        .profile_configs
        .get(profile_name)
        .and_then(|profile| profile.adapter_options.as_ref());
    requested
        .into_iter()
        .find(|(_, served_names, value)| {
            !value.as_str().is_some_and(|name| {
                adapter_options
                    .is_some_and(|options| profile_declares_lora(options, name, *served_names))
            })
        })
        .map(|(param, _, value)| (param, value.clone()))
}

fn profile_declares_lora(adapter_options: &Value, name: &str, served_names: bool) -> bool {
    let runtime = adapter_options.get("runtime");
    let runtime_names = |key: &str| {
        runtime
            .and_then(|runtime| runtime.get(key))
            .and_then(Value::as_str)
            == Some(name)
    };
    if runtime_names("lora_id") || (served_names && runtime_names("lora")) {
        return true;
    }
    match adapter_options
        .get("loadtime")
        .and_then(|loadtime| loadtime.get("lora_paths"))
    {
        Some(Value::Object(paths)) => paths.iter().any(|(served, source)| {
            (served_names && served == name)
                || source
                    .as_str()
                    .or_else(|| source.get("id").and_then(Value::as_str))
                    == Some(name)
        }),
        Some(Value::Array(paths)) => paths.iter().any(|path| path.as_str() == Some(name)),
        _ => false,
    }
}

pub(crate) fn parse_model_spec(spec: &str) -> (String, String) {
    if let Some(idx) = spec.find(":/") {
        (spec[..idx].to_string(), spec[idx + 2..].to_string())
    } else {
        (String::new(), spec.to_string())
    }
}

/// Resolve a model id from a URL path back to the registry id.
///
/// HTTP path segments cannot contain unescaped `/`, so clients (and the
/// generated SDK) refer to a model like `Qwen/Qwen3-4B-Instruct-2507` as
/// `Qwen__Qwen3-4B-Instruct-2507` in `POST /v1/generate/{id}`. The registry,
/// however, is keyed on the slash form. Without this fallback the gateway
/// reports 404 on what is actually a valid model.
///
/// Lookup order: (1) the id as given (so models that genuinely contain `__`
/// in their canonical name still work), (2) `__` → `/`. If neither hits the
/// registry, return the original so the downstream 404 path produces a
/// useful error referencing the id the caller actually sent.
///
/// `canonicalize` returns the registry's canonical stored name for an id
/// (case-insensitively) or `None` if unknown. Returning the canonical name
/// — rather than the as-given casing — is what collapses `Org/Model`,
/// `org/model`, and `ORG/MODEL` to a single downstream identity (one
/// Prometheus label series, one HRW dispatch key). Applied at the request
/// boundary so every downstream consumer sees the canonical name.
fn resolve_path_model_id(path_id: &str, canonicalize: impl Fn(&str) -> Option<String>) -> String {
    if let Some(canonical) = canonicalize(path_id) {
        return canonical;
    }
    if path_id.contains("__") {
        let slash_id = path_id.replace("__", "/");
        if let Some(canonical) = canonicalize(&slash_id) {
            return canonical;
        }
    }
    path_id.to_string()
}

/// A model spec resolved through the aliases of one snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResolvedModelSpec {
    /// The bundle the caller or the alias pins, or empty.
    pub bundle: String,
    /// The canonical model id, or the id as given when the registry has none.
    pub model: String,
    /// The LoRA the alias pins. A caller of the resolution must select it
    /// (see [`select_alias_lora`]) or refuse the request: without it the
    /// model answers with its base weights.
    pub lora: Option<String>,
}

/// Separates the LoRA from the model in an alias target. `?` cannot occur in a
/// model id, so a gateway that does not know this form finds no such model
/// instead of serving the base model.
const ALIAS_LORA_SEPARATOR: &str = "?lora=";

/// The `[bundle:/]model[:profile]` of an alias target and the LoRA it names.
pub(crate) fn split_alias_target(target: &str) -> (&str, Option<&str>) {
    match target.split_once(ALIAS_LORA_SEPARATOR) {
        Some((spec, lora)) => (spec, Some(lora)),
        None => (target, None),
    }
}

struct AliasLookup<'a, 'b> {
    /// The target without its LoRA.
    target: &'a str,
    lora: Option<&'a str>,
    requested_profile: Option<&'b str>,
}

/// Look up a job/friendly alias by its name, tolerating a `:profile` suffix.
///
/// Tries the full lowercased id first, then the base before the first `:`.
/// When the base alias matches, the suffix is returned so callers can apply it
/// to the alias target unless that target already names a concrete profile.
/// A real model id with a `:` resolves through `canonicalize` before this is
/// reached, so alias suffix handling never shadows a registered variant. An
/// alias that pins a LoRA takes no suffix: another profile is another loaded
/// model, where the LoRA's name may mean other weights.
fn lookup_alias<'a, 'b>(
    aliases: &'a std::collections::HashMap<String, String>,
    id: &'b str,
) -> Option<AliasLookup<'a, 'b>> {
    let key = id.to_ascii_lowercase();
    if let Some(target) = aliases.get(&key) {
        let (target, lora) = split_alias_target(target);
        return Some(AliasLookup {
            target,
            lora,
            requested_profile: None,
        });
    }
    let (base, profile) = id
        .split_once(':')
        .filter(|(_, profile)| !profile.is_empty())?;
    let (target, lora) = split_alias_target(aliases.get(&base.to_ascii_lowercase())?);
    lora.is_none().then_some(AliasLookup {
        target,
        lora,
        requested_profile: Some(profile),
    })
}

fn alias_model_target(target: &str, requested_profile: Option<&str>) -> String {
    let (_bundle, model) = parse_model_spec(target);
    if model.contains(':') {
        return model;
    }
    requested_profile
        .filter(|profile| !profile.is_empty())
        .map(|profile| format!("{model}:{profile}"))
        .unwrap_or(model)
}

/// Resolve a request's model spec, expanding a job/friendly alias.
///
/// The model is the real id, else the alias target (canonicalised, or verbatim
/// when the registry has none, so the model-not-found path references it),
/// else the same two for the `__`->`/` form, else the spec as given. An alias
/// *target* may be a full `bundle:/org/model` spec, so an operator can pin a
/// precision/profile bundle for a job alias — e.g. map `sql` to a BF16 bundle
/// that avoids an FP8 accuracy regression on SQL. An explicit caller
/// bundle (`somebundle:/sql`) always wins over the alias's bundle. A target may
/// also pin a LoRA, which comes from the same alias entry as the model.
/// `pub` because it is THE definition of "which model does this string denote"
/// for this gateway, and two surfaces outside the route need that definition:
///
/// - the managed cost-estimate dry run (#2435) rates a caller-supplied id, and
///   model is a rate-key dimension, so an estimate that skipped the `__`->`/`,
///   case, and alias folding would quote a different identity than admission
///   holds (or, as it did, 503 on the very path spelling the SDKs emit);
/// - a surface that must DECIDE something about a model with no routing seam of
///   its own (the managed async jobs/batches ingress, #2542) has to reach the
///   same identity this function produces, or its decision is about a spelling
///   rather than about a model.
pub fn resolve_model_spec_with_aliases(
    aliases: &std::collections::HashMap<String, String>,
    spec: &str,
    canonicalize: impl Fn(&str) -> Option<String>,
) -> ResolvedModelSpec {
    let (req_bundle, req_model) = parse_model_spec(spec);
    let slash_form = req_model
        .contains("__")
        .then(|| req_model.replace("__", "/"));
    for id in std::iter::once(&req_model).chain(&slash_form) {
        if let Some(model) = canonicalize(id) {
            return ResolvedModelSpec {
                bundle: req_bundle,
                model,
                lora: None,
            };
        }
        let Some(alias) = lookup_alias(aliases, id) else {
            continue;
        };
        let model = alias_model_target(alias.target, alias.requested_profile);
        // A plain alias spelled with `__` has never adopted its target's bundle.
        let adopts_bundle = req_bundle.is_empty() && (id == &req_model || alias.lora.is_some());
        return ResolvedModelSpec {
            bundle: if adopts_bundle {
                parse_model_spec(alias.target).0
            } else {
                req_bundle
            },
            model: resolve_path_model_id(&model, &canonicalize),
            lora: alias.lora.map(str::to_string),
        };
    }
    ResolvedModelSpec {
        bundle: req_bundle,
        model: req_model,
        lora: None,
    }
}

/// Whether the model an alias resolved to declares the LoRA the alias pins. A
/// model the registry does not know is left to the checks that follow.
pub(crate) fn alias_lora_is_declared(state: &AppState, resolved: &ResolvedModelSpec) -> bool {
    let Some(lora) = resolved.lora.as_deref() else {
        return true;
    };
    state
        .model_registry
        .get_model_info(&resolved.model)
        .is_none_or(|entry| {
            profile_adapter_options(&entry)
                .is_some_and(|options| profile_declares_lora(options, lora, true))
        })
}

/// The adapter options of the profile a request to `entry` runs on. A profile
/// variant keeps its effective profile under `default`.
fn profile_adapter_options(entry: &crate::types::model::ModelEntry) -> Option<&Value> {
    entry
        .profile_configs
        .get("default")
        .or_else(|| entry.profile_configs.get(&entry.canonical_profile))?
        .adapter_options
        .as_ref()
}

/// The source a LoRA name stands for in `adapter_options`: a served name's
/// `lora_paths` entry, else the name itself.
fn lora_source<'a>(adapter_options: Option<&'a Value>, name: &'a str) -> &'a str {
    adapter_options
        .and_then(|options| options.get("loadtime")?.get("lora_paths")?.get(name))
        .and_then(|entry| entry.as_str().or_else(|| entry.get("id")?.as_str()))
        .unwrap_or(name)
}

/// The name `/v1/models` lists for the LoRA `resolved` pins: its served name.
/// A LoRA without one is known by its source only, which is not published.
pub(crate) fn served_alias_lora(state: &AppState, resolved: &ResolvedModelSpec) -> Option<String> {
    let lora = resolved.lora.as_deref()?;
    let entry = state.model_registry.get_model_info(&resolved.model)?;
    let options = profile_adapter_options(&entry);
    let served = options?.get("loadtime")?.get("lora_paths")?.as_object()?;
    let source = lora_source(options, lora);
    served
        .contains_key(lora)
        .then_some(lora)
        .or_else(|| {
            served
                .keys()
                .map(String::as_str)
                .find(|name| lora_source(options, name) == source)
        })
        .map(str::to_string)
}

/// Why a request through an alias that pins a LoRA is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AliasLoraRefusal {
    /// The caller's field selects another LoRA, or with `null` the base model.
    Caller(&'static str),
    /// The profile that would serve the request does not have the LoRA.
    Profile,
}

impl AliasLoraRefusal {
    /// The message for a caller whose field is called `param` on its route. It
    /// names neither the alias's target nor its LoRA.
    pub(crate) fn message(self, requested_model: &str, param: &str) -> String {
        match self {
            Self::Caller(_) => format!(
                "'{requested_model}' is an alias that selects its own LoRA adapter; omit '{param}', or name the model itself to choose another"
            ),
            Self::Profile => format!(
                "'{requested_model}' is an alias that selects a LoRA adapter, which the profile that would serve this request does not have"
            ),
        }
    }

    fn response(self, endpoint: &str, requested_model: &str, in_options: bool) -> Response {
        let param = match self {
            Self::Caller(field) if in_options => format!("options.{field}"),
            Self::Caller(field) => field.to_string(),
            Self::Profile if in_options => "options.profile".to_string(),
            Self::Profile => "model".to_string(),
        };
        endpoint_error_response(
            endpoint,
            StatusCode::BAD_REQUEST,
            err_code::INVALID_REQUEST,
            oai_type::INVALID_REQUEST,
            oai_code::INVALID_REQUEST,
            Some(&param),
            self.message(requested_model, &param),
        )
    }
}

/// Select the LoRA `resolved` pins in the `options` of an encode, score or
/// extract request.
///
/// The LoRA goes out by its source, also when the caller named it: every
/// worker resolves the source, and it means the same weights whatever profile
/// `options` names.
///
/// # Errors
///
/// The caller selects another LoRA or a profile without this one.
pub(crate) fn select_alias_lora_option(
    state: &AppState,
    resolved: &ResolvedModelSpec,
    options: &mut serde_json::Map<String, Value>,
) -> Result<(), AliasLoraRefusal> {
    let Some(lora) = resolved.lora.as_deref() else {
        return Ok(());
    };
    let entry = state.model_registry.get_model_info(&resolved.model);
    let adapter_options = entry.as_ref().and_then(profile_adapter_options);
    let pinned = lora_source(adapter_options, lora);
    // `options.profile` decides which names a worker allows, not which weights
    // they mean: the loaded model, the alias's target, maps names to weights.
    let mut named_in = adapter_options;
    if let (Some(profile), Some(entry)) = (
        options.get("profile").and_then(Value::as_str),
        entry.as_ref(),
    ) {
        named_in = entry
            .profile_configs
            .get(profile)
            .and_then(|profile| profile.adapter_options.as_ref());
        if !named_in.is_some_and(|options| profile_declares_lora(options, pinned, true)) {
            return Err(AliasLoraRefusal::Profile);
        }
    }
    // Workers read `lora` as a served name first, which can be another LoRA's.
    if [adapter_options, named_in]
        .iter()
        .any(|profile| lora_source(*profile, pinned) != pinned)
    {
        return Err(AliasLoraRefusal::Profile);
    }
    for field in super::lora::FIELDS {
        if options.get(field).is_some_and(|value| {
            value.as_str().map(|name| lora_source(named_in, name)) != Some(pinned)
        }) {
            return Err(AliasLoraRefusal::Caller(field));
        }
    }
    for field in super::lora::FIELDS {
        options.remove(field);
    }
    options.insert("lora".to_string(), json!(pinned));
    Ok(())
}

/// The LoRA [`select_alias_lora_option`] put in `options`.
pub(crate) fn selected_lora_source(options: Option<&Value>) -> Option<AliasLoraSource> {
    let source = options?.get("lora")?.as_str()?;
    Some(AliasLoraSource(source.to_string()))
}

/// Select the LoRA `resolved` pins as a generation's `lora_adapter`, where
/// `null` and an absent field are the same. Generation knows a LoRA by its
/// served name, so `dispatch_model`, which can be another profile that serves
/// grammars, must give that name the same weights.
///
/// # Errors
///
/// The caller selects another LoRA, or `dispatch_model` does not have this one.
fn select_alias_generate_lora(
    state: &AppState,
    resolved: &ResolvedModelSpec,
    dispatch_model: &str,
    lora_adapter: &mut Option<String>,
) -> Result<(), AliasLoraRefusal> {
    let Some(lora) = resolved.lora.as_deref() else {
        return Ok(());
    };
    let entry = state.model_registry.get_model_info(&resolved.model);
    let adapter_options = entry.as_ref().and_then(profile_adapter_options);
    let pinned = lora_source(adapter_options, lora);
    let serving = state.model_registry.get_model_info(dispatch_model);
    let serving_options = serving.as_ref().and_then(profile_adapter_options);
    let serves = serving.is_none()
        || serving_options.is_some_and(|options| {
            options
                .get("loadtime")
                .and_then(|loadtime| loadtime.get("lora_paths")?.get(lora))
                .is_some()
                && lora_source(Some(options), lora) == pinned
        });
    if !serves {
        return Err(AliasLoraRefusal::Profile);
    }
    // The names a request uses are those of the profile that serves it.
    if lora_adapter
        .as_deref()
        .is_some_and(|name| lora_source(serving_options, name) != pinned)
    {
        return Err(AliasLoraRefusal::Caller("lora_adapter"));
    }
    *lora_adapter = Some(lora.to_string());
    Ok(())
}

/// Select the LoRA `resolved` pins in a request's work, as if the caller had
/// named it. `dispatch_model` is the model the work is published for.
///
/// # Errors
///
/// The caller selects another LoRA, or the serving profile does not have it.
pub fn select_alias_lora(
    state: &AppState,
    resolved: &ResolvedModelSpec,
    dispatch_model: &str,
    params: &mut publisher::WorkParams,
) -> Result<(), AliasLoraRefusal> {
    if resolved.lora.is_none() {
        return Ok(());
    }
    if let Some(generate) = params.generate.as_mut() {
        return select_alias_generate_lora(
            state,
            resolved,
            dispatch_model,
            &mut generate.lora_adapter,
        );
    }
    let mut options = match params.options.take() {
        Some(Value::Object(options)) => options,
        _ => serde_json::Map::new(),
    };
    let selected = select_alias_lora_option(state, resolved, &mut options);
    params.options = Some(Value::Object(options));
    selected
}

/// Whether `spec` names a configured job/friendly alias, matched exactly as
/// [`resolve_model_spec_with_aliases`] matches it: a `bundle:/` prefix is
/// dropped, then [`lookup_alias`] (lower case, then the base before a
/// `:profile`) runs on the id as given and, when it contains `__`, on its
/// `/` form. Unlike the resolution, the registry is never consulted, so the
/// answer depends only on `spec` and the alias names.
pub(crate) fn names_model_alias(
    aliases: &std::collections::HashMap<String, String>,
    spec: &str,
) -> bool {
    let (_bundle, model) = parse_model_spec(spec);
    lookup_alias(aliases, &model).is_some()
        || (model.contains("__") && lookup_alias(aliases, &model.replace("__", "/")).is_some())
}

/// `pub` for the same reason as [`resolve_model_spec_with_aliases`]: the
/// estimate receives a target PATH and must decode its model segment the way
/// the route does before rating it.
pub fn decode_model_path(raw: &str) -> Result<String, String> {
    percent_decode_str(raw)
        .decode_utf8()
        .map(|decoded| decoded.into_owned())
        .map_err(|_| "model path is not valid UTF-8 after percent decoding".to_string())
}

fn resolve_machine_profile(
    gpu: &str,
    gpu_profile_map: &std::collections::HashMap<String, String>,
) -> String {
    // Lowercase the input once and reuse it for both the exact and the
    // `-spot` variant lookup. Previously we paid two `to_lowercase()`
    // heap allocations per request even in the common "already
    // canonical, not in the map" case.
    let gpu_lower = gpu.to_ascii_lowercase();
    if let Some(val) = gpu_profile_map.get(&gpu_lower) {
        return val.clone();
    }

    let mut spot_key = gpu_lower;
    spot_key.push_str("-spot");
    if let Some(val) = gpu_profile_map.get(&spot_key) {
        info!(from = gpu, to = %val, "resolved machine_profile");
        return val.clone();
    }

    gpu.to_string()
}

fn insert_duration_header(headers: &mut HeaderMap, name: &'static str, duration: Duration) {
    if let Ok(value) = HeaderValue::from_str(&format!("{:.1}", duration.as_secs_f64() * 1000.0)) {
        headers.insert(HeaderName::from_static(name), value);
    }
}

fn insert_timing_header(headers: &mut HeaderMap, name: &'static str, value_ms: f64) {
    if let Ok(value) = HeaderValue::from_str(&format!("{value_ms:.1}")) {
        headers.insert(HeaderName::from_static(name), value);
    }
}

fn max_result_timing<F>(results: &[&publisher::WorkResult], field: F) -> Option<f64>
where
    F: Fn(&publisher::WorkResult) -> Option<f64>,
{
    results
        .iter()
        .filter_map(|result| field(result))
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
}

fn insert_optional_timing_header(
    headers: &mut HeaderMap,
    name: &'static str,
    value_ms: Option<f64>,
) {
    let Some(value_ms) = value_ms else {
        return;
    };
    if value_ms <= 0.0 {
        return;
    }
    if let Ok(value) = HeaderValue::from_str(&format!("{value_ms:.1}")) {
        headers.insert(HeaderName::from_static(name), value);
    }
}

fn insert_model_revision_header(
    headers: &mut HeaderMap,
    model_revision: Option<&str>,
    expected_bundle_config_hash: &str,
    successful: &[&publisher::WorkResult],
) {
    if expected_bundle_config_hash.is_empty()
        || successful.is_empty()
        || successful.iter().any(|result| {
            result.executed_bundle_config_hash.as_deref() != Some(expected_bundle_config_hash)
        })
    {
        return;
    }
    if model_revision.is_none() {
        return;
    }
    if let Ok(value) = HeaderValue::from_str(expected_bundle_config_hash) {
        headers.insert(HeaderName::from_static("x-sie-model-revision"), value);
    }
}

fn insert_buffered_generation_model_revision_header(
    headers: &mut HeaderMap,
    model_revision: Option<&str>,
    expected_bundle_config_hash: &str,
    outcome: &crate::queue::streaming::StreamOutcome,
) {
    if expected_bundle_config_hash.is_empty()
        || outcome.executed_bundle_config_hash.as_deref() != Some(expected_bundle_config_hash)
    {
        return;
    }
    if model_revision.is_none() {
        return;
    }
    if let Ok(value) = HeaderValue::from_str(expected_bundle_config_hash) {
        headers.insert(HeaderName::from_static("x-sie-model-revision"), value);
    }
}

fn insert_execution_identity_header(
    headers: &mut HeaderMap,
    successful: &[&publisher::WorkResult],
) {
    insert_unanimous_sha256_header(
        headers,
        successful,
        "x-sie-execution-identity-sha256",
        |result| result.execution_identity_sha256.as_deref(),
    );
}

fn insert_execution_binding_header(headers: &mut HeaderMap, successful: &[&publisher::WorkResult]) {
    insert_unanimous_sha256_header(
        headers,
        successful,
        "x-sie-execution-binding-sha256",
        |result| result.execution_binding_sha256.as_deref(),
    );
}

fn insert_unanimous_sha256_header<'a>(
    headers: &mut HeaderMap,
    successful: &[&'a publisher::WorkResult],
    header_name: &'static str,
    field: impl Fn(&'a publisher::WorkResult) -> Option<&'a str>,
) {
    let Some(first) = successful.first().and_then(|result| field(result)) else {
        return;
    };
    if !is_lower_sha256(first) || successful.iter().any(|result| field(result) != Some(first)) {
        return;
    }
    if let Ok(value) = HeaderValue::from_str(first) {
        headers.insert(HeaderName::from_static(header_name), value);
    }
}

fn insert_stream_execution_identity_header(
    headers: &mut HeaderMap,
    outcome: &crate::queue::streaming::StreamOutcome,
) {
    insert_stream_sha256_header(
        headers,
        "x-sie-execution-identity-sha256",
        outcome.execution_identity_sha256.as_deref(),
    );
}

fn insert_stream_execution_binding_header(
    headers: &mut HeaderMap,
    outcome: &crate::queue::streaming::StreamOutcome,
) {
    insert_stream_sha256_header(
        headers,
        "x-sie-execution-binding-sha256",
        outcome.execution_binding_sha256.as_deref(),
    );
}

fn insert_stream_sha256_header(
    headers: &mut HeaderMap,
    header_name: &'static str,
    value: Option<&str>,
) {
    let Some(value) = value.filter(|value| is_lower_sha256(value)) else {
        return;
    };
    if let Ok(value) = HeaderValue::from_str(value) {
        headers.insert(HeaderName::from_static(header_name), value);
    }
}

fn insert_queue_worker_timing_headers(
    headers: &mut HeaderMap,
    successful: &[&publisher::WorkResult],
) {
    if successful.is_empty() {
        return;
    }

    insert_timing_header(
        headers,
        "x-queue-time",
        max_result_timing(successful, |result| result.queue_ms).unwrap_or(0.0),
    );
    insert_timing_header(
        headers,
        "x-inference-time",
        max_result_timing(successful, |result| result.inference_ms).unwrap_or(0.0),
    );
    insert_optional_timing_header(
        headers,
        "x-tokenization-time",
        max_result_timing(successful, |result| result.tokenization_ms),
    );
    insert_optional_timing_header(
        headers,
        "x-postprocessing-time",
        max_result_timing(successful, |result| result.postprocessing_ms),
    );
    insert_optional_timing_header(
        headers,
        "x-payload-fetch-time",
        max_result_timing(successful, |result| result.payload_fetch_ms),
    );
}

pub(crate) fn is_valid_compat_model_id(model: &str) -> bool {
    let mut chars = model.chars();
    chars
        .next()
        .is_some_and(|value| value.is_ascii_alphanumeric())
        && !model.contains("..")
        && !model.contains('\\')
        && chars
            .all(|value| value.is_ascii_alphanumeric() || matches!(value, '.' | '_' | '/' | '-'))
}

pub(crate) fn is_openai_compat_forwarded_header(name: &str) -> bool {
    [
        "x-sie-request-id",
        "x-sie-served-by",
        "x-sie-upstream",
        "x-sie-fallback-reason",
        "x-sie-fallback-error",
        "x-sie-version",
        "x-sie-server-version",
        "x-sie-worker",
        "x-queue-publish-time",
        "x-queue-wait-time",
        "x-queue-time",
        "x-sie-model-revision",
        "x-sie-execution-identity-sha256",
        "x-sie-execution-binding-sha256",
        "x-inference-time",
        "x-tokenization-time",
        "x-postprocessing-time",
        "x-payload-fetch-time",
    ]
    .iter()
    .any(|allowed| name.eq_ignore_ascii_case(allowed))
}

/// Headers copied from an inbound OpenAI-compatible request onto the
/// internal SIE-native request it is rewritten into. Auth/routing
/// hints plus the W3C trace headers (`traceparent`/`tracestate`) so the
/// worker span continues the client's trace instead of rooting a fresh
/// one — every other endpoint already injects queue trace context, and
/// without this embeddings would be the lone disconnected path.
pub(crate) fn is_openai_compat_inner_request_header(name: &str) -> bool {
    [
        "authorization",
        "x-api-key",
        "x-sie-machine-profile",
        "x-sie-pool",
        "x-sie-engine",
        "x-sie-sdk-version",
        "x-sie-remote",
        "traceparent",
        "tracestate",
    ]
    .iter()
    .any(|allowed| name.eq_ignore_ascii_case(allowed))
}

/// Re-surface a SIE-native error response from an inner primitive call
/// (used to service an OpenAI-compatible endpoint) in the OpenAI ``{error:{…}}``
/// envelope. The inner path emits ``{detail:{code,message}}`` (and, for the
/// 502/503 SDK-stable shapes, ``{error:{…}}``); a client that wraps
/// ``client.embeddings.create(...)`` in ``except openai.APIError`` cannot
/// parse those, so we map the inner ``detail.code`` / ``error.code`` (or,
/// absent both, the HTTP status) through
/// [`crate::http_error::openai_error_from_detail_code`] and rebuild the body.
/// The upstream status, allowlisted ``x-…`` headers, and
/// ``Retry-After`` (so 429/503 auto-retry still works) are preserved. The
/// inner ``message`` is already gateway-sanitized (field names + validation
/// text, never request content or raw upstream internals); unparseable
/// bodies fall back to a generic message, never the raw bytes.
pub(crate) async fn translate_inner_compat_error(resp: Response) -> Response {
    translate_inner_compat_error_with_param(resp, |_, _, _| None).await
}

/// [`translate_inner_compat_error`], with the OpenAI ``param`` chosen by
/// ``param_for`` from the status, the inner SIE code and the inner message.
/// A route uses it when it knows which of its request fields an inner refusal
/// is about.
pub(crate) async fn translate_inner_compat_error_with_param(
    resp: Response,
    param_for: impl FnOnce(StatusCode, &str, &str) -> Option<&'static str>,
) -> Response {
    // Deliberately NOT [`MAX_COMPAT_RESPONSE_BODY`]. This buffers an ERROR
    // envelope — a code and a sanitized message, kilobytes at the outside — so
    // 16 MiB is already orders of magnitude above any real body here and the
    // amplification that forced the embeddings cap up does not exist. Raising
    // it by symmetry would only widen the buffer an unhealthy upstream can make
    // the gateway hold.
    const MAX: usize = 16 * 1024 * 1024;
    let (parts, body) = resp.into_parts();
    let status = parts.status;
    let headers = parts.headers;
    let parsed: Value = match to_bytes(body, MAX).await {
        Ok(b) => serde_json::from_slice(&b).unwrap_or(Value::Null),
        Err(_) => Value::Null,
    };
    // SIE-native `detail.code` / SDK-stable `error.code` is the precise
    // discriminator; fall back to the HTTP status only when the body is
    // unparseable or lacks a structured code.
    let sie_code = parsed
        .get("detail")
        .or_else(|| parsed.get("error"))
        .and_then(|d| d.get("code"))
        .and_then(|c| c.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| sie_code_from_status(status));
    // Prefer the already-sanitized inner message from either shape.
    let message = parsed
        .get("detail")
        .and_then(|d| d.get("message"))
        .or_else(|| parsed.get("error").and_then(|e| e.get("message")))
        .and_then(|m| m.as_str())
        .unwrap_or("internal server error")
        .to_string();
    let param = param_for(status, &sie_code, &message);
    let mut body = embeddings_error(&sie_code, param, message);
    // The inner `MODEL_NOT_FOUND` was built by this gateway for the same
    // caller, so its `suggestions` are already limited to ids that caller may
    // list. Carry them over; anything that is not a list of strings is dropped.
    if sie_code == err_code::MODEL_NOT_FOUND {
        let suggestions = parsed
            .get("detail")
            .or_else(|| parsed.get("error"))
            .and_then(|d| d.get("suggestions"))
            .and_then(Value::as_array)
            .filter(|ids| !ids.is_empty() && ids.iter().all(Value::is_string));
        if let (Some(ids), Some(error)) = (
            suggestions,
            body.get_mut("error").and_then(Value::as_object_mut),
        ) {
            error.insert("suggestions".to_string(), Value::Array(ids.clone()));
        }
    }
    let mut out = (status, Json(body)).into_response();
    // Keep gateway-owned translation faults visible to metered compositions.
    *out.extensions_mut() = parts.extensions;
    for (k, v) in headers.iter() {
        let n = k.as_str();
        if is_openai_compat_forwarded_header(n) || n.eq_ignore_ascii_case("retry-after") {
            out.headers_mut().insert(k.clone(), v.clone());
        }
    }
    if let Ok(value) = HeaderValue::from_str(&sie_code) {
        out.headers_mut()
            .insert(HeaderName::from_static("x-sie-error-code"), value);
    }
    out
}

/// Map an HTTP status to the SIE-native ``code`` used as a fallback when an
/// inner error body carries no ``detail.code`` / ``error.code``. Mirrors the
/// status-to-code pairing in [`crate::http_error::openai_error_from_detail_code`].
fn sie_code_from_status(status: StatusCode) -> String {
    match status {
        StatusCode::BAD_REQUEST => err_code::INVALID_REQUEST,
        StatusCode::NOT_FOUND => err_code::MODEL_NOT_FOUND,
        StatusCode::PAYLOAD_TOO_LARGE => err_code::PAYLOAD_TOO_LARGE,
        StatusCode::TOO_MANY_REQUESTS => "RATE_LIMIT",
        StatusCode::SERVICE_UNAVAILABLE => err_code::QUEUE_UNAVAILABLE,
        StatusCode::GATEWAY_TIMEOUT => err_code::GATEWAY_TIMEOUT,
        _ => err_code::INTERNAL_ERROR,
    }
    .to_string()
}

fn result_decode_error_value(r: &publisher::WorkResult, message: String) -> serde_json::Value {
    json!({
        "item_index": r.item_index,
        "work_item_id": r.work_item_id,
        "error": {
            "code": RESULT_DECODE_FAILED_ERROR_CODE,
            "message": message,
        },
    })
}

/// The `usage` block for an items-shaped queue response, summed from the
/// workers' own authoritative [`publisher::UnitCounts`].
///
/// Serves `score`, `encode` and `extract`: their envelopes report the same shape
/// from the same numbers, so a caller reading `usage` on either endpoint reads
/// the post-tokenization count the worker measured — never a character
/// estimate. `None` when ANY successful result lacks the dimension: a partial
/// sum is not a measurement of the request, and omitting is the only honest
/// rendering of "this path could not count". A unit of `0` is a measurement and
/// is reported as such.
fn aggregate_result_usage(successful: &[&publisher::WorkResult]) -> Option<Value> {
    if successful.is_empty() {
        return None;
    }
    let mut input_tokens = 0_u64;
    let mut images = 0_u64;
    let mut all_have_images = true;
    let mut content_tokens = Some(0_u64);
    for result in successful {
        let units = result.units.as_ref()?;
        let result_input_tokens = units.input_tokens?;
        input_tokens = input_tokens.checked_add(result_input_tokens)?;
        match units.images {
            Some(value) => images = images.checked_add(value)?,
            None => all_have_images = false,
        }
        content_tokens = match (content_tokens, units.content_input_tokens) {
            (Some(total), Some(value)) if value <= result_input_tokens => total.checked_add(value),
            _ => None,
        };
    }

    let mut usage = Map::new();
    usage.insert("input_tokens".to_string(), json!(input_tokens));
    if all_have_images {
        usage.insert("images".to_string(), json!(images));
    }
    if let Some(content_tokens) = content_tokens {
        usage.insert(
            "input_tokens_details".to_string(),
            json!({ "content_tokens": content_tokens }),
        );
    }
    Some(Value::Object(usage))
}

/// A [`WholeBatch`] extract reply: every item in input order, a failed one as
/// `{"error": {"code", "message"}}` in its slot.
fn whole_batch_body(
    model: &str,
    results: &[publisher::WorkResult],
    successful: &[&publisher::WorkResult],
) -> Vec<u8> {
    let mut ordered: Vec<&publisher::WorkResult> = results.iter().collect();
    ordered.sort_by_key(|result| result.item_index);
    let items: Vec<Value> = ordered
        .into_iter()
        .map(|result| {
            if !result.success {
                return json!({"error": {
                    "code": result.error_code,
                    "message": result.error,
                    "retry_after_s": result.retry_after_s,
                }});
            }
            match rmp_serde::from_slice::<rmpv::Value>(&result.result_msgpack) {
                Ok(value) => rmpv_to_response_json(value),
                Err(err) => result_decode_error_value(
                    result,
                    format!("failed to decode result_msgpack: {err}"),
                ),
            }
        })
        .collect();
    let mut response = Map::new();
    response.insert("model".to_string(), json!(model));
    response.insert("items".to_string(), Value::Array(items));
    if let Some(usage) = aggregate_result_usage(successful) {
        response.insert("usage".to_string(), usage);
    }
    serde_json::to_vec(&response).unwrap_or_default()
}

fn build_queue_success_body(
    endpoint: &str,
    model: &str,
    successful: &[&publisher::WorkResult],
    use_msgpack: bool,
) -> Vec<u8> {
    // Generate has its own envelope shape: ``{model, text, finish_reason, usage}``
    // composed from the worker's single result blob. Items/score envelopes
    // continue to wrap a list, even when length==1.
    if endpoint == "generate" {
        return build_generate_success_body(model, successful, use_msgpack);
    }

    let content_key = if endpoint == "score" {
        "scores"
    } else {
        "items"
    };

    let usage = if matches!(endpoint, "score" | "encode" | "extract") {
        aggregate_result_usage(successful)
    } else {
        None
    };

    if use_msgpack {
        // Msgpack: build {"model": ..., "items"|"scores": [raw_blobs...]}
        // at byte level. The worker already produced msgpack bytes, so the
        // success path trusts and appends them directly instead of decoding and
        // cloning every blob. JSON responses still decode defensively below.
        let payload_len = successful
            .iter()
            .map(|r| r.result_msgpack.len())
            .sum::<usize>();
        let mut packer = rmp::encode::buffer::ByteBuf::new();
        rmp::encode::write_map_len(&mut packer, if usage.is_some() { 3 } else { 2 }).unwrap();
        rmp::encode::write_str(&mut packer, "model").unwrap();
        rmp::encode::write_str(&mut packer, model).unwrap();
        rmp::encode::write_str(&mut packer, content_key).unwrap();
        let mut parts = if endpoint == "score" && successful.len() == 1 {
            let mut parts = packer.into_vec();
            parts.reserve(payload_len);
            parts.extend_from_slice(&successful[0].result_msgpack);
            parts
        } else {
            rmp::encode::write_array_len(&mut packer, successful.len() as u32).unwrap();
            let mut parts = packer.into_vec();
            parts.reserve(payload_len);
            for result in successful {
                parts.extend_from_slice(&result.result_msgpack);
            }
            parts
        };
        if let Some(usage) = usage {
            let mut usage_packer = rmp::encode::buffer::ByteBuf::new();
            rmp::encode::write_str(&mut usage_packer, "usage").unwrap();
            parts.extend_from_slice(&usage_packer.into_vec());
            parts.extend_from_slice(
                &rmp_serde::to_vec_named(&usage).expect("score usage JSON value must serialize"),
            );
        }
        parts
    } else {
        // JSON: decode each blob, convert numpy arrays, wrap in the server
        // envelope. The result blobs typically carry msgpack_numpy-encoded
        // arrays; `rmpv_to_response_json` decodes those without bouncing large
        // binary buffers through serde_json byte arrays.
        let mut result_items: Vec<serde_json::Value> = successful
            .iter()
            .map(
                |r| match rmp_serde::from_slice::<rmpv::Value>(&r.result_msgpack) {
                    Ok(rmpv_val) => rmpv_to_response_json(rmpv_val),
                    Err(err) => result_decode_error_value(
                        r,
                        format!("failed to decode result_msgpack: {err}"),
                    ),
                },
            )
            .collect();
        let items_val = if endpoint == "score" && result_items.len() == 1 {
            match result_items.pop() {
                Some(serde_json::Value::Array(arr)) => serde_json::Value::Array(arr),
                Some(other) => serde_json::Value::Array(vec![other]),
                None => serde_json::Value::Array(Vec::new()),
            }
        } else {
            serde_json::Value::Array(result_items)
        };
        let mut response = Map::new();
        response.insert("model".to_string(), json!(model));
        response.insert(content_key.to_string(), items_val);
        if let Some(usage) = usage {
            response.insert("usage".to_string(), usage);
        }
        serde_json::to_vec(&response).unwrap_or_default()
    }
}

/// Streaming response body. Aggregates a [`StreamOutcome`] into
/// the v1 HTTP envelope, keeping the walking-skeleton's top-level field names
/// (``model``, ``text``, ``finish_reason``, ``usage``) and adding the
/// SIE-native ``attempt_id``, ``ttft_ms``, ``tpot_ms``.
pub(crate) fn build_generate_success_body_v2(
    model: &str,
    outcome: &crate::queue::streaming::StreamOutcome,
    use_msgpack: bool,
) -> Vec<u8> {
    let usage_value = outcome.usage.as_ref().map(|usage| json!(usage));
    let mut body = serde_json::Map::new();
    body.insert("model".to_string(), json!(model));
    body.insert("text".to_string(), json!(outcome.text));
    body.insert("finish_reason".to_string(), json!(outcome.finish_reason));
    if let Some(u) = usage_value {
        body.insert("usage".to_string(), u);
    }
    body.insert("attempt_id".to_string(), json!(outcome.attempt_id));
    if let Some(t) = outcome.ttft_ms {
        body.insert("ttft_ms".to_string(), json!(t));
    }
    if let Some(t) = outcome.tpot_ms {
        body.insert("tpot_ms".to_string(), json!(t));
    }
    let value = serde_json::Value::Object(body);
    if use_msgpack {
        rmp_serde::to_vec_named(&value).unwrap_or_default()
    } else {
        serde_json::to_vec(&value).unwrap_or_default()
    }
}

/// Compose the walking-skeleton's generate response from the worker's single result.
///
/// The worker publishes ``{text, finish_reason, usage}`` as the msgpack blob
/// in :class:`WorkResult.result_msgpack`. The gateway response shape adds
/// ``model`` and keeps everything else flat — no ``items`` list, no
/// per-item wrapper, since generate always produces exactly one result.
#[allow(dead_code)]
fn build_generate_success_body(
    model: &str,
    successful: &[&publisher::WorkResult],
    use_msgpack: bool,
) -> Vec<u8> {
    // Defensive: the queue path should have exactly one successful result
    // (``total_items == 1`` is set for generate in ``publish_work``). An
    // empty list here is a bug; emit a usable error rather than panic.
    let blob = match successful.first() {
        Some(r) => &r.result_msgpack,
        None => {
            return serde_json::to_vec(&json!({
                "error": "generate request produced no successful result",
            }))
            .unwrap_or_default();
        }
    };

    let decoded: rmpv::Value = match rmp_serde::from_slice(blob) {
        Ok(v) => v,
        Err(err) => {
            return serde_json::to_vec(&json!({
                "error": format!("failed to decode generate result: {err}"),
            }))
            .unwrap_or_default();
        }
    };
    let mut value = rmpv_to_response_json(decoded);
    if let serde_json::Value::Object(ref mut map) = value {
        map.insert("model".to_string(), json!(model));
    }

    if use_msgpack {
        rmp_serde::to_vec_named(&value).unwrap_or_default()
    } else {
        serde_json::to_vec(&value).unwrap_or_default()
    }
}

/// Check client SDK version skew.
/// Warns once per minor version if client SDK differs by >1 minor version.
pub(crate) fn check_sdk_version(headers: &HeaderMap) {
    let Some(sdk_version) = headers
        .get("x-sie-sdk-version")
        .and_then(|v| v.to_str().ok())
    else {
        return;
    };

    // Fast path: this SDK version was already parsed on a previous
    // request. A successful hit avoids the `split('.')` allocation
    // and `u32::parse` on every subsequent request.
    let cached = SDK_VERSION_CACHE.get(sdk_version).map(|v| *v);
    let sdk_minor = match cached {
        Some(Some(m)) => Some(m),
        Some(None) => return, // header is malformed; stop re-parsing it
        None => {
            // First request for this version string — parse once and
            // memoise. Parse semver-like string (e.g. "0.2.3" → 2).
            let parsed = sdk_version
                .split('.')
                .nth(1)
                .and_then(|p| p.parse::<u32>().ok());
            // Size-capped insert: once the cache is full we stop
            // memoising so a hostile client can't walk unique
            // header values and grow the map forever. `len()` is
            // a snapshot so two racing inserts can push us one or
            // two entries over the cap — that's fine, the point
            // is bounded growth, not a strict bound.
            if SDK_VERSION_CACHE.len() < SDK_VERSION_CACHE_CAP {
                SDK_VERSION_CACHE.insert(Arc::<str>::from(sdk_version), parsed);
            }
            parsed
        }
    };

    let Some(sdk_minor) = sdk_minor else { return };

    // Size-capped insert (mirrors `SDK_VERSION_CACHE`): `sdk_minor` is
    // parsed from a caller-supplied header, so a hostile client could
    // otherwise walk unique minor numbers (`0.<n>.0`) and grow this set
    // without bound. Past the cap we stop tracking "already warned" and
    // fall back to warning-on-every-skewed-request — noisier logs, but
    // bounded memory. `len()` is a racy snapshot; a couple of entries of
    // slop over the cap is fine, the point is bounded growth.
    if sdk_minor.abs_diff(*GATEWAY_VERSION_MINOR) > 1
        && SDK_WARNED_MINORS.len() < SDK_WARNED_MINORS_CAP
        && SDK_WARNED_MINORS.insert(sdk_minor)
    {
        warn!(
            sdk_version = %sdk_version,
            gateway_version = GATEWAY_VERSION,
            "client SDK version skew detected (>1 minor version difference)"
        );
    }
}

/// Parse request body once, extract both raw items and work params for queue mode.
///
/// `is_msgpack` is computed by the caller from the `content-type`
/// header before the request body is consumed, which lets us avoid
/// holding on to a full `HeaderMap` clone just to read two flags.
///
/// Items are returned as `rmpv::Value`. This lets msgpack request
/// bodies pass straight through to the worker without the old
/// `msgpack → rmpv::Value → serde_json::Value → msgpack` detour
/// (which in particular blew every `bin` field up into a
/// `Vec<serde_json::Value::Number>` — ~16 MiB of allocations per
/// 1 MiB of binary input). JSON bodies are converted to `rmpv` once
/// via [`json_item_to_rmpv`]. Known native media byte fields are
/// base64-decoded into msgpack `bin` to mirror the worker's typed JSON
/// decode; the rest of the JSON item shape is converted cheaply and
/// losslessly.
/// Failure modes for :func:`parse_queue_request`. ``Generic`` keeps
/// the walking-skeleton's string-based wire-error behaviour (caller wraps in a
/// generic 400). ``PreBuilt`` carries an already-shaped OpenAI error
/// envelope so grammar safety violations can surface with
/// their precise ``param`` / ``code`` rather than being re-wrapped.
#[derive(Debug)]
pub enum QueueParseError {
    /// Caller surfaces as a generic 400 with the message body.
    Generic(String),
    /// Caller returns the response verbatim (already 400 with the
    /// correct OpenAI envelope).
    PreBuilt(Response),
}

impl From<String> for QueueParseError {
    fn from(s: String) -> Self {
        QueueParseError::Generic(s)
    }
}

// The body-parse helpers below all carry an ``Err`` arm shaped as a
// fully-built ``axum::response::Response`` so grammar
// validation can surface the precise OpenAI envelope (``param`` /
// ``code``) without re-wrapping. ``Response`` is large (>128 B) so
// clippy::result_large_err fires; we accept the cost — boxing
// would force every caller to dereference at the recovery site and
// match the pre-existing ``ChatParamsResult::Err(Response)`` shape.
#[allow(clippy::result_large_err)]
pub fn parse_queue_request(
    body: &[u8],
    is_msgpack: bool,
    endpoint: &str,
) -> Result<(Vec<rmpv::Value>, publisher::WorkParams), QueueParseError> {
    let (items, params) = if is_msgpack {
        parse_queue_request_msgpack(body, endpoint)?
    } else {
        parse_queue_request_json(body, endpoint)?
    };
    validate_queue_item_shapes(endpoint, &items, &params)?;
    Ok((items, params))
}

pub(crate) const MAX_SCORE_ITEMS: usize = 1000;
pub(crate) const MAX_EMBEDDING_INPUTS: usize = 256;
/// Mirrors `sie_server.core.extract_cost.MAX_EXTRACT_LABELS`, which the
/// server's HTTP API enforces on `params.labels`.
pub(crate) const MAX_EXTRACT_LABELS: usize = 1000;

/// Labels an extract request carries: `params.labels` plus every label of
/// `params.options.label_groups`. A group whose value is not an array counts
/// as one label.
pub(crate) fn extract_label_count(params: &publisher::WorkParams) -> usize {
    let labels = params.labels.as_ref().map_or(0, Vec::len);
    let grouped = params
        .options
        .as_ref()
        .and_then(|options| options.get("label_groups"))
        .and_then(serde_json::Value::as_object)
        .map_or(0, |groups| {
            groups
                .values()
                .map(|group| group.as_array().map_or(1, Vec::len))
                .fold(0usize, usize::saturating_add)
        });
    labels.saturating_add(grouped)
}

/// Reject queue-request bodies whose per-item / query shapes the worker
/// cannot consume, at ingress, instead of forwarding them to a GPU lane
/// where they NAK and burn ~15s of in-lane retries before surfacing a 500.
///
/// The worker's typed contract (ScoreRequest.query: Item, {Encode,Score,
/// Extract}Request.items: list[Item]) requires every query and every work
/// item to be a map/object. Well-formed SDK traffic (msgpack AND correctly
/// shaped JSON) always satisfies this, so this only rejects malformed
/// bodies and leaves the happy path byte-identical.
///
/// Runs on the shared rmpv representation both wire paths converge on, so a
/// single call from `parse_queue_request` closes the class for JSON and
/// msgpack alike.
#[allow(clippy::result_large_err)]
fn validate_queue_item_shapes(
    endpoint: &str,
    items: &[rmpv::Value],
    params: &publisher::WorkParams,
) -> Result<(), QueueParseError> {
    // `generate` carries no items array (prompt/sampling live under
    // params.generate); skip it entirely.
    if endpoint == "generate" {
        return Ok(());
    }

    // score: a PRESENT query must be a map. A missing query defaults to an
    // empty map upstream (work_params_from_json / _from_rmpv), which is a
    // Map and passes, so this only rejects an explicit non-map query
    // (string / number / array / null).
    if endpoint == "score" {
        if items.is_empty() {
            return Err("'items' must contain at least one candidate"
                .to_string()
                .into());
        }
        if items.len() > MAX_SCORE_ITEMS {
            return Err(
                format!("'items' must contain at most {MAX_SCORE_ITEMS} candidates").into(),
            );
        }
        if let Some(query) = params.query_item.as_ref() {
            if !matches!(query, rmpv::Value::Map(_)) {
                return Err("'query' must be an object".to_string().into());
            }
            validate_item_text(query, "query")?;
        }
    }

    if endpoint == "extract" && extract_label_count(params) > MAX_EXTRACT_LABELS {
        return Err(format!(
            "'labels' and 'options.label_groups' must contain at most {MAX_EXTRACT_LABELS} labels together"
        )
        .into());
    }

    // Every work item must be a map/object.
    for (index, item) in items.iter().enumerate() {
        if !matches!(item, rmpv::Value::Map(_)) {
            return Err(format!("item at index {index} must be an object").into());
        }
        if endpoint == "extract" {
            validate_extract_item(item, index)?;
        } else {
            validate_item_text(item, &format!("items[{index}]"))?;
        }
        if endpoint == "encode" && !item_has_content(item) {
            return Err(format!(
                "items[{index}] has no content: set one of {}",
                ITEM_CONTENT_FIELDS.join(", ")
            )
            .into());
        }
    }

    Ok(())
}

/// Whether an item carries content the worker will keep. An item has content
/// when `text` or a media field holds a non-null value. The worker reads
/// `content` as an alias for `text` only when the item has no `text` key, so
/// `content` counts only then. A MessagePack map may repeat a key and the
/// worker keeps the last value, so the last entry of each key decides. An
/// empty value (`""`, `[]`) counts as present and is left to the model to
/// judge. Only encode is checked: some extractors read an item's `metadata`
/// alone, and score items are left to the worker.
fn item_has_content(item: &rmpv::Value) -> bool {
    let Some(fields) = item.as_map() else {
        return false;
    };
    let kept = |name: &str| {
        fields
            .iter()
            .rev()
            .find(|(key, _)| rmpv_key_eq(key, name))
            .map(|(_, value)| value)
    };
    let text = match kept("text") {
        Some(value) => !value.is_nil(),
        None => kept(ITEM_TEXT_ALIAS).is_some_and(|value| !value.is_nil()),
    };
    text || ITEM_CONTENT_FIELDS
        .iter()
        .filter(|field| **field != "text")
        .any(|field| kept(field).is_some_and(|value| !value.is_nil()))
}

/// Item fields that carry content. A body without `items` (or the `input` /
/// `inputs` aliases) is read as a single item only when it has one of these;
/// otherwise there is nothing to run and the request is refused at ingress.
const ITEM_CONTENT_FIELDS: [&str; 5] = ["text", "images", "audio", "video", "document"];

/// The worker reads `content` as an alias for `text` when `text` is absent, so
/// it counts as item content wherever `ITEM_CONTENT_FIELDS` does.
const ITEM_TEXT_ALIAS: &str = "content";

const MISSING_ITEMS_MESSAGE: &str = "field 'items' is required";

/// `Item.text` is `str | None` in the worker contract; any other type would
/// only fail inside the adapter.
fn validate_item_text(item: &rmpv::Value, path: &str) -> Result<(), String> {
    let Some(fields) = item.as_map() else {
        return Ok(());
    };
    // A MessagePack map may repeat a key, and the worker keeps the last value,
    // so every `text` entry is checked, not only the first.
    if fields
        .iter()
        .any(|(k, v)| rmpv_key_eq(k, "text") && !v.is_nil() && v.as_str().is_none())
    {
        return Err(format!("{path}.text must be a string or null"));
    }
    Ok(())
}

/// Validate caller types before a cold local route can acquire bridge authority.
/// Both wire formats converge here; media remains binary, never JSON-expanded.
fn validate_extract_item(item: &rmpv::Value, index: usize) -> Result<(), String> {
    let fields = item.as_map().expect("caller checked item map");
    for field in ["id", "text"] {
        if rmpv_map_get(fields, field).is_some_and(|v| !v.is_nil() && v.as_str().is_none()) {
            return Err(format!("items[{index}].{field} must be a string or null"));
        }
    }
    if rmpv_map_get(fields, "metadata").is_some_and(|v| !v.is_nil() && v.as_map().is_none()) {
        return Err(format!("items[{index}].metadata must be an object or null"));
    }
    if rmpv_map_get(fields, "metadata")
        .and_then(rmpv::Value::as_map)
        .is_some_and(|map| map.iter().any(|(key, _)| key.as_str().is_none()))
    {
        return Err(format!("items[{index}].metadata keys must be strings"));
    }
    for field in ["audio", "video", "document", "images"] {
        let Some(value) = rmpv_map_get(fields, field).filter(|v| !v.is_nil()) else {
            continue;
        };
        let media = if field == "images" {
            value
                .as_array()
                .ok_or_else(|| format!("items[{index}].images must be an array"))?
                .iter()
                .collect::<Vec<_>>()
        } else {
            vec![value]
        };
        for value in media {
            let map = value
                .as_map()
                .ok_or_else(|| format!("items[{index}].{field} must contain media objects"))?;
            if !matches!(rmpv_map_get(map, "data"), Some(rmpv::Value::Binary(_))) {
                return Err(format!("items[{index}].{field}.data must be binary media"));
            }
            if rmpv_map_get(map, "format").is_some_and(|v| !v.is_nil() && v.as_str().is_none()) {
                return Err(format!(
                    "items[{index}].{field}.format must be a string or null"
                ));
            }
            if field == "audio"
                && (map.iter().any(|(key, _)| {
                    !matches!(rmpv_key_str(key), Some("data" | "format" | "sample_rate"))
                }) || rmpv_map_get(map, "sample_rate")
                    .is_some_and(|v| !v.is_nil() && !v.as_i64().is_some_and(|rate| rate > 0)))
            {
                return Err(format!("items[{index}].audio has invalid fields"));
            }
        }
    }
    Ok(())
}

fn validate_extract_params(params: Option<&rmpv::Value>) -> Result<(), String> {
    let Some(params) = params.filter(|v| !v.is_nil()) else {
        return Ok(());
    };
    let fields = params.as_map().ok_or("params must be an object or null")?;
    if rmpv_map_get(fields, "instruction").is_some_and(|v| !v.is_nil() && v.as_str().is_none()) {
        return Err("params.instruction must be a string or null".into());
    }
    if let Some(labels) = rmpv_map_get(fields, "labels").filter(|v| !v.is_nil()) {
        if !labels
            .as_array()
            .is_some_and(|labels| labels.iter().all(|v| v.as_str().is_some()))
        {
            return Err("params.labels must be an array of strings or null".into());
        }
    }
    for field in ["options", "output_schema"] {
        if rmpv_map_get(fields, field).is_some_and(|v| !v.is_nil() && v.as_map().is_none()) {
            return Err(format!("params.{field} must be an object or null"));
        }
    }
    if let Some(schema) = rmpv_map_get(fields, "output_schema").filter(|v| !v.is_nil()) {
        // Mirror sie_server.core.extract_cost without recursive traversal.
        let mut stack = vec![(schema, 1usize)];
        let mut values = 0usize;
        while let Some((value, depth)) = stack.pop() {
            values += 1;
            if values > 100_000 {
                return Err("params.output_schema exceeds 100000 values".into());
            }
            match value {
                rmpv::Value::Map(fields) => {
                    if depth > 128 {
                        return Err("params.output_schema exceeds 128 container levels".into());
                    }
                    stack.extend(fields.iter().map(|(_, value)| (value, depth + 1)));
                }
                rmpv::Value::Array(items) => {
                    if depth > 128 {
                        return Err("params.output_schema exceeds 128 container levels".into());
                    }
                    stack.extend(items.iter().map(|value| (value, depth + 1)));
                }
                _ => {}
            }
        }
    }
    if let Some(options) = rmpv_map_get(fields, "options").and_then(rmpv::Value::as_map) {
        if rmpv_map_get(options, "instruction").is_some_and(|v| !v.is_nil() && v.as_str().is_none())
        {
            return Err("params.options.instruction must be a string or null".into());
        }
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn parse_queue_request_json(
    body: &[u8],
    endpoint: &str,
) -> Result<(Vec<rmpv::Value>, publisher::WorkParams), QueueParseError> {
    let mut parsed: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| QueueParseError::Generic(format!("json decode: {}", e)))?;

    if !parsed.is_object() {
        return Err(QueueParseError::Generic(
            "Request body must be a JSON object".to_string(),
        ));
    }

    let params = work_params_from_json(&parsed, endpoint)?;

    // Generate requests have no ``items`` array — the prompt and sampling
    // params travel under ``WorkParams.generate`` instead.
    if endpoint == "generate" {
        return Ok((Vec::new(), params));
    }

    let items_json = if let Some(map) = parsed.as_object_mut() {
        if endpoint == "score" {
            match map.remove("items") {
                Some(serde_json::Value::Array(arr)) => arr,
                Some(_) => return Err("'items' must be an array".to_string().into()),
                None => Vec::new(),
            }
        } else if let Some(value) = map.remove("items") {
            match value {
                serde_json::Value::Array(arr) => arr,
                _ => return Err("'items' must be an array".to_string().into()),
            }
        } else if let Some(val) = map.remove("input") {
            match val {
                serde_json::Value::Array(arr) => arr,
                other => vec![other],
            }
        } else if let Some(value) = map.remove("inputs") {
            match value {
                serde_json::Value::Array(arr) => arr,
                _ => return Err("'inputs' must be an array".to_string().into()),
            }
        } else if map
            .keys()
            .any(|key| key == ITEM_TEXT_ALIAS || ITEM_CONTENT_FIELDS.contains(&key.as_str()))
        {
            vec![parsed]
        } else {
            return Err(MISSING_ITEMS_MESSAGE.to_string().into());
        }
    } else {
        vec![parsed]
    };

    let items = items_json
        .into_iter()
        .map(json_item_to_rmpv)
        .collect::<Result<Vec<_>, _>>()?;
    Ok((items, params))
}

#[allow(clippy::result_large_err)]
fn parse_queue_request_msgpack(
    body: &[u8],
    endpoint: &str,
) -> Result<(Vec<rmpv::Value>, publisher::WorkParams), QueueParseError> {
    let parsed: rmpv::Value = rmp_serde::from_slice(body)
        .map_err(|e| QueueParseError::Generic(format!("msgpack decode: {}", e)))?;

    // Parity with `parse_queue_request_json`: top-level must be a
    // map. The JSON path rejects scalars/arrays with 400 before we
    // ever reach a fallback, so reject the same shapes on the
    // msgpack path instead of silently turning e.g. a top-level
    // array into `items = vec![<array>]`, which would only fail
    // later in worker-specific ways.
    let mut map = match parsed {
        rmpv::Value::Map(m) => m,
        _ => {
            return Err(QueueParseError::Generic(
                "Request body must be a msgpack map".to_string(),
            ));
        }
    };

    let params = work_params_from_rmpv(&map, endpoint)?;

    if endpoint == "generate" {
        return Ok((Vec::new(), params));
    }

    let items: Vec<rmpv::Value> = if endpoint == "score" {
        match rmpv_map_remove(&mut map, "items") {
            Some(rmpv::Value::Array(arr)) => arr,
            Some(_) => return Err("'items' must be an array".to_string().into()),
            None => Vec::new(),
        }
    } else if let Some(value) = rmpv_map_remove(&mut map, "items") {
        match value {
            rmpv::Value::Array(arr) => arr,
            _ => return Err("'items' must be an array".to_string().into()),
        }
    } else if let Some(val) = rmpv_map_remove(&mut map, "input") {
        match val {
            rmpv::Value::Array(arr) => arr,
            other => vec![other],
        }
    } else if let Some(value) = rmpv_map_remove(&mut map, "inputs") {
        match value {
            rmpv::Value::Array(arr) => arr,
            _ => return Err("'inputs' must be an array".to_string().into()),
        }
    } else if !map.iter().any(|(key, _)| {
        rmpv_key_eq(key, ITEM_TEXT_ALIAS)
            || ITEM_CONTENT_FIELDS
                .iter()
                .any(|field| rmpv_key_eq(key, field))
    }) {
        return Err(MISSING_ITEMS_MESSAGE.to_string().into());
    } else {
        // No recognised items key — treat the remaining map as a
        // single item. Rebuild the map value (the original was
        // consumed above — `work_params_from_rmpv` only borrowed it
        // but the items-lookup calls used `rmpv_map_remove`, which
        // mutates; fields that the params extractor cares about are
        // still present because the remove helpers only strip the
        // items-related keys).
        vec![rmpv::Value::Map(map)]
    };

    Ok((items, params))
}

/// Remove the first entry whose key (string or binary UTF-8) matches
/// `key`, returning its value. Lookup is O(n) but n is the number of
/// top-level request fields (≤ ~10), so the cost is negligible and we
/// avoid allocating an intermediate map.
fn rmpv_map_remove(map: &mut Vec<(rmpv::Value, rmpv::Value)>, key: &str) -> Option<rmpv::Value> {
    let pos = map.iter().position(|(k, _)| rmpv_key_eq(k, key))?;
    Some(map.swap_remove(pos).1)
}

fn rmpv_map_get<'a>(map: &'a [(rmpv::Value, rmpv::Value)], key: &str) -> Option<&'a rmpv::Value> {
    map.iter()
        .find(|(k, _)| rmpv_key_eq(k, key))
        .map(|(_, v)| v)
}

fn rmpv_key_eq(key: &rmpv::Value, expected: &str) -> bool {
    match key {
        rmpv::Value::String(s) => s.as_str() == Some(expected),
        // Python msgpack without strict_map_key=True emits bin keys.
        rmpv::Value::Binary(b) => std::str::from_utf8(b).ok() == Some(expected),
        _ => false,
    }
}

fn rmpv_as_str(value: &rmpv::Value) -> Option<&str> {
    match value {
        rmpv::Value::String(s) => s.as_str(),
        _ => None,
    }
}

fn rmpv_as_bool(value: &rmpv::Value) -> Option<bool> {
    match value {
        rmpv::Value::Boolean(b) => Some(*b),
        _ => None,
    }
}

fn rmpv_as_array(value: &rmpv::Value) -> Option<&[rmpv::Value]> {
    match value {
        rmpv::Value::Array(a) => Some(a),
        _ => None,
    }
}

fn score_grammar_error(field: &str, expected: &str) -> String {
    format!("'{field}' must be {expected}")
}

fn validate_score_rmpv_map_keys(
    entries: &[(rmpv::Value, rmpv::Value)],
    path: &str,
) -> Result<(), String> {
    let mut seen = std::collections::HashSet::with_capacity(entries.len());
    for (key, _) in entries {
        let rmpv::Value::String(key) = key else {
            return Err(if path.is_empty() {
                "score request field names must be MessagePack strings".to_string()
            } else {
                format!("'{path}' field names must be MessagePack strings")
            });
        };
        let Some(key) = key.as_str() else {
            return Err(if path.is_empty() {
                "score request field names must be valid UTF-8 MessagePack strings".to_string()
            } else {
                format!("'{path}' field names must be valid UTF-8 MessagePack strings")
            });
        };
        if !seen.insert(key) {
            let field = if path.is_empty() {
                key.to_string()
            } else {
                format!("{path}.{key}")
            };
            return Err(format!("duplicate score request field '{field}'"));
        }
    }
    Ok(())
}

fn validate_generate_rmpv_map_keys(
    entries: &[(rmpv::Value, rmpv::Value)],
    path: &str,
) -> Result<(), (String, String)> {
    let mut seen = std::collections::HashSet::with_capacity(entries.len());
    for (key, _) in entries {
        let rmpv::Value::String(key) = key else {
            let label = if path.is_empty() { "request" } else { path };
            return Err((
                format!("'{label}' field names must be MessagePack strings"),
                label.to_string(),
            ));
        };
        let Some(key) = key.as_str() else {
            let label = if path.is_empty() { "request" } else { path };
            return Err((
                format!("'{label}' field names must be valid UTF-8 MessagePack strings"),
                label.to_string(),
            ));
        };
        if !seen.insert(key) {
            let field = if path.is_empty() {
                key.to_string()
            } else {
                format!("{path}.{key}")
            };
            return Err((format!("duplicate generate request field '{field}'"), field));
        }
    }
    Ok(())
}

fn validate_generate_rmpv_json_value(
    value: &rmpv::Value,
    path: &str,
) -> Result<(), (String, String)> {
    match value {
        rmpv::Value::Map(entries) => {
            validate_generate_rmpv_map_keys(entries, path)?;
            for (key, value) in entries {
                let rmpv::Value::String(key) = key else {
                    unreachable!("map keys were validated above")
                };
                let key = key.as_str().expect("map key UTF-8 was validated above");
                let child_path = if path.is_empty() {
                    key.to_string()
                } else {
                    format!("{path}.{key}")
                };
                validate_generate_rmpv_json_value(value, &child_path)?;
            }
            Ok(())
        }
        rmpv::Value::Array(values) => {
            for (index, value) in values.iter().enumerate() {
                validate_generate_rmpv_json_value(value, &format!("{path}[{index}]"))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn validate_score_grammar_json(parsed: &Value) -> Result<(), String> {
    if let Some(instruction) = parsed.get("instruction") {
        if !instruction.is_null() && !instruction.is_string() {
            return Err(score_grammar_error("instruction", "a string or null"));
        }
    }

    match parsed.get("options") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Object(options)) => {
            if let Some(instruction) = options.get("instruction") {
                if !instruction.is_null() && !instruction.is_string() {
                    return Err(score_grammar_error(
                        "options.instruction",
                        "a string or null",
                    ));
                }
            }
            Ok(())
        }
        Some(_) => Err(score_grammar_error("options", "an object or null")),
    }
}

fn validate_score_grammar_rmpv(parsed: &[(rmpv::Value, rmpv::Value)]) -> Result<(), String> {
    validate_score_rmpv_map_keys(parsed, "")?;
    if let Some(instruction) = rmpv_map_get(parsed, "instruction") {
        if !matches!(instruction, rmpv::Value::Nil) && rmpv_as_str(instruction).is_none() {
            return Err(score_grammar_error("instruction", "a string or null"));
        }
    }

    match rmpv_map_get(parsed, "options") {
        None | Some(rmpv::Value::Nil) => Ok(()),
        Some(rmpv::Value::Map(options)) => {
            validate_score_rmpv_map_keys(options, "options")?;
            if let Some(instruction) = rmpv_map_get(options, "instruction") {
                if !matches!(instruction, rmpv::Value::Nil) && rmpv_as_str(instruction).is_none() {
                    return Err(score_grammar_error(
                        "options.instruction",
                        "a string or null",
                    ));
                }
            }
            Ok(())
        }
        Some(_) => Err(score_grammar_error("options", "an object or null")),
    }
}

fn rmpv_string_array(value: &rmpv::Value) -> Option<Vec<String>> {
    rmpv_as_array(value).map(|arr| {
        arr.iter()
            .filter_map(|v| rmpv_as_str(v).map(String::from))
            .collect()
    })
}

/// Parse an OpenAI ``stop`` field from a JSON value: a string (→ a
/// single-element vec) OR an array of strings. A non-string scalar or a
/// non-string array entry is rejected with the same OpenAI-shaped 400 the
/// chat path uses. ``None`` / JSON ``null`` → ``Ok(None)`` (worker
/// default). An empty array → ``Ok(None)`` (nothing to stop on),
/// matching the chat path. Shared by the ``/v1/generate`` JSON parser and
/// reused for the msgpack parser via a small rmpv→json bridge.
#[allow(clippy::result_large_err)]
fn parse_json_stop(value: Option<&serde_json::Value>) -> Result<Option<Vec<String>>, Response> {
    let invalid = || -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                "'stop' must be a string or array of strings",
                oai_type::INVALID_REQUEST,
                Some("stop"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response()
    };
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => {
            if let Some(s) = v.as_str() {
                Ok(Some(vec![s.to_string()]))
            } else if let Some(arr) = v.as_array() {
                let mut out: Vec<String> = Vec::with_capacity(arr.len());
                for entry in arr {
                    let Some(s) = entry.as_str() else {
                        return Err(invalid());
                    };
                    out.push(s.to_string());
                }
                if out.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(out))
                }
            } else {
                Err(invalid())
            }
        }
    }
}

/// Convert a small config-style `rmpv::Value` back to
/// `serde_json::Value` for the `options` / `output_schema` fields.
/// These are always tiny (a handful of flags/strings) and never
/// carry binary, so the conversion cost is negligible — and keeping
/// the `WorkParams` type stable here avoids a cascade of changes
/// into rest of the gateway that only cares about their structural
/// shape.
fn rmpv_to_json_owned(value: &rmpv::Value) -> serde_json::Value {
    rmpv_to_json(value.clone())
}

/// Carry the typed encode ``params.output_dtype`` through the queue's existing
/// runtime-options field. Queue workers already resolve
/// ``request options > profile runtime > default`` from this object, so
/// overlaying the typed parameter here preserves the HTTP encode contract:
/// ``params.output_dtype > options.output_dtype > profile > default``.
///
/// A non-object ``options`` value is already outside the typed request
/// contract. Preserve it so this compatibility bridge does not silently turn
/// a malformed request into a different valid one; the existing worker-side
/// validation remains authoritative for that case.
fn encode_options_with_output_dtype(
    options: Option<Value>,
    output_dtype: Option<Value>,
) -> Option<Value> {
    let Some(output_dtype) = output_dtype.filter(|value| !value.is_null()) else {
        return options;
    };

    match options {
        Some(Value::Object(mut options)) => {
            options.insert("output_dtype".to_string(), output_dtype);
            Some(Value::Object(options))
        }
        None | Some(Value::Null) => {
            let mut options = Map::new();
            options.insert("output_dtype".to_string(), output_dtype);
            Some(Value::Object(options))
        }
        malformed => malformed,
    }
}

/// Resolve the score instruction once at queue ingress so every worker engine
/// consumes the same canonical field. A present top-level string wins even
/// when it is empty; an absent or null top-level field promotes
/// `options.instruction` to match the typed Python API.
fn score_instruction_from_json(parsed: &Value) -> Option<String> {
    match parsed.get("instruction") {
        Some(Value::Null) | None => parsed
            .get("options")
            .and_then(|options| options.get("instruction"))
            .and_then(Value::as_str)
            .map(String::from),
        Some(instruction) => instruction.as_str().map(String::from),
    }
}

/// Msgpack twin of [`score_instruction_from_json`].
fn score_instruction_from_rmpv(parsed: &[(rmpv::Value, rmpv::Value)]) -> Option<String> {
    match rmpv_map_get(parsed, "instruction") {
        Some(rmpv::Value::Nil) | None => rmpv_map_get(parsed, "options")
            .and_then(|options| match options {
                rmpv::Value::Map(options) => rmpv_map_get(options, "instruction"),
                _ => None,
            })
            .and_then(rmpv_as_str)
            .map(String::from),
        Some(instruction) => rmpv_as_str(instruction).map(String::from),
    }
}

/// Build the per-request :class:`WorkParams` from a JSON body.
///
/// Score grammar violations use the generic parse-error path, which the
/// caller maps to a 400 before dispatch. Generate grammar violations carry
/// an already-shaped OpenAI 400 response through ``PreBuilt``. Other generate
/// parse misses still flow through ``Ok(WorkParams)`` with
/// ``params.generate == None`` for existing downstream validation.
#[allow(clippy::result_large_err)]
fn work_params_from_json(
    parsed: &serde_json::Value,
    endpoint: &str,
) -> Result<publisher::WorkParams, QueueParseError> {
    if endpoint == "score" {
        validate_score_grammar_json(parsed)?;
        super::lora::validate_options(parsed.get("options"))?;
        return Ok(publisher::WorkParams {
            require_execution_authority_v1: false,
            output_types: None,
            instruction: score_instruction_from_json(parsed),
            is_query: false,
            options: parsed.get("options").cloned(),
            labels: None,
            output_schema: None,
            query_item: Some(
                parsed
                    .get("query")
                    .cloned()
                    .map(json_item_to_rmpv)
                    .transpose()?
                    .unwrap_or_else(|| rmpv::Value::Map(Vec::new())),
            ),
            generate: None,
            routing_key: None,
            prompt_cache_key: None,
            fallback_reason: None,
            numerical_admission_sha256: None,
        });
    }

    if endpoint == "generate" {
        return Ok(publisher::WorkParams {
            require_execution_authority_v1: false,
            options: parse_generate_options_field(parsed.get("options"))
                .map_err(QueueParseError::PreBuilt)?,
            generate: generate_params_from_json(parsed).map_err(QueueParseError::PreBuilt)?,
            ..Default::default()
        });
    }

    let nested_params = parsed.get("params");
    if endpoint == "extract" {
        validate_extract_params(nested_params.cloned().map(json_to_rmpv).as_ref())?;
    }
    let field = |key: &str| nested_params.and_then(|params| params.get(key));
    super::lora::validate_options(field("options"))?;
    let options = if endpoint == "encode" {
        encode_options_with_output_dtype(field("options").cloned(), field("output_dtype").cloned())
    } else {
        field("options").cloned()
    };

    Ok(publisher::WorkParams {
        require_execution_authority_v1: false,
        output_types: field("output_types").and_then(|v| v.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        }),
        instruction: field("instruction")
            .and_then(|v| v.as_str())
            .map(String::from),
        is_query: field("is_query")
            .and_then(|v| v.as_bool())
            .or_else(|| {
                options
                    .as_ref()
                    .and_then(|value| value.get("is_query"))
                    .and_then(|v| v.as_bool())
            })
            .unwrap_or(false),
        options,
        labels: field("labels").and_then(|v| v.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        }),
        output_schema: field("output_schema").cloned(),
        query_item: None,
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    })
}

/// Maximum number of entries in a ``logit_bias`` map. Mirrors the cap
/// enforced inline by :func:`chat_params_from_json` so the two routes
/// share an identical DoS-prevention budget.
const MAX_LOGIT_BIAS_KEYS_GENERATE: usize = 1024;

/// Shared OpenAI-shaped 400 builder for the pure-function sampler
/// helpers below. Returns a fully-rendered ``Response`` so callers can
/// short-circuit with ``?``.
fn sampler_bad_request(message: String, param: &str, code: &'static str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json_openai_error(
            message,
            oai_type::INVALID_REQUEST,
            Some(param),
            code,
        )),
    )
        .into_response()
}

/// Parse OpenAI ``seed`` as a signed 64-bit per-request sampling seed.
/// ``null`` / absent → ``Ok(None)``. Values outside the signed 64-bit range
/// and non-integers reject with 400 ``invalid_request``.
///
/// Shared by every generation route so validation and wire semantics cannot
/// drift between the OpenAI-compatible and SIE-native surfaces.
#[allow(clippy::result_large_err)]
fn parse_seed_field(value: Option<&serde_json::Value>) -> Result<Option<i64>, Response> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => v.as_i64().map(Some).ok_or_else(|| {
            sampler_bad_request(
                "'seed' must be a signed 64-bit integer".to_string(),
                "seed",
                oai_code::INVALID_REQUEST,
            )
        }),
    }
}

/// Msgpack twin of [`parse_seed_field`]. Parse the native value directly so
/// non-JSON msgpack scalars (notably NaN / infinity and unsigned integers
/// above ``i64::MAX``) cannot be collapsed to ``null`` by the JSON bridge.
#[allow(clippy::result_large_err)]
fn parse_rmpv_seed_field(value: Option<&rmpv::Value>) -> Result<Option<i64>, Response> {
    match value {
        None | Some(rmpv::Value::Nil) => Ok(None),
        Some(rmpv::Value::Integer(value)) => value.as_i64().map(Some).ok_or_else(|| {
            sampler_bad_request(
                "'seed' must be a signed 64-bit integer".to_string(),
                "seed",
                oai_code::INVALID_REQUEST,
            )
        }),
        Some(_) => Err(sampler_bad_request(
            "'seed' must be a signed 64-bit integer".to_string(),
            "seed",
            oai_code::INVALID_REQUEST,
        )),
    }
}

/// Parse OpenAI ``logprobs``: a boolean opting into per-token log-
/// probabilities. ``null`` / absent → ``Ok(None)``. Anything else
/// (including strings like ``"true"``) → 400 ``invalid_request``.
#[allow(clippy::result_large_err)]
fn parse_logprobs_field(value: Option<&serde_json::Value>) -> Result<Option<bool>, Response> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(sampler_bad_request(
            "'logprobs' must be a boolean".to_string(),
            "logprobs",
            oai_code::INVALID_REQUEST,
        )),
    }
}

/// Parse OpenAI ``top_logprobs``: number of alternates per position.
/// Range ``[0, 20]`` per OpenAI spec. Non-integer / out-of-range → 400.
#[allow(clippy::result_large_err)]
fn parse_top_logprobs_field(value: Option<&serde_json::Value>) -> Result<Option<u32>, Response> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => match v.as_u64() {
            Some(n) if n <= 20 => Ok(Some(n as u32)),
            _ => Err(sampler_bad_request(
                "'top_logprobs' must be an integer in [0, 20]".to_string(),
                "top_logprobs",
                oai_code::INVALID_REQUEST,
            )),
        },
    }
}

/// Cross-field rule: ``top_logprobs > 0`` requires ``logprobs: true``.
/// OpenAI rejects this combination (``logprobs: false`` with non-zero
/// ``top_logprobs``) so we mirror the same 400. Callers pass the
/// already-parsed values so this stays a pure function.
#[allow(clippy::result_large_err)]
fn check_logprobs_consistency(
    logprobs: Option<bool>,
    top_logprobs: Option<u32>,
) -> Result<(), Response> {
    if matches!(top_logprobs, Some(n) if n > 0) && !matches!(logprobs, Some(true)) {
        return Err(sampler_bad_request(
            "'top_logprobs' requires 'logprobs: true'".to_string(),
            "top_logprobs",
            oai_code::INVALID_REQUEST,
        ));
    }
    Ok(())
}

/// Parse OpenAI ``logit_bias``: ``{token_id: bias_float}`` map. Gateway
/// caps the map size (DoS) and per-value range (sampler safety).
///
/// Mirrors :func:`chat_params_from_json`'s inline parser (line ~2940) —
/// same caps, same error envelopes. An empty map collapses to
/// ``Ok(None)`` matching the chat path's behaviour.
#[allow(clippy::result_large_err)]
fn parse_logit_bias_field(
    value: Option<&serde_json::Value>,
) -> Result<Option<std::collections::BTreeMap<String, f64>>, Response> {
    let Some(v) = value else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let Some(map) = v.as_object() else {
        return Err(sampler_bad_request(
            "'logit_bias' must be an object".to_string(),
            "logit_bias",
            oai_code::INVALID_REQUEST,
        ));
    };
    if map.len() > MAX_LOGIT_BIAS_KEYS_GENERATE {
        return Err(sampler_bad_request(
            format!("'logit_bias' has too many entries (max {MAX_LOGIT_BIAS_KEYS_GENERATE})"),
            "logit_bias",
            oai_code::INVALID_REQUEST,
        ));
    }
    let mut out = std::collections::BTreeMap::new();
    for (k, val) in map.iter() {
        if k.parse::<i64>().is_err() {
            return Err(sampler_bad_request(
                format!("'logit_bias' keys must be token-id integers as strings (got {k:?})"),
                "logit_bias",
                oai_code::INVALID_REQUEST,
            ));
        }
        let f = val.as_f64().filter(|f| f.is_finite());
        let Some(f) = f else {
            return Err(sampler_bad_request(
                "'logit_bias' values must be finite numbers".to_string(),
                "logit_bias",
                oai_code::INVALID_REQUEST,
            ));
        };
        if !(-100.0..=100.0).contains(&f) {
            return Err(sampler_bad_request(
                "'logit_bias' values must be in [-100.0, 100.0]".to_string(),
                "logit_bias",
                oai_code::INVALID_REQUEST,
            ));
        }
        out.insert(k.clone(), f);
    }
    if out.is_empty() {
        Ok(None)
    } else {
        Ok(Some(out))
    }
}

#[allow(clippy::result_large_err)]
fn parse_optional_string_field(
    value: Option<&serde_json::Value>,
    field: &'static str,
) -> Result<Option<String>, Response> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(sampler_bad_request(
            format!("'{field}' must be a string"),
            field,
            oai_code::INVALID_REQUEST,
        )),
    }
}

#[allow(clippy::result_large_err)]
fn validate_generate_options_map(
    options: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), Response> {
    const ACCEPTED: &[&str] = &[
        "default_sampling",
        "stop_tokens",
        "first_chunk_timeout_s",
        "inter_chunk_timeout_s",
        "overall_timeout_s",
    ];
    for key in options.keys() {
        if !ACCEPTED.contains(&key.as_str()) {
            let field = format!("options.{key}");
            return Err(sampler_bad_request(
                format!("'{field}' is not supported by this endpoint"),
                &field,
                oai_code::UNSUPPORTED_FIELD,
            ));
        }
    }

    if let Some(value) = options.get("default_sampling") {
        let sampling = match value {
            serde_json::Value::Object(sampling) => sampling,
            _ => {
                return Err(sampler_bad_request(
                    "'options.default_sampling' must be an object".to_string(),
                    "options.default_sampling",
                    oai_code::INVALID_REQUEST,
                ));
            }
        };
        const SAMPLERS: &[&str] = &[
            "temperature",
            "top_p",
            "presence_penalty",
            "top_k",
            "min_new_tokens",
        ];
        for (key, value) in sampling {
            let field = format!("options.default_sampling.{key}");
            if !SAMPLERS.contains(&key.as_str()) {
                return Err(sampler_bad_request(
                    format!("'{field}' is not supported"),
                    &field,
                    oai_code::UNSUPPORTED_FIELD,
                ));
            }
            let valid = match key.as_str() {
                "temperature" => value
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && value >= 0.0),
                "top_p" => value
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && value > 0.0 && value <= 1.0),
                "presence_penalty" => value
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && (-2.0..=2.0).contains(&value)),
                "top_k" => value.as_u64().is_some_and(|value| value >= 1),
                "min_new_tokens" => value.as_u64().is_some(),
                _ => unreachable!("sampling key was checked above"),
            };
            if !valid {
                return Err(sampler_bad_request(
                    format!("'{field}' has an invalid value"),
                    &field,
                    oai_code::INVALID_REQUEST,
                ));
            }
        }
    }

    if let Some(value) = options.get("stop_tokens") {
        let valid = value.as_array().is_some_and(|values| {
            values
                .iter()
                .all(|value| value.as_str().is_some_and(|value| !value.is_empty()))
        });
        if !valid {
            return Err(sampler_bad_request(
                "'options.stop_tokens' must be an array of non-empty strings".to_string(),
                "options.stop_tokens",
                oai_code::INVALID_REQUEST,
            ));
        }
    }

    for key in [
        "first_chunk_timeout_s",
        "inter_chunk_timeout_s",
        "overall_timeout_s",
    ] {
        if let Some(value) = options.get(key) {
            let field = format!("options.{key}");
            let Some(seconds) = value
                .as_f64()
                .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            else {
                return Err(sampler_bad_request(
                    format!("'{field}' must be a positive number"),
                    &field,
                    oai_code::INVALID_REQUEST,
                ));
            };
            if Duration::try_from_secs_f64(seconds).is_err() {
                return Err(sampler_bad_request(
                    format!("'{field}' must be less than 2^64 seconds"),
                    &field,
                    oai_code::INVALID_REQUEST,
                ));
            }
        }
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn parse_generate_options_field(
    value: Option<&serde_json::Value>,
) -> Result<Option<serde_json::Value>, Response> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(options) = value.as_object() else {
        return Err(sampler_bad_request(
            "'options' must be an object".to_string(),
            "options",
            oai_code::INVALID_REQUEST,
        ));
    };

    let mut options = options.clone();
    match options.remove("profile") {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::String(profile)) if profile == "default" => {}
        Some(serde_json::Value::String(profile)) => {
            return Err(sampler_bad_request(
                format!(
                    "non-default options.profile '{profile}' cannot select a routed model variant; use the 'model:profile' identity"
                ),
                "options.profile",
                oai_code::INVALID_REQUEST,
            ));
        }
        Some(_) => {
            return Err(sampler_bad_request(
                "'options.profile' must be a string".to_string(),
                "options.profile",
                oai_code::INVALID_REQUEST,
            ));
        }
    }
    validate_generate_options_map(&options)?;
    Ok(Some(serde_json::Value::Object(options)))
}

/// Parse SIE-extension ``lora_adapter``: optional served-name. The
/// gateway only enforces "non-empty string" here; cross-checking
/// against the model's advertised adapters happens after model
/// resolution in :func:`queue_mode_proxy` (mirrors chat's gate at
/// line ~4110).
#[allow(clippy::result_large_err)]
fn parse_lora_adapter_field(value: Option<&serde_json::Value>) -> Result<Option<String>, Response> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) if !s.is_empty() => Ok(Some(s.clone())),
        Some(_) => Err(sampler_bad_request(
            "'lora_adapter' must be a non-empty string".to_string(),
            "lora_adapter",
            oai_code::INVALID_REQUEST,
        )),
    }
}

/// Accept-list of top-level keys recognised on ``/v1/generate``. Any
/// key outside this set surfaces as ``400 unsupported_field`` per A's
/// strict allow-list discipline (M8) — the same pattern as chat's
/// ``ACCEPTED`` block at line ~3170.
///
/// Native generate intentionally remains single-candidate. Compatibility
/// fields whose output cannot be represented by the native response
/// (``n`` / ``best_of`` / ``stream_options``) stay on the OpenAI adapters.
const GENERATE_ACCEPTED_FIELDS: &[&str] = &[
    "prompt",
    "images",
    "max_new_tokens",
    "temperature",
    "top_p",
    "stop",
    "frequency_penalty",
    "presence_penalty",
    "grammar",
    "routing_key",
    "prompt_cache_key",
    "safety_identifier",
    "seed",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "lora_adapter",
    "options",
    "stream",
];

/// Parse the SIE-native JSON image envelope used by ``/v1/generate``.
///
/// The gateway never fetches URLs. Each entry is an exact
/// ``{data: <standard-base64>, format?: <short token>}`` object and remains
/// base64 on the generate work wire so it can round-trip through the
/// sidecar's ``serde_json::Value`` representation.
#[allow(clippy::result_large_err)]
fn parse_native_generate_images(
    value: Option<&serde_json::Value>,
) -> Result<Option<Vec<publisher::ChatImage>>, Response> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(entries) = value.as_array() else {
        return Err(sampler_bad_request(
            "'images' must be a non-empty array".to_string(),
            "images",
            oai_code::INVALID_REQUEST,
        ));
    };
    if entries.is_empty() || entries.len() > MAX_GENERATE_IMAGES {
        return Err(sampler_bad_request(
            format!("'images' must contain between 1 and {MAX_GENERATE_IMAGES} entries"),
            "images",
            oai_code::INVALID_REQUEST,
        ));
    }
    let mut images = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let param = format!("images[{index}]");
        let Some(object) = entry.as_object() else {
            return Err(sampler_bad_request(
                format!("'{param}' must be an object"),
                &param,
                oai_code::INVALID_REQUEST,
            ));
        };
        if let Some(unknown) = object
            .keys()
            .find(|key| !matches!(key.as_str(), "data" | "format"))
        {
            let unknown_param = format!("{param}.{unknown}");
            return Err(sampler_bad_request(
                format!("'{unknown_param}' is not supported"),
                &unknown_param,
                oai_code::UNSUPPORTED_FIELD,
            ));
        }
        let data_param = format!("{param}.data");
        let Some(data) = object.get("data").and_then(serde_json::Value::as_str) else {
            return Err(sampler_bad_request(
                format!("'{data_param}' must be a non-empty base64 string"),
                &data_param,
                oai_code::INVALID_REQUEST,
            ));
        };
        if !native_generate_image_encoded_size_allowed(data.len()) {
            return Err(sampler_bad_request(
                format!(
                    "'{data_param}' must decode to between 1 byte and {MAX_GENERATE_IMAGE_BYTES} bytes"
                ),
                &data_param,
                oai_code::INVALID_REQUEST,
            ));
        }
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|_| {
                sampler_bad_request(
                    format!("'{data_param}' must be valid standard base64"),
                    &data_param,
                    oai_code::INVALID_REQUEST,
                )
            })?;
        if decoded.is_empty() || decoded.len() > MAX_GENERATE_IMAGE_BYTES {
            return Err(sampler_bad_request(
                format!(
                    "'{data_param}' must decode to between 1 byte and {MAX_GENERATE_IMAGE_BYTES} bytes"
                ),
                &data_param,
                oai_code::INVALID_REQUEST,
            ));
        }
        let format = match object.get("format") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(format))
                if !format.is_empty()
                    && format.len() <= 32
                    && format.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'+' | b'-')
                    }) =>
            {
                Some(format.to_ascii_lowercase())
            }
            Some(_) => {
                let format_param = format!("{param}.format");
                return Err(sampler_bad_request(
                    format!("'{format_param}' must be a short media-format token"),
                    &format_param,
                    oai_code::INVALID_REQUEST,
                ));
            }
        };
        images.push(publisher::ChatImage {
            data: data.to_string(),
            format,
        });
    }
    Ok(Some(images))
}

fn native_generate_image_encoded_size_allowed(length: usize) -> bool {
    (1..=MAX_GENERATE_IMAGE_BASE64_CHARS).contains(&length)
}

fn generate_params_have_images(params: &publisher::GenerateParams) -> bool {
    matches!(
        &params.input,
        publisher::GenerateInput::Messages { messages }
            if messages.iter().any(|message| {
                message.images.as_ref().is_some_and(|images| !images.is_empty())
            })
    )
}

fn native_generate_image_input_allowed(
    params: Option<&publisher::GenerateParams>,
    model_supports_vision_generation: bool,
) -> bool {
    !params.is_some_and(generate_params_have_images) || model_supports_vision_generation
}

/// Parse the walking-skeleton ``/v1/generate/{model}`` JSON body shape into a
/// :class:`GenerateParams`. Returns ``Ok(None)`` when required fields are
/// missing or malformed — the caller surfaces a generic 400 in that case.
/// Returns ``Err(Response)`` when grammar validation fails;
/// that response is the precise OpenAI envelope and is returned
/// verbatim.
///
/// Text-only requests preserve the ``Prompt`` arm. Native image requests and
/// chat requests assemble the existing ``Messages`` arm so both reach the
/// worker's model-native template renderer.
#[allow(clippy::result_large_err)]
fn generate_params_from_json(
    parsed: &serde_json::Value,
) -> Result<Option<publisher::GenerateParams>, Response> {
    let prompt = match parsed.get("prompt") {
        None | Some(serde_json::Value::Null) => return Ok(None),
        Some(serde_json::Value::String(prompt)) if !prompt.is_empty() => prompt.clone(),
        Some(serde_json::Value::String(_)) => return Ok(None),
        Some(_) => {
            return Err(sampler_bad_request(
                "'prompt' must be a string".to_string(),
                "prompt",
                oai_code::INVALID_REQUEST,
            ))
        }
    };
    let images = parse_native_generate_images(parsed.get("images"))?;
    // Granular `max_new_tokens` rejection so OpenAI-shaped error
    // envelopes carry the correct `param` field. Previously every
    // failure mode collapsed to `Ok(None)` and the caller emitted
    // `param: "prompt"` for all of them, which broke SDKs that branch
    // on `error.param`.
    let max_new_tokens = match parsed.get("max_new_tokens") {
        None | Some(serde_json::Value::Null) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'max_new_tokens' is required".to_string(),
                    oai_type::INVALID_REQUEST,
                    Some("max_new_tokens"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response())
        }
        Some(v) => match v.as_u64().and_then(|n| u32::try_from(n).ok()) {
            Some(n) => n,
            None => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        "'max_new_tokens' must be a positive integer fitting in u32".to_string(),
                        oai_type::INVALID_REQUEST,
                        Some("max_new_tokens"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response())
            }
        },
    };
    if max_new_tokens == 0 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                "'max_new_tokens' must be > 0".to_string(),
                oai_type::INVALID_REQUEST,
                Some("max_new_tokens"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response());
    }
    // Preserve absent-vs-explicit sampler semantics so profile defaults can
    // apply, while rejecting values that cannot execute faithfully.
    let temperature = match parsed.get("temperature") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && f >= 0.0 && f <= f32::MAX as f64 => Some(f as f32),
            _ => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        "'temperature' must be a finite number >= 0",
                        oai_type::INVALID_REQUEST,
                        Some("temperature"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response());
            }
        },
    };
    let top_p = match parsed.get("top_p") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && f > 0.0 && f <= 1.0 => Some(f as f32),
            _ => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        "'top_p' must be in (0, 1]",
                        oai_type::INVALID_REQUEST,
                        Some("top_p"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response());
            }
        },
    };
    // OpenAI accepts ``stop`` as a string OR an array of strings; a
    // non-string scalar / non-string array entry is a 400. The prior
    // code took ``as_array()`` only (silently dropping a string ``stop``)
    // and ``filter_map(as_str)`` (silently dropping non-string entries),
    // which both diverged from the chat path. Reuse the shared helper so
    // the two routes stay in lockstep.
    let stop = parse_json_stop(parsed.get("stop"))?;
    // SIE-native ``/v1/generate`` now advertises the same penalty
    // surface as the OpenAI chat path: range-validated in ``[-2.0,
    // 2.0]``, absent → worker sampler default. Out-of-range values
    // reject with the same 400 envelope shape so SDK error handling
    // stays uniform across both routes.
    #[allow(clippy::result_large_err)]
    fn parse_penalty(
        parsed: &serde_json::Value,
        field: &'static str,
    ) -> Result<Option<f64>, Response> {
        match parsed.get(field) {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(v) => match v.as_f64() {
                Some(f) if f.is_finite() && (-2.0..=2.0).contains(&f) => Ok(Some(f)),
                _ => Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        format!("'{field}' must be a number in [-2.0, 2.0]"),
                        oai_type::INVALID_REQUEST,
                        Some(field),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response()),
            },
        }
    }
    let frequency_penalty = parse_penalty(parsed, "frequency_penalty")?;
    let presence_penalty = parse_penalty(parsed, "presence_penalty")?;
    let grammar = match parsed.get("grammar") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match super::grammar::parse_grammar(v) {
            super::grammar::GrammarParseResult::Ok(g) => Some(g),
            super::grammar::GrammarParseResult::Err(resp) => return Err(resp),
        },
    };
    let routing_key = parse_optional_string_field(parsed.get("routing_key"), "routing_key")?
        .filter(|value| !value.is_empty());
    let prompt_cache_key =
        parse_optional_string_field(parsed.get("prompt_cache_key"), "prompt_cache_key")?
            .filter(|value| !value.is_empty());
    // Privacy contract: `safety_identifier` is parsed and
    // immediately discarded — never placed on the JetStream wire,
    // never logged with its raw value. The trace log records only
    // its presence so we can confirm at runtime that clients are
    // sending it without exposing the value itself.
    let safety_identifier =
        parse_optional_string_field(parsed.get("safety_identifier"), "safety_identifier")?;
    if safety_identifier.is_some() {
        tracing::trace!("safety_identifier acknowledged and dropped (JSON)");
    }

    parse_generate_options_field(parsed.get("options"))?;

    // Native generate keeps sampler controls that have faithful native
    // semantics. Multi-candidate / best-of controls remain compatibility-only
    // until the native response types can represent every candidate.
    let seed = parse_seed_field(parsed.get("seed"))?;
    let logit_bias = parse_logit_bias_field(parsed.get("logit_bias"))?;
    let lora_adapter = parse_lora_adapter_field(parsed.get("lora_adapter"))?;

    // ``stream`` parsing is duplicated with :func:`stream_flag_from_body`
    // (which the SSE branch in ``queue_mode_proxy`` consults). Parsing it
    // here also gates logprobs, whose native shape exists only on SSE.
    let stream = match parsed.get("stream") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(_) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'stream' must be a boolean".to_string(),
                    oai_type::INVALID_REQUEST,
                    Some("stream"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
    };
    // Strict accept-list. Anything outside the supported set
    // surfaces as ``400 unsupported_field`` (A's discipline) so SDK
    // typos / unknown future knobs fail fast instead of being
    // silently dropped. Tool-calling fields (``tools`` /
    // ``tool_choice`` / ``parallel_tool_calls``) stay chat-only and
    // are rejected here.
    if let Some(obj) = parsed.as_object() {
        for key in obj.keys() {
            if !GENERATE_ACCEPTED_FIELDS.contains(&key.as_str()) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        format!("'{key}' is not supported by this endpoint"),
                        oai_type::INVALID_REQUEST,
                        Some(key.as_str()),
                        oai_code::UNSUPPORTED_FIELD,
                    )),
                )
                    .into_response());
            }
        }
    }

    for field in ["logprobs", "top_logprobs"] {
        if !stream && parsed.get(field).is_some_and(|value| !value.is_null()) {
            return Err(sampler_bad_request(
                format!("'{field}' is supported only with 'stream: true' on the native endpoint"),
                field,
                oai_code::UNSUPPORTED_FIELD,
            ));
        }
    }
    let logprobs = parse_logprobs_field(parsed.get("logprobs"))?;
    let top_logprobs = parse_top_logprobs_field(parsed.get("top_logprobs"))?;
    check_logprobs_consistency(logprobs, top_logprobs)?;

    let input = match images {
        Some(images) => publisher::GenerateInput::Messages {
            messages: vec![publisher::ChatMessage {
                role: "user".to_string(),
                content: prompt,
                tool_calls: None,
                tool_call_id: None,
                images: Some(images),
                content_parts: None,
                videos: None,
            }],
        },
        None => publisher::GenerateInput::Prompt { prompt },
    };
    Ok(Some(publisher::GenerateParams {
        input,
        max_new_tokens,
        temperature,
        top_p,
        stop,
        frequency_penalty,
        presence_penalty,
        // top_k / repetition_penalty / min_tokens / chat_template_kwargs
        // are exposed only via the chat route today; SIE-native
        // /v1/generate stays a thin prompt wrapper and ignores them.
        top_k: None,
        repetition_penalty: None,
        min_tokens: None,
        chat_template_kwargs: None,
        grammar,
        // The native route is a thin wrapper over the caller's prompt: a
        // grammar constrains decoding but is not written into the prompt.
        schema_in_prompt: Some(false),
        routing_key,
        prompt_cache_key,
        // OpenAI tool-calling fields are exposed only via the chat
        // route — SIE-native /v1/generate stays a thin wrapper over
        // the raw prompt API.
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        seed,
        logit_bias,
        logprobs,
        top_logprobs,
        n: None,
        best_of: None,
        stream,
        lora_adapter,
        include_reasoning: None,
        reasoning_effort: None,
        native_prompt: Some(true),
    }))
}

#[allow(clippy::result_large_err)]
fn work_params_from_rmpv(
    parsed: &[(rmpv::Value, rmpv::Value)],
    endpoint: &str,
) -> Result<publisher::WorkParams, QueueParseError> {
    if endpoint == "score" {
        validate_score_grammar_rmpv(parsed)?;
        super::lora::validate_options_rmpv(rmpv_map_get(parsed, "options"))?;
        return Ok(publisher::WorkParams {
            require_execution_authority_v1: false,
            output_types: None,
            instruction: score_instruction_from_rmpv(parsed),
            is_query: false,
            options: rmpv_map_get(parsed, "options").map(rmpv_to_json_owned),
            labels: None,
            output_schema: None,
            query_item: Some(
                rmpv_map_get(parsed, "query")
                    .cloned()
                    .unwrap_or_else(|| rmpv::Value::Map(Vec::new())),
            ),
            generate: None,
            routing_key: None,
            prompt_cache_key: None,
            fallback_reason: None,
            numerical_admission_sha256: None,
        });
    }

    if endpoint == "generate" {
        return Ok(publisher::WorkParams {
            require_execution_authority_v1: false,
            options: parse_generate_options_field(
                rmpv_map_get(parsed, "options")
                    .map(rmpv_to_json_owned)
                    .as_ref(),
            )
            .map_err(QueueParseError::PreBuilt)?,
            generate: generate_params_from_rmpv(parsed).map_err(QueueParseError::PreBuilt)?,
            ..Default::default()
        });
    }

    // For `encode`/`extract`, match ``sie_server`` / msgspec: tuning fields live
    // only under the ``params`` object (no top-level merge).
    if endpoint == "extract" {
        validate_extract_params(rmpv_map_get(parsed, "params"))?;
    }
    let nested = rmpv_map_get(parsed, "params").and_then(|v| match v {
        rmpv::Value::Map(m) => Some(m.as_slice()),
        _ => None,
    });
    let field = |key: &str| -> Option<&rmpv::Value> { nested.and_then(|m| rmpv_map_get(m, key)) };
    let options_rmpv = field("options");
    super::lora::validate_options_rmpv(options_rmpv)?;
    let options = if endpoint == "encode" {
        encode_options_with_output_dtype(
            options_rmpv.map(rmpv_to_json_owned),
            field("output_dtype").map(rmpv_to_json_owned),
        )
    } else {
        options_rmpv.map(rmpv_to_json_owned)
    };
    let is_query = field("is_query")
        .and_then(rmpv_as_bool)
        .or_else(|| {
            options_rmpv
                .and_then(|v| match v {
                    rmpv::Value::Map(m) => rmpv_map_get(m, "is_query"),
                    _ => None,
                })
                .and_then(rmpv_as_bool)
        })
        .unwrap_or(false);

    Ok(publisher::WorkParams {
        require_execution_authority_v1: false,
        output_types: field("output_types").and_then(rmpv_string_array),
        instruction: field("instruction").and_then(rmpv_as_str).map(String::from),
        is_query,
        options,
        labels: field("labels").and_then(rmpv_string_array),
        output_schema: field("output_schema").map(rmpv_to_json_owned),
        query_item: None,
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    })
}

#[allow(clippy::result_large_err)]
fn generate_params_from_rmpv(
    parsed: &[(rmpv::Value, rmpv::Value)],
) -> Result<Option<publisher::GenerateParams>, Response> {
    let validation_response = |(message, parameter): (String, String)| {
        sampler_bad_request(message, &parameter, oai_code::INVALID_REQUEST)
    };
    validate_generate_rmpv_map_keys(parsed, "").map_err(validation_response)?;
    for (key, value) in parsed {
        let rmpv::Value::String(key) = key else {
            unreachable!("top-level generate map keys were validated above")
        };
        validate_generate_rmpv_json_value(
            value,
            key.as_str()
                .expect("top-level generate key UTF-8 was validated above"),
        )
        .map_err(validation_response)?;
    }

    let prompt = match rmpv_map_get(parsed, "prompt") {
        None | Some(rmpv::Value::Nil) => return Ok(None),
        Some(rmpv::Value::String(prompt)) if prompt.as_str().is_some_and(|p| !p.is_empty()) => {
            prompt.as_str().expect("checked above").to_string()
        }
        Some(rmpv::Value::String(_)) => return Ok(None),
        Some(_) => {
            return Err(sampler_bad_request(
                "'prompt' must be a string".to_string(),
                "prompt",
                oai_code::INVALID_REQUEST,
            ))
        }
    };
    let images = parse_native_generate_images(
        rmpv_map_get(parsed, "images")
            .map(rmpv_to_json_owned)
            .as_ref(),
    )?;
    // Mirror the JSON path's granular error attribution so SDKs that
    // branch on `error.param` see the same field name whether the
    // wire format is JSON or msgpack.
    let max_new_tokens = match rmpv_map_get(parsed, "max_new_tokens") {
        None | Some(rmpv::Value::Nil) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'max_new_tokens' is required".to_string(),
                    oai_type::INVALID_REQUEST,
                    Some("max_new_tokens"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response())
        }
        Some(v) => match v {
            rmpv::Value::Integer(i) => match i.as_u64().and_then(|n| u32::try_from(n).ok()) {
                Some(n) => n,
                None => {
                    return Err((
                        StatusCode::BAD_REQUEST,
                        Json(json_openai_error(
                            "'max_new_tokens' must be a positive integer fitting in u32"
                                .to_string(),
                            oai_type::INVALID_REQUEST,
                            Some("max_new_tokens"),
                            oai_code::INVALID_REQUEST,
                        )),
                    )
                        .into_response())
                }
            },
            _ => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json_openai_error(
                        "'max_new_tokens' must be an integer".to_string(),
                        oai_type::INVALID_REQUEST,
                        Some("max_new_tokens"),
                        oai_code::INVALID_REQUEST,
                    )),
                )
                    .into_response())
            }
        },
    };
    if max_new_tokens == 0 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                "'max_new_tokens' must be > 0".to_string(),
                oai_type::INVALID_REQUEST,
                Some("max_new_tokens"),
                oai_code::INVALID_REQUEST,
            )),
        )
            .into_response());
    }
    let parse_number = |field: &str| -> Result<Option<f64>, Response> {
        match rmpv_map_get(parsed, field) {
            None | Some(rmpv::Value::Nil) => Ok(None),
            Some(rmpv::Value::F32(value)) => Ok(Some(*value as f64)),
            Some(rmpv::Value::F64(value)) => Ok(Some(*value)),
            Some(rmpv::Value::Integer(value)) => value.as_f64().map(Some).ok_or_else(|| {
                sampler_bad_request(
                    format!("'{field}' must be a number"),
                    field,
                    oai_code::INVALID_REQUEST,
                )
            }),
            Some(_) => Err(sampler_bad_request(
                format!("'{field}' must be a number"),
                field,
                oai_code::INVALID_REQUEST,
            )),
        }
    };
    let temperature = match parse_number("temperature")? {
        None => None,
        Some(f) if f.is_finite() && f >= 0.0 && f <= f32::MAX as f64 => Some(f as f32),
        Some(_) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'temperature' must be a finite number >= 0",
                    oai_type::INVALID_REQUEST,
                    Some("temperature"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
    };
    let top_p = match parse_number("top_p")? {
        None => None,
        Some(f) if f.is_finite() && f > 0.0 && f <= 1.0 => Some(f as f32),
        Some(_) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'top_p' must be in (0, 1]",
                    oai_type::INVALID_REQUEST,
                    Some("top_p"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
    };
    // Accept ``stop`` as a string OR array of strings and reject a
    // non-string scalar / non-string array entry with the same 400 as
    // the chat + JSON paths. The prior ``rmpv_string_array`` accepted
    // arrays only (silently dropping a string ``stop``) and
    // ``filter_map``-ed non-string entries away silently. Bridge the
    // rmpv branch to ``serde_json`` once (``stop`` is tiny — a handful
    // of short strings — so the conversion cost is negligible) and reuse
    // the shared ``parse_json_stop`` so all three routes stay in
    // lockstep.
    let stop = match rmpv_map_get(parsed, "stop") {
        None | Some(rmpv::Value::Nil) => None,
        Some(v) => parse_json_stop(Some(&rmpv_to_json_owned(v)))?,
    };
    // Penalty parsing mirrors the JSON twin: validate in
    // ``[-2.0, 2.0]``, absent / nil → ``None`` (worker default). Out-
    // of-range surfaces the same 400 envelope as the JSON path.
    #[allow(clippy::result_large_err)]
    fn rmpv_parse_penalty(
        parsed: &[(rmpv::Value, rmpv::Value)],
        field: &'static str,
    ) -> Result<Option<f64>, Response> {
        let val = match rmpv_map_get(parsed, field) {
            None | Some(rmpv::Value::Nil) => return Ok(None),
            Some(v) => v,
        };
        let f = match val {
            rmpv::Value::F32(f) => Some(*f as f64),
            rmpv::Value::F64(f) => Some(*f),
            rmpv::Value::Integer(i) => i.as_f64(),
            _ => None,
        };
        match f {
            Some(f) if f.is_finite() && (-2.0..=2.0).contains(&f) => Ok(Some(f)),
            _ => Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    format!("'{field}' must be a number in [-2.0, 2.0]"),
                    oai_type::INVALID_REQUEST,
                    Some(field),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response()),
        }
    }
    let frequency_penalty = rmpv_parse_penalty(parsed, "frequency_penalty")?;
    let presence_penalty = rmpv_parse_penalty(parsed, "presence_penalty")?;
    // Msgpack twin of the JSON ``grammar`` field. Convert
    // the rmpv branch to ``serde_json`` once so we can reuse the
    // gateway's shared :func:`grammar::parse_grammar` (which is
    // serde_json-shaped — JSON has no binary/ext types so the
    // conversion is lossless for grammar payloads).
    let grammar = match rmpv_map_get(parsed, "grammar") {
        None | Some(rmpv::Value::Nil) => None,
        Some(v) => {
            let as_json = rmpv_to_json_owned(v);
            match super::grammar::parse_grammar(&as_json) {
                super::grammar::GrammarParseResult::Ok(g) => Some(g),
                super::grammar::GrammarParseResult::Err(resp) => return Err(resp),
            }
        }
    };
    let bridge = |field: &str| rmpv_map_get(parsed, field).map(rmpv_to_json_owned);
    let routing_key = parse_optional_string_field(bridge("routing_key").as_ref(), "routing_key")?
        .filter(|value| !value.is_empty());
    let prompt_cache_key =
        parse_optional_string_field(bridge("prompt_cache_key").as_ref(), "prompt_cache_key")?
            .filter(|value| !value.is_empty());
    // See `generate_params_from_json` — same privacy contract for
    // msgpack ingress. We intentionally do **not** thread the field
    // into `WorkParams`/`WorkItem`.
    let safety_identifier =
        parse_optional_string_field(bridge("safety_identifier").as_ref(), "safety_identifier")?;
    if safety_identifier.is_some() {
        tracing::trace!("safety_identifier acknowledged and dropped (msgpack)");
    }

    parse_generate_options_field(bridge("options").as_ref())?;

    // Bridge each msgpack sampler field through to JSON once so
    // we can reuse the pure-function helpers shared with the JSON
    // parser (no per-format duplication of range / cross-field
    // checks). Each field is tiny (scalar / short map) so the
    // conversion cost is negligible.
    let seed = parse_rmpv_seed_field(rmpv_map_get(parsed, "seed"))?;
    let logit_bias = parse_logit_bias_field(bridge("logit_bias").as_ref())?;
    let lora_adapter = parse_lora_adapter_field(bridge("lora_adapter").as_ref())?;

    let stream = match rmpv_map_get(parsed, "stream") {
        None | Some(rmpv::Value::Nil) => false,
        Some(rmpv::Value::Boolean(b)) => *b,
        Some(_) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    "'stream' must be a boolean".to_string(),
                    oai_type::INVALID_REQUEST,
                    Some("stream"),
                    oai_code::INVALID_REQUEST,
                )),
            )
                .into_response());
        }
    };
    // Strict accept-list — map keys are already proven unique UTF-8 strings.
    for (k, _) in parsed.iter() {
        let rmpv::Value::String(key) = k else {
            unreachable!("generate map keys were validated above")
        };
        let key = key
            .as_str()
            .expect("generate map key UTF-8 was validated above");
        if !GENERATE_ACCEPTED_FIELDS.contains(&key) {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json_openai_error(
                    format!("'{key}' is not supported by this endpoint"),
                    oai_type::INVALID_REQUEST,
                    Some(key),
                    oai_code::UNSUPPORTED_FIELD,
                )),
            )
                .into_response());
        }
    }

    for field in ["logprobs", "top_logprobs"] {
        if !stream
            && rmpv_map_get(parsed, field).is_some_and(|value| !matches!(value, rmpv::Value::Nil))
        {
            return Err(sampler_bad_request(
                format!("'{field}' is supported only with 'stream: true' on the native endpoint"),
                field,
                oai_code::UNSUPPORTED_FIELD,
            ));
        }
    }
    let logprobs = parse_logprobs_field(bridge("logprobs").as_ref())?;
    let top_logprobs = parse_top_logprobs_field(bridge("top_logprobs").as_ref())?;
    check_logprobs_consistency(logprobs, top_logprobs)?;

    let input = match images {
        Some(images) => publisher::GenerateInput::Messages {
            messages: vec![publisher::ChatMessage {
                role: "user".to_string(),
                content: prompt,
                tool_calls: None,
                tool_call_id: None,
                images: Some(images),
                content_parts: None,
                videos: None,
            }],
        },
        None => publisher::GenerateInput::Prompt { prompt },
    };
    Ok(Some(publisher::GenerateParams {
        input,
        max_new_tokens,
        temperature,
        top_p,
        stop,
        frequency_penalty,
        presence_penalty,
        // top_k / repetition_penalty / min_tokens / chat_template_kwargs
        // are exposed only via the chat route today; SIE-native
        // /v1/generate stays a thin prompt wrapper and ignores them.
        top_k: None,
        repetition_penalty: None,
        min_tokens: None,
        chat_template_kwargs: None,
        grammar,
        // The native route is a thin wrapper over the caller's prompt: a
        // grammar constrains decoding but is not written into the prompt.
        schema_in_prompt: Some(false),
        routing_key,
        prompt_cache_key,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        seed,
        logit_bias,
        logprobs,
        top_logprobs,
        n: None,
        best_of: None,
        stream,
        lora_adapter,
        include_reasoning: None,
        reasoning_effort: None,
        native_prompt: Some(true),
    }))
}

/// Convert a native JSON item to `rmpv::Value`, preserving the media bytes
/// contract before the item is published to workers as msgpack.
fn json_item_to_rmpv(value: serde_json::Value) -> Result<rmpv::Value, String> {
    let mut value = json_to_rmpv(value);
    decode_native_media_fields(&mut value)?;
    Ok(value)
}

fn decode_native_media_fields(item: &mut rmpv::Value) -> Result<(), String> {
    let rmpv::Value::Map(entries) = item else {
        return Ok(());
    };

    for (key, value) in entries {
        let Some(key) = rmpv_key_str(key) else {
            continue;
        };
        match key {
            "images" | "documents" => decode_native_media_array(value, key)?,
            "audio" | "video" | "document" => decode_native_media_object(value, key)?,
            _ => {}
        }
    }
    Ok(())
}

fn decode_native_media_array(value: &mut rmpv::Value, field: &str) -> Result<(), String> {
    let rmpv::Value::Array(items) = value else {
        return Ok(());
    };

    for (index, item) in items.iter_mut().enumerate() {
        decode_native_media_object_data(item, &format!("{field}[{index}].data"))?;
    }
    Ok(())
}

fn decode_native_media_object(value: &mut rmpv::Value, field: &str) -> Result<(), String> {
    decode_native_media_object_data(value, &format!("{field}.data"))
}

fn decode_native_media_object_data(value: &mut rmpv::Value, path: &str) -> Result<(), String> {
    let rmpv::Value::Map(entries) = value else {
        return Ok(());
    };

    let Some((_, data_value)) = entries
        .iter_mut()
        .find(|(key, _)| rmpv_key_str(key) == Some("data"))
    else {
        return Ok(());
    };

    let rmpv::Value::String(data) = data_value else {
        return Ok(());
    };
    let data = data
        .as_str()
        .ok_or_else(|| format!("{path} must be UTF-8 base64"))?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|e| format!("invalid base64 in {path}: {e}"))?;
    *data_value = rmpv::Value::Binary(bytes);
    Ok(())
}

fn rmpv_key_str(value: &rmpv::Value) -> Option<&str> {
    match value {
        rmpv::Value::String(s) => s.as_str(),
        _ => None,
    }
}

/// One-shot generic conversion from `serde_json::Value` to `rmpv::Value`.
/// Used for the JSON request-body path: workers all speak msgpack, so
/// we normalize to `rmpv` once at ingress and avoid having two item
/// representations flowing through the rest of the publisher.
/// JSON has no binary or ext types, so this generic conversion is lossless and cheap
/// (no per-byte blow-up like `rmpv_to_json` suffered in the opposite
/// direction).
fn json_to_rmpv(value: serde_json::Value) -> rmpv::Value {
    match value {
        serde_json::Value::Null => rmpv::Value::Nil,
        serde_json::Value::Bool(b) => rmpv::Value::Boolean(b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                rmpv::Value::Integer(i.into())
            } else if let Some(u) = n.as_u64() {
                rmpv::Value::Integer(u.into())
            } else if let Some(f) = n.as_f64() {
                rmpv::Value::F64(f)
            } else {
                rmpv::Value::Nil
            }
        }
        serde_json::Value::String(s) => rmpv::Value::String(s.into()),
        serde_json::Value::Array(arr) => {
            rmpv::Value::Array(arr.into_iter().map(json_to_rmpv).collect())
        }
        serde_json::Value::Object(map) => rmpv::Value::Map(
            map.into_iter()
                .map(|(k, v)| (rmpv::Value::String(k.into()), json_to_rmpv(v)))
                .collect(),
        ),
    }
}

fn emit_audit_log(entry: AuditEntry) {
    info!(
        event = %entry.event,
        method = %entry.method,
        endpoint = %entry.endpoint,
        status = entry.status,
        token_id = %entry.token_id,
        model = %entry.model,
        pool = %entry.pool,
        gpu = %entry.gpu,
        worker = %entry.worker,
        latency_ms = entry.latency_ms,
        body_bytes = entry.body_bytes,
        "audit"
    );
}

/// Fuses the `msgpack → serde_json` conversion for response bodies
/// with inline `msgpack_numpy` sentinel decoding, so `bin` / `ext`
/// payloads skip the `Vec<serde_json::Value::Number>` (one number per
/// byte) detour that a generic rmpv-to-json conversion would produce.
///
/// Used on the JSON-response hot path. The `decode_dtype_values` /
/// `reshape_array` helpers below do the actual numeric decoding.
fn rmpv_to_response_json(value: rmpv::Value) -> serde_json::Value {
    match value {
        rmpv::Value::Map(entries) => {
            if let Some(decoded) = try_decode_rmpv_numpy(&entries) {
                return decoded;
            }
            let mut map = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                let key = match k {
                    rmpv::Value::String(s) => s.into_str().unwrap_or_default().to_string(),
                    rmpv::Value::Binary(b) => String::from_utf8(b).unwrap_or_default(),
                    other => format!("{}", other),
                };
                map.insert(key, rmpv_to_response_json(v));
            }
            serde_json::Value::Object(map)
        }
        rmpv::Value::Array(arr) => {
            serde_json::Value::Array(arr.into_iter().map(rmpv_to_response_json).collect())
        }
        other => rmpv_to_json(other),
    }
}

/// Inspect a map that might be a `msgpack_numpy` sentinel and, if so,
/// decode the packed bytes straight into a nested JSON array without
/// ever materializing a `Vec<Number>` byte-by-byte.
///
/// Returns `None` if the map lacks any required sentinel key — the
/// caller then walks the map generically.
fn try_decode_rmpv_numpy(entries: &[(rmpv::Value, rmpv::Value)]) -> Option<serde_json::Value> {
    let mut is_nd = false;
    let mut dtype: Option<&str> = None;
    let mut data: Option<&[u8]> = None;
    let mut shape_src: Option<&[rmpv::Value]> = None;

    for (k, v) in entries {
        let key = match k {
            rmpv::Value::String(s) => s.as_str(),
            rmpv::Value::Binary(b) => std::str::from_utf8(b).ok(),
            _ => None,
        };
        let Some(key) = key else { continue };
        match key {
            "nd" => {
                if let rmpv::Value::Boolean(b) = v {
                    is_nd = *b;
                }
            }
            "type" => {
                if let rmpv::Value::String(s) = v {
                    dtype = s.as_str();
                }
            }
            "data" => {
                data = match v {
                    rmpv::Value::Binary(b) => Some(b.as_slice()),
                    // Some msgpack_numpy variants pack the buffer as
                    // an ext-type (code 0x15/0x17 etc.); the payload
                    // bytes are still the raw dtype-packed buffer.
                    rmpv::Value::Ext(_, b) => Some(b.as_slice()),
                    _ => None,
                };
            }
            "shape" => {
                if let rmpv::Value::Array(a) = v {
                    shape_src = Some(a.as_slice());
                }
            }
            _ => {}
        }
    }

    if !is_nd {
        return None;
    }
    let dtype = dtype?;
    let data = data?;
    let shape: Vec<usize> = shape_src
        .map(|arr| {
            arr.iter()
                .filter_map(|v| match v {
                    rmpv::Value::Integer(i) => i.as_u64().map(|n| n as usize),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();

    let flat_values = decode_dtype_values(dtype, data)?;
    let expected_len = if shape.is_empty() {
        flat_values.len()
    } else {
        shape
            .iter()
            .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))?
    };
    if expected_len != flat_values.len() {
        warn!(
            dtype = %dtype,
            expected_len,
            actual_len = flat_values.len(),
            shape = ?shape,
            "numpy sentinel shape does not match decoded data length"
        );
        return None;
    }
    Some(reshape_array(&flat_values, &shape))
}

/// Convert an rmpv::Value to serde_json::Value, handling binary data
/// by converting it to a JSON array of byte values.
fn rmpv_to_json(value: rmpv::Value) -> serde_json::Value {
    match value {
        rmpv::Value::Nil => serde_json::Value::Null,
        rmpv::Value::Boolean(b) => serde_json::Value::Bool(b),
        rmpv::Value::Integer(i) => {
            if let Some(n) = i.as_i64() {
                serde_json::Value::Number(n.into())
            } else if let Some(n) = i.as_u64() {
                serde_json::Value::Number(n.into())
            } else {
                serde_json::Value::Null
            }
        }
        rmpv::Value::F32(f) => serde_json::Number::from_f64(f as f64)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        rmpv::Value::F64(f) => serde_json::Number::from_f64(f)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        rmpv::Value::String(s) => {
            match s.into_str() {
                Some(s) => serde_json::Value::String(s.to_string()),
                None => serde_json::Value::Null, // Invalid UTF-8
            }
        }
        rmpv::Value::Binary(bytes) => {
            // Binary outside a numpy sentinel: keep the legacy
            // "array of byte values" shape so non-numpy payloads
            // that happen to contain `bin` (rare — workers prefer
            // the numpy sentinel even for 1-D tensors) still
            // serialize to something JSON can represent.
            serde_json::Value::Array(
                bytes
                    .into_iter()
                    .map(|b| serde_json::Value::from(b as u64))
                    .collect(),
            )
        }
        rmpv::Value::Array(arr) => {
            serde_json::Value::Array(arr.into_iter().map(rmpv_to_json).collect())
        }
        rmpv::Value::Map(entries) => {
            let mut map = serde_json::Map::new();
            for (k, v) in entries {
                // msgpack map keys can be binary strings from Python
                let key = match k {
                    rmpv::Value::String(s) => s.into_str().unwrap_or_default().to_string(),
                    rmpv::Value::Binary(b) => String::from_utf8(b).unwrap_or_default(),
                    other => format!("{}", other),
                };
                map.insert(key, rmpv_to_json(v));
            }
            serde_json::Value::Object(map)
        }
        rmpv::Value::Ext(_, data) => {
            // Extension types: convert data to byte array like Binary
            serde_json::Value::Array(
                data.into_iter()
                    .map(|b| serde_json::Value::from(b as u64))
                    .collect(),
            )
        }
    }
}

/// Decode raw bytes into a flat array of JSON values based on numpy dtype.
fn decode_dtype_values(dtype: &str, data: &[u8]) -> Option<Vec<serde_json::Value>> {
    match dtype {
        "<f4" => {
            if !data.len().is_multiple_of(4) {
                return None;
            }
            Some(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        serde_json::Value::from(val as f64)
                    })
                    .collect(),
            )
        }
        "<f8" => {
            if !data.len().is_multiple_of(8) {
                return None;
            }
            Some(
                data.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let val = f64::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                            chunk[7],
                        ]);
                        serde_json::Value::from(val)
                    })
                    .collect(),
            )
        }
        "<f2" => {
            if !data.len().is_multiple_of(2) {
                return None;
            }
            Some(
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                        let val = f16_to_f32(bits);
                        serde_json::Value::from(val as f64)
                    })
                    .collect(),
            )
        }
        "<i4" => {
            if !data.len().is_multiple_of(4) {
                return None;
            }
            Some(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let val = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        serde_json::Value::from(val as i64)
                    })
                    .collect(),
            )
        }
        "<i8" => {
            if !data.len().is_multiple_of(8) {
                return None;
            }
            Some(
                data.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let val = i64::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                            chunk[7],
                        ]);
                        serde_json::Value::from(val)
                    })
                    .collect(),
            )
        }
        "<i2" => {
            if !data.len().is_multiple_of(2) {
                return None;
            }
            Some(
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let val = i16::from_le_bytes([chunk[0], chunk[1]]);
                        serde_json::Value::from(val as i64)
                    })
                    .collect(),
            )
        }
        "<u4" => {
            if !data.len().is_multiple_of(4) {
                return None;
            }
            Some(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let val = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        serde_json::Value::from(val as u64)
                    })
                    .collect(),
            )
        }
        "<u8" => {
            if !data.len().is_multiple_of(8) {
                return None;
            }
            Some(
                data.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let val = u64::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                            chunk[7],
                        ]);
                        serde_json::Value::from(val)
                    })
                    .collect(),
            )
        }
        "|b1" => Some(
            data.iter()
                .map(|&b| serde_json::Value::Bool(b != 0))
                .collect(),
        ),
        "|u1" => Some(
            data.iter()
                .map(|&b| serde_json::Value::from(b as u64))
                .collect(),
        ),
        "|i1" => Some(
            data.iter()
                .map(|&b| serde_json::Value::from(b as i8 as i64))
                .collect(),
        ),
        _ => {
            warn!(dtype = %dtype, "unsupported numpy dtype in msgpack_numpy conversion");
            None
        }
    }
}

/// Convert IEEE 754 half-precision (f16) bits to f32.
fn f16_to_f32(half: u16) -> f32 {
    let sign = ((half >> 15) & 1) as u32;
    let exponent = ((half >> 10) & 0x1f) as u32;
    let mantissa = (half & 0x3ff) as u32;

    if exponent == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign << 31);
        }
        // Subnormal f16 → normalized f32
        let mut m = mantissa;
        let mut e: i32 = -14;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        let f32_exp = ((e + 127) as u32) & 0xff;
        return f32::from_bits((sign << 31) | (f32_exp << 23) | (m << 13));
    }

    if exponent == 31 {
        let f32_mantissa = mantissa << 13;
        return f32::from_bits((sign << 31) | (0xff << 23) | f32_mantissa);
    }

    let f32_exp = (exponent as i32 - 15 + 127) as u32;
    f32::from_bits((sign << 31) | (f32_exp << 23) | (mantissa << 13))
}

/// Reshape a flat array of values into nested JSON arrays according to the given shape.
fn reshape_array(flat: &[serde_json::Value], shape: &[usize]) -> serde_json::Value {
    if shape.is_empty() || shape.len() == 1 {
        return serde_json::Value::Array(flat.to_vec());
    }
    reshape_recursive(flat, shape, 0).0
}

fn reshape_recursive(
    flat: &[serde_json::Value],
    shape: &[usize],
    dim: usize,
) -> (serde_json::Value, usize) {
    if dim == shape.len() - 1 {
        let n = shape[dim].min(flat.len());
        let arr: Vec<serde_json::Value> = flat[..n].to_vec();
        return (serde_json::Value::Array(arr), n);
    }

    // Defense-in-depth: even though `try_decode_rmpv_numpy` validates
    // `product(shape) == flat.len()` before calling in, cap the
    // pre-allocation at the remaining flat length so a malformed
    // `shape[dim]` (reached via any future caller that skips that check)
    // can't trigger a multi-GB allocation. The loop below already breaks
    // once `flat` is exhausted, so capping never under-allocates a valid
    // reshape.
    let mut result = Vec::with_capacity(shape[dim].min(flat.len()));
    let mut offset = 0;
    for _ in 0..shape[dim] {
        if offset >= flat.len() {
            break;
        }
        let (sub_arr, consumed) = reshape_recursive(&flat[offset..], shape, dim + 1);
        result.push(sub_arr);
        offset += consumed;
    }
    (serde_json::Value::Array(result), offset)
}

#[derive(Debug, PartialEq, Eq)]
struct OpenAiEmbeddingInput {
    texts: Vec<String>,
    token_count: u64,
}

fn estimate_embedding_tokens(texts: &[String]) -> u64 {
    let total: usize = texts.iter().map(|s| s.len()).sum();
    u64::max(1, (total / 4) as u64)
}

/// `usage.sie_token_source` — whether the emitted `/v1/embeddings` token count
/// is the worker's exact post-tokenization number or the request-time
/// character approximation. Reported because the two cannot be told apart from
/// the numbers alone, and only one of them reconciles with a token bill.
const USAGE_SOURCE_WORKER: &str = "worker";
const USAGE_SOURCE_ESTIMATE: &str = "character_estimate";

/// The authoritative token count the inner `/v1/encode` reply reported, if any.
///
/// Both encode ingresses now carry it: the direct one puts the worker's
/// `input_token_counts` on `EncodeResponse.usage`, and the queue one aggregates
/// the same numbers out of the workers' `UnitCounts`
/// ([`aggregate_result_usage`]). `None` means neither could count, never that
/// the count was zero — a measured `0` (a request that read no text) arrives
/// here as `Some(0)` and is reported as `0`.
fn encode_usage_input_tokens(encode_response: &Value) -> Option<u64> {
    encode_response.get("usage")?.get("input_tokens")?.as_u64()
}

/// The `usage` block `/v1/embeddings` reports, from the encode reply the
/// request actually produced.
///
/// The worker's exact count wins. When the encode reply carried none, the
/// request-time character estimate is emitted rather than dropping `usage`
/// altogether — a successful embedding must not turn into an error over a
/// reporting field, and the `openai` client cannot parse a response without
/// `usage` at all — but it is LABELLED `character_estimate`, so a caller
/// reconciling `usage` against a token bill can see which of the two numbers
/// they hold instead of silently trusting `chars / 4`.
fn embeddings_usage(encode_response: &Value, estimated_tokens: u64) -> Value {
    let (prompt_tokens, token_source) = match encode_usage_input_tokens(encode_response) {
        Some(tokens) => (tokens, USAGE_SOURCE_WORKER),
        None => (estimated_tokens, USAGE_SOURCE_ESTIMATE),
    };
    json!({
        "prompt_tokens": prompt_tokens,
        "total_tokens": prompt_tokens,
        "sie_token_source": token_source,
    })
}

/// The native `/v1/encode/{model}` body ONE `/v1/embeddings` request rewrites
/// itself into before the in-process re-dispatch.
///
/// `/v1/embeddings` is not dispatched directly: the handler normalizes its
/// `input` into native encode items and re-issues the request against
/// `/v1/encode/{model}`, so the reservation the live path takes is the
/// reservation for THIS body, not for the compat one. The managed
/// cost-estimate dry run (#2435) must therefore price the same rewritten body —
/// which it does by calling this function, the one the handler itself calls.
/// A private second rewrite here is exactly how an estimate would come to price
/// a request shape that never reaches the planner.
pub fn openai_embeddings_encode_body(input: &Value) -> Result<(Value, u64), String> {
    let OpenAiEmbeddingInput { texts, token_count } = openai_embedding_input_to_texts(input)?;
    Ok((
        json!({
            "items": texts.iter().map(|t| json!({"text": t})).collect::<Vec<_>>(),
            "params": {"output_types": ["dense"]},
        }),
        token_count,
    ))
}

/// The single-node server's `dimensions` rule: SIE never truncates, so only
/// the model's native dense width is accepted. Applied only to a model this
/// caller can see and the registry describes; the encode dispatch answers
/// every other case, so a hidden model stays indistinguishable from an absent
/// one.
fn openai_embeddings_dimensions_error(
    state: &AppState,
    parsed: &Value,
    model_spec: &str,
    ext: &axum::http::Extensions,
) -> Option<Response> {
    let requested = match parsed.get("dimensions") {
        None | Some(Value::Null) => return None,
        Some(value) => value,
    };
    let Some(requested) = requested.as_i64() else {
        return Some(
            (
                StatusCode::BAD_REQUEST,
                Json(embeddings_error(
                    err_code::INVALID_REQUEST,
                    Some("dimensions"),
                    "dimensions must be an integer",
                )),
            )
                .into_response(),
        );
    };
    let (resolved, _) = resolve_model_and_bundle(state, model_spec, ext).ok()?;
    let native = state
        .model_registry
        .get_model_info(&resolved.model)?
        .info_extras
        .dims
        .get("dense")
        .copied();
    if native == Some(requested) {
        return None;
    }
    let message = match native {
        Some(native) => format!(
            "'dimensions' is not supported by this endpoint: model '{model_spec}' returns \
             {native}-dimensional embeddings and SIE does not truncate them. Omit \
             'dimensions', or set it to {native}."
        ),
        None => format!(
            "'dimensions' is not supported by this endpoint: model '{model_spec}' declares \
             no dense embedding width."
        ),
    };
    Some(
        (
            StatusCode::BAD_REQUEST,
            Json(json_openai_error(
                message,
                oai_type::INVALID_REQUEST,
                Some("dimensions"),
                oai_code::UNSUPPORTED_FIELD,
            )),
        )
            .into_response(),
    )
}

fn openai_embedding_input_to_texts(input: &Value) -> Result<OpenAiEmbeddingInput, String> {
    match input {
        Value::String(s) => {
            let texts = vec![s.clone()];
            Ok(OpenAiEmbeddingInput {
                token_count: estimate_embedding_tokens(&texts),
                texts,
            })
        }
        Value::Array(a) if a.is_empty() => Err("input array is empty".to_string()),
        Value::Array(a) if a.iter().all(|x| x.is_string()) => {
            if a.len() > MAX_EMBEDDING_INPUTS {
                return Err(format!(
                    "input must contain at most {MAX_EMBEDDING_INPUTS} texts; split the request into smaller batches"
                ));
            }
            let texts: Vec<String> = a
                .iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect();
            Ok(OpenAiEmbeddingInput {
                token_count: estimate_embedding_tokens(&texts),
                texts,
            })
        }
        Value::Array(a)
            if a.iter().all(|x| x.as_i64().is_some())
                || a.iter().all(|x| {
                    x.as_array()
                        .map(|arr| arr.iter().all(|inner| inner.as_i64().is_some()))
                        .unwrap_or(false)
                }) =>
        {
            Err(
                "token-array embeddings input is not supported by the gateway; use text input"
                    .to_string(),
            )
        }
        _ => Err("input must be a string or array of strings".to_string()),
    }
}

fn extract_dense_embedding_vector(item: &Value) -> Option<Vec<f64>> {
    let dense = item.get("dense")?;
    if let Some(arr) = dense.as_array() {
        return arr.iter().map(Value::as_f64).collect();
    }
    dense
        .get("values")
        .and_then(|v| v.as_array())
        .and_then(|vals| vals.iter().map(Value::as_f64).collect())
}

fn openai_embedding_value(vector: Vec<f64>, encoding_format: &str) -> Value {
    if encoding_format == "base64" {
        let mut bytes = Vec::with_capacity(vector.len() * std::mem::size_of::<f32>());
        for value in vector {
            bytes.extend_from_slice(&(value as f32).to_le_bytes());
        }
        Value::String(base64::engine::general_purpose::STANDARD.encode(bytes))
    } else {
        json!(vector)
    }
}

fn openai_embedding_items_to_data(
    items: &[Value],
    expected_len: usize,
    encoding_format: &str,
) -> Result<Vec<Value>, String> {
    if items.len() != expected_len {
        return Err(format!(
            "encode response item count mismatch: expected {}, got {}",
            expected_len,
            items.len()
        ));
    }

    let mut data = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let Some(vec) = extract_dense_embedding_vector(item) else {
            return Err(format!("item {idx} missing dense embedding"));
        };
        data.push(json!({
            "object": "embedding",
            "embedding": openai_embedding_value(vec, encoding_format),
            "index": idx,
        }));
    }
    Ok(data)
}

#[utoipa::path(
    post,
    path = "/v1/embeddings",
    tag = "inference",
    description = "OpenAI-compatible embeddings proxy. A 200 response contains one embedding per input, never a partial 200. When the worker fails some inputs and encodes the others, the request fails as the first failed input: 400 invalid_request_error with `param` naming it (`input` or `input[i]`), or the retryable status with Retry-After when the worker asks for a retry. A reply the gateway cannot read or render is a 500 INTERNAL_ERROR. Every error path returns the OpenAI `{error:{message,type,param,code}}` envelope (inner SIE-native encode failures are translated), so an `openai`-client error handler works unchanged.",
    request_body = crate::openapi::OpenAIEmbeddingRequest,
    params(
        ("X-SIE-MACHINE-PROFILE" = Option<String>, Header, description = "Preferred GPU or machine profile"),
        ("X-SIE-Pool" = Option<String>, Header, description = "Explicit pool routing override"),
        ("X-SIE-SDK-Version" = Option<String>, Header, description = "Client SDK version for skew warnings")
    ),
    responses(
        (status = 200, description = "OpenAI-compatible embeddings response", body = crate::openapi::OpenAIEmbeddingsListResponse),
        (status = 400, description = "Invalid request, or an input the worker failed while it encoded the others", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 401, description = "Missing or invalid bearer token", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 404, description = "Model not found", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 409, description = "Bundle override conflicts with model routing", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 413, description = "Request body too large", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 500, description = "All batch items failed or gateway internal error", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 502, description = "MODEL_LOAD_FAILED", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 503, description = "Provisioning in progress, queue unavailable, GPU not configured, model loading, or capacity exhausted", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 504, description = "Result channel closed", body = crate::openapi::OpenAIErrorEnvelope)
    )
)]
pub async fn proxy_openai_embeddings(State(state): State<Arc<AppState>>, req: Request) -> Response {
    check_sdk_version(req.headers());
    // `/v1/embeddings` input is text (a string or array of strings), not
    // multimodal payloads — so it gets the same text-appropriate cap as
    // the chat path (16 MiB) rather than the legacy 256 MiB, which left a
    // trivial OOM-under-concurrency vector open.
    let max_body = compat_request_body_limit("/v1/embeddings");
    let hdr = req.headers().clone();
    let (parts, body) = req.into_parts();
    let body_bytes = match to_bytes(body, max_body).await {
        Ok(b) => b,
        Err(e) => {
            let (status, code, message) = request_body_error(&e, max_body);
            return (status, Json(embeddings_error(code, None, message))).into_response();
        }
    };
    let parsed: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(embeddings_error(
                    err_code::INVALID_REQUEST,
                    None,
                    format!("invalid JSON: {}", e),
                )),
            )
                .into_response();
        }
    };
    let model_str = match parsed.get("model").and_then(|v| v.as_str()) {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(embeddings_error(
                    err_code::INVALID_REQUEST,
                    Some("model"),
                    "field \"model\" is required",
                )),
            )
                .into_response();
        }
    };
    if !is_valid_compat_model_id(&model_str) {
        return (
            StatusCode::BAD_REQUEST,
            Json(embeddings_error(
                err_code::INVALID_REQUEST,
                Some("model"),
                "invalid model id for path",
            )),
        )
            .into_response();
    }
    let enc_fmt = parsed
        .get("encoding_format")
        .and_then(|v| v.as_str())
        .unwrap_or("float");
    if enc_fmt != "float" && enc_fmt != "base64" {
        return (
            StatusCode::BAD_REQUEST,
            Json(embeddings_error(
                err_code::INVALID_REQUEST,
                Some("encoding_format"),
                "encoding_format must be either 'float' or 'base64'",
            )),
        )
            .into_response();
    }
    if let Some(response) =
        openai_embeddings_dimensions_error(&state, &parsed, &model_str, &parts.extensions)
    {
        return response;
    }
    let input = parsed.get("input").cloned().unwrap_or(Value::Null);
    let (encode_body, token_count) = match openai_embeddings_encode_body(&input) {
        Ok(normalized) => normalized,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(embeddings_error(
                    err_code::INVALID_REQUEST,
                    Some("input"),
                    msg,
                )),
            )
                .into_response();
        }
    };
    // One encode item per normalized input text — the count the response
    // assembler pads/validates its `data` array against.
    let input_count = encode_body
        .get("items")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let encode_bytes = match serde_json::to_vec(&encode_body) {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(embeddings_error(
                    err_code::INTERNAL_ERROR,
                    None,
                    format!("encode body: {}", e),
                )),
            )
                .into_response();
        }
    };
    let version = parts.version;
    let extensions = parts.extensions;
    let mut inner_headers = HeaderMap::new();
    for (name, val) in hdr.iter() {
        if is_openai_compat_inner_request_header(name.as_str()) {
            // `append`, not `insert`: W3C `tracestate` may arrive as
            // multiple header fields and `HeaderMap::iter()` yields each
            // separately — `insert` would drop all but the last, so a
            // multi-line `tracestate` would be truncated before forwarding.
            inner_headers.append(name.clone(), val.clone());
        }
    }
    inner_headers.insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    inner_headers.insert(
        axum::http::header::ACCEPT,
        HeaderValue::from_static("application/json"),
    );
    let uri = match compatibility_model_uri("encode", &model_str) {
        Ok(u) => u,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(embeddings_error(
                    err_code::INVALID_REQUEST,
                    Some("model"),
                    "invalid model id for path",
                )),
            )
                .into_response();
        }
    };
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .version(version);
    for (k, v) in inner_headers.iter() {
        builder = builder.header(k, v);
    }
    let mut inner_req = match builder.body(Body::from(encode_bytes)) {
        Ok(r) => r,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(embeddings_error(
                    err_code::INTERNAL_ERROR,
                    None,
                    "failed to build internal encode request",
                )),
            )
                .into_response();
        }
    };
    *inner_req.extensions_mut() = extensions;
    inner_req.extensions_mut().insert(CompatibilityRoute);
    let resp = proxy_request(State(state.clone()), inner_req, "encode").await;
    let inner_status = resp.status();
    if inner_status != StatusCode::OK {
        // Genuine errors (4xx/5xx) from the SIE-native encode path arrive as
        // `{detail:{code,message}}` (or the 502/503 `{error:{...}}` shapes);
        // translate them into the OpenAI envelope so the embeddings surface
        // stays parseable by `openai`-client error handling.
        if inner_status.is_client_error() || inner_status.is_server_error() {
            return translate_inner_compat_error(resp).await;
        }
        return resp;
    }
    // From here the worker has already run and reported its units, so EVERY
    // failure below is the gateway's: a successful encode this handler could not
    // render into the client's shape, with the client receiving none of it.
    // EVERY such arm is marked [`GatewayOwnedFault`] — the two buffering ones
    // and the three translation ones after them — so a metered composition
    // releases the hold instead of debiting for an undelivered result, the same
    // treatment `audio.rs` gives all four of its equivalents. The buffering and
    // translation arms are one class: "the worker delivered, we could not", and
    // marking only the half nearest the read would bill the other half in full.
    // The one unmarked arm is an input that the worker itself failed. Its item
    // answers in its slot as its error, and the worker delivered nothing for it.
    let enc_headers = resp.headers().clone();
    // NOT `max_body`. That is the REQUEST cap, and this body is the encode
    // reply — an amplification of the request, not a copy of it. See
    // [`MAX_COMPAT_RESPONSE_BODY`].
    let rb = match buffer_compat_response_body(resp.into_body()).await {
        CompatResponseBody::Buffered(b) => b,
        CompatResponseBody::TooLarge { observed } => {
            // Terminal, and deliberately not 503: the identical request yields
            // the identical oversized reply, so a retryable surface would have
            // SDK retry loops hammering a permanent condition forever. 413 is
            // already this route's documented terminal size verdict and carries
            // no `Retry-After`.
            //
            // The status is terminal AND the fault is gateway-owned; those are
            // orthogonal. The status tells the caller not to retry unchanged;
            // the marker tells billing not to charge for zero embeddings.
            warn!(
                limit = MAX_COMPAT_RESPONSE_BODY,
                observed_bytes = observed,
                "encode response exceeds the compat response cap"
            );
            // Only ONE remedy is named, because only one works. An earlier
            // revision also offered `encoding_format="base64"`; that is inert
            // here — the field is never forwarded to `/v1/encode` (see
            // `openai_embeddings_encode_body`) and base64 is applied afterwards,
            // when the OUTER response is assembled from this very buffer. A
            // caller who followed it paid for a second identical encode and got
            // a byte-identical rejection (#2617).
            let detail = match observed {
                Some(bytes) => format!(
                    "the embedding response for this request is {bytes} bytes, over the \
                     {MAX_COMPAT_RESPONSE_BODY}-byte limit; send fewer inputs per request"
                ),
                None => format!(
                    "the embedding response for this request exceeds the \
                     {MAX_COMPAT_RESPONSE_BODY}-byte limit; send fewer inputs per request"
                ),
            };
            return compat_translation_fault(
                "read_encode_response_too_large",
                StatusCode::PAYLOAD_TOO_LARGE,
                err_code::PAYLOAD_TOO_LARGE,
                Some("input"),
                detail,
            );
        }
        CompatResponseBody::Unreadable => {
            // Pre-existing 500, now marked. It billed in full before this change
            // for exactly the same reason the 413 would have.
            return compat_translation_fault(
                "read_encode_response",
                StatusCode::INTERNAL_SERVER_ERROR,
                err_code::INTERNAL_ERROR,
                None,
                "failed to read encode response body".to_string(),
            );
        }
    };
    let enc: Value = match serde_json::from_slice(&rb) {
        Ok(v) => v,
        Err(e) => {
            return compat_translation_fault(
                "decode_encode_response",
                StatusCode::INTERNAL_SERVER_ERROR,
                err_code::INTERNAL_ERROR,
                None,
                format!("encode JSON: {}", e),
            );
        }
    };
    let Some(items) = enc.get("items").and_then(|i| i.as_array()) else {
        return compat_translation_fault(
            "encode_response_shape",
            StatusCode::INTERNAL_SERVER_ERROR,
            err_code::INTERNAL_ERROR,
            None,
            "encode response missing items".to_string(),
        );
    };
    // An input that the worker failed answers in its slot as its error. The
    // worker ran the other inputs, so the failure is that input's and is not
    // marked as the gateway's.
    if let Some((index, error)) = failed_input(items) {
        let param = if input.is_array() {
            format!("input[{index}]")
        } else {
            "input".to_string()
        };
        return failed_input_response(&param, error);
    }
    let data = match openai_embedding_items_to_data(items, input_count, enc_fmt) {
        Ok(data) => data,
        Err(msg) => {
            return compat_translation_fault(
                "format_embeddings",
                StatusCode::INTERNAL_SERVER_ERROR,
                err_code::INTERNAL_ERROR,
                None,
                msg,
            );
        }
    };
    let usage = embeddings_usage(&enc, token_count);
    let out = json!({
        "object": "list",
        "data": data,
        "model": model_str,
        "usage": usage,
    });
    let mut out_resp = (StatusCode::OK, Json(out)).into_response();
    for (k, v) in enc_headers.iter() {
        if is_openai_compat_forwarded_header(k.as_str()) {
            out_resp.headers_mut().insert(k.clone(), v.clone());
        }
    }
    out_resp
}

const MAX_RERANK_DOCUMENTS: usize = 1_000;

#[derive(Clone, Copy, Debug, PartialEq)]
enum RerankCompatibilityVersion {
    V1,
    V2,
}

#[derive(Debug, PartialEq)]
struct NormalizedRerankRequest {
    model: String,
    query: String,
    documents: Vec<String>,
    top_n: Option<usize>,
    return_documents: bool,
    options: Map<String, Value>,
}

fn normalize_rerank_options(value: Option<&Value>) -> Result<Map<String, Value>, String> {
    let options = match value {
        None | Some(Value::Null) => return Ok(Map::new()),
        Some(Value::Object(value)) => value,
        Some(_) => return Err("'options' must be an object".to_string()),
    };
    const ALLOWED_OPTIONS: &[&str] = &["profile", "max_seq_length"];
    if let Some(unknown) = options
        .keys()
        .find(|key| !ALLOWED_OPTIONS.contains(&key.as_str()))
    {
        return Err(format!("options field '{unknown}' is not supported"));
    }
    if let Some(profile) = options.get("profile").filter(|value| !value.is_null()) {
        profile
            .as_str()
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| "options.profile must be a non-blank string or null".to_string())?;
    }
    if let Some(max_seq_length) = options
        .get("max_seq_length")
        .filter(|value| !value.is_null())
    {
        max_seq_length
            .as_u64()
            .filter(|value| *value > 0)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| {
                "options.max_seq_length must be a positive platform-sized integer or null"
                    .to_string()
            })?;
    }
    Ok(options.clone())
}

fn normalize_rerank_request(
    value: &Value,
    version: RerankCompatibilityVersion,
) -> Result<NormalizedRerankRequest, String> {
    let object = value
        .as_object()
        .ok_or_else(|| "request body must be a JSON object".to_string())?;
    const V1_ALLOWED_FIELDS: &[&str] = &[
        "model",
        "query",
        "documents",
        "top_n",
        "return_documents",
        "options",
    ];
    const V2_ALLOWED_FIELDS: &[&str] = &[
        "model",
        "query",
        "documents",
        "top_n",
        "max_tokens_per_doc",
        "priority",
        "options",
    ];
    let allowed_fields = match version {
        RerankCompatibilityVersion::V1 => V1_ALLOWED_FIELDS,
        RerankCompatibilityVersion::V2 => V2_ALLOWED_FIELDS,
    };
    if let Some(unknown) = object
        .keys()
        .find(|key| !allowed_fields.contains(&key.as_str()))
    {
        return Err(format!("field '{unknown}' is not supported"));
    }
    if version == RerankCompatibilityVersion::V2 {
        for field in ["max_tokens_per_doc", "priority"] {
            if object.get(field).is_some_and(|value| !value.is_null()) {
                return Err(format!(
                    "field '{field}' is not supported; omit it or send null"
                ));
            }
        }
    }

    let model = object
        .get("model")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| "'model' must be a non-blank string".to_string())?
        .to_string();
    let query = object
        .get("query")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| "'query' must be a non-blank string".to_string())?
        .to_string();
    let document_values = object
        .get("documents")
        .and_then(Value::as_array)
        .filter(|values| !values.is_empty())
        .ok_or_else(|| "'documents' must be a non-empty array of strings".to_string())?;
    if document_values.len() > MAX_RERANK_DOCUMENTS {
        return Err(format!(
            "'documents' exceeds the maximum of {MAX_RERANK_DOCUMENTS} per request"
        ));
    }
    let documents = document_values
        .iter()
        .map(|document| {
            document
                .as_str()
                .filter(|value| !value.trim().is_empty())
                .map(str::to_string)
                .ok_or_else(|| "'documents' must contain only non-blank strings".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;

    let top_n = match object.get("top_n") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let value = value
                .as_u64()
                .filter(|value| *value > 0)
                .ok_or_else(|| "'top_n' must be a positive integer".to_string())?;
            Some(
                usize::try_from(value)
                    .map_err(|_| "'top_n' must fit in the platform integer range".to_string())?,
            )
        }
    };
    let return_documents = match (version, object.get("return_documents")) {
        (RerankCompatibilityVersion::V1, None | Some(Value::Null)) => false,
        (RerankCompatibilityVersion::V1, Some(Value::Bool(value))) => *value,
        (RerankCompatibilityVersion::V1, Some(_)) => {
            return Err("'return_documents' must be a boolean".to_string())
        }
        (RerankCompatibilityVersion::V2, _) => false,
    };
    let options = normalize_rerank_options(object.get("options"))?;

    Ok(NormalizedRerankRequest {
        model,
        query,
        documents,
        top_n,
        return_documents,
        options,
    })
}

pub(crate) fn compatibility_model_uri(
    endpoint: &str,
    model: &str,
) -> Result<axum::http::Uri, String> {
    let model = model.trim_start_matches('/');
    if model.is_empty() {
        return Err("'model' must contain a model id".to_string());
    }
    let encoded_model = utf8_percent_encode(model, NON_ALPHANUMERIC);
    format!("/v1/{endpoint}/{encoded_model}")
        .parse()
        .map_err(|_| "invalid model id for path".to_string())
}

fn rerank_response_from_score(
    native: &Value,
    documents: &[String],
    top_n: Option<usize>,
    return_documents: bool,
) -> Result<Value, String> {
    let model = native
        .get("model")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "score response missing model".to_string())?;
    let scores = native
        .get("scores")
        .and_then(Value::as_array)
        .ok_or_else(|| "score response missing scores".to_string())?;
    if scores.len() != documents.len() {
        return Err(format!(
            "score response item count mismatch: expected {}, got {}",
            documents.len(),
            scores.len()
        ));
    }

    let mut seen = vec![false; documents.len()];
    let mut ranked = Vec::with_capacity(scores.len());
    for entry in scores {
        let item_id = entry
            .get("item_id")
            .and_then(Value::as_str)
            .ok_or_else(|| "score response entry missing item_id".to_string())?;
        let index = item_id
            .parse::<usize>()
            .map_err(|_| "score response item_id is not a document index".to_string())?;
        if index >= documents.len() {
            return Err("score response item_id is out of range".to_string());
        }
        if std::mem::replace(&mut seen[index], true) {
            return Err("score response contains a duplicate item_id".to_string());
        }
        let score = entry
            .get("score")
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite())
            .ok_or_else(|| "score response entry has an invalid score".to_string())?;
        ranked.push((index, score));
    }
    ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
    if let Some(limit) = top_n {
        ranked.truncate(limit);
    }

    let output_usage = match native.get("usage") {
        None | Some(Value::Null) => None,
        Some(usage) => {
            let usage = usage
                .as_object()
                .ok_or_else(|| "score response usage is not an object".to_string())?;
            let input_tokens = usage
                .get("input_tokens")
                .and_then(Value::as_u64)
                .ok_or_else(|| "score response usage missing input_tokens".to_string())?;
            let mut output_usage = Map::new();
            output_usage.insert("input_tokens".to_string(), json!(input_tokens));
            if let Some(images) = usage.get("images") {
                let images = images.as_u64().ok_or_else(|| {
                    "score response usage has an invalid images count".to_string()
                })?;
                output_usage.insert("images".to_string(), json!(images));
            }
            Some(output_usage)
        }
    };

    let results = ranked
        .into_iter()
        .map(|(index, score)| {
            let mut result = Map::new();
            result.insert("index".to_string(), json!(index));
            result.insert("relevance_score".to_string(), json!(score));
            if return_documents {
                result.insert("document".to_string(), json!({"text": documents[index]}));
            }
            Value::Object(result)
        })
        .collect::<Vec<_>>();

    let mut response = Map::new();
    response.insert("model".to_string(), json!(model));
    response.insert("results".to_string(), Value::Array(results));
    if let Some(usage) = output_usage {
        response.insert("usage".to_string(), Value::Object(usage));
    }
    Ok(Value::Object(response))
}

fn rerank_error(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(json!({"message": message.into()}))).into_response()
}

/// A `/v1/rerank` 500 for a POST-DISPATCH failure, marked as gateway-owned.
///
/// The `score` counterpart of [`compat_translation_fault`] and `audio.rs`'s
/// `translation_fault`. Once `proxy_request` has returned 200 the worker has run
/// and the meter already holds its units, so a failure to read, decode, or
/// reshape that reply is OURS: the client receives zero rerank results and,
/// without this marker, the managed edge falls through to
/// `settle_planned_request` and debits the hold in full.
///
/// Deliberately NOT folded into [`rerank_error`], which also serves
/// `translate_inner_rerank_error` — that path carries the WORKER's own verdict on
/// a request that never produced billable output through this handler, and
/// marking it would change a settlement this change has no business touching.
fn rerank_translation_fault(stage: &'static str, message: impl Into<String>) -> Response {
    GatewayOwnedFault::new(stage).mark(rerank_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        message.into(),
    ))
}

async fn translate_inner_rerank_error(resp: Response) -> Response {
    // An error envelope, like `translate_inner_compat_error` — see the note
    // there for why this stays at the request-shaped bound.
    const MAX: usize = 16 * 1024 * 1024;
    let status = resp.status();
    let headers = resp.headers().clone();
    let parsed: Value = match to_bytes(resp.into_body(), MAX).await {
        Ok(body) => serde_json::from_slice(&body).unwrap_or(Value::Null),
        Err(_) => Value::Null,
    };
    let message = parsed
        .get("detail")
        .and_then(|detail| detail.get("message"))
        .or_else(|| parsed.get("error").and_then(|error| error.get("message")))
        .and_then(Value::as_str)
        .unwrap_or("internal server error");
    let mut output = rerank_error(status, message);
    for (name, value) in headers.iter() {
        if is_openai_compat_forwarded_header(name.as_str())
            || name.as_str().eq_ignore_ascii_case("retry-after")
            || name.as_str().eq_ignore_ascii_case("x-sie-error-code")
        {
            output.headers_mut().insert(name.clone(), value.clone());
        }
    }
    output
}

#[utoipa::path(
    post,
    path = "/v1/rerank",
    tag = "inference",
    description = "Cohere v1-compatible text-only subset over SIE's native score primitive. Supported request fields are model, query, string documents, top_n, return_documents, and the documented SIE options extension. Unknown or unsupported fields reject with 400. The adapter rejects partial native results and forwards only authoritative worker-emitted usage.",
    request_body = crate::openapi::RerankRequest,
    params(
        ("X-SIE-MACHINE-PROFILE" = Option<String>, Header, description = "Preferred GPU or machine profile"),
        ("X-SIE-Pool" = Option<String>, Header, description = "Explicit pool routing override"),
        ("X-SIE-SDK-Version" = Option<String>, Header, description = "Client SDK version for skew warnings")
    ),
    responses(
        (status = 200, description = "Cohere v1-compatible subset response", body = crate::openapi::RerankResponse),
        (status = 400, description = "Invalid request", body = crate::openapi::RerankError),
        (status = 401, description = "Missing or invalid bearer token", body = crate::openapi::RerankError),
        (status = 404, description = "Model not found", body = crate::openapi::RerankError),
        (status = 409, description = "Bundle override conflicts with model routing", body = crate::openapi::RerankError),
        (status = 413, description = "Request body too large", body = crate::openapi::RerankError),
        (status = 500, description = "Malformed or partial native score result", body = crate::openapi::RerankError),
        (status = 502, description = "MODEL_LOAD_FAILED", body = crate::openapi::RerankError),
        (status = 503, description = "Provisioning, model loading, or capacity exhausted", body = crate::openapi::RerankError),
        (status = 504, description = "Result channel closed", body = crate::openapi::RerankError)
    )
)]
pub async fn proxy_rerank(State(state): State<Arc<AppState>>, req: Request) -> Response {
    proxy_rerank_inner(RerankCompatibilityVersion::V1, state, req).await
}

#[utoipa::path(
    post,
    path = "/v2/rerank",
    tag = "inference",
    description = "Cohere v2-compatible text-only subset over SIE's native score primitive. Supported request fields are model, query, string documents, top_n, and the documented SIE options extension. max_tokens_per_doc and priority must be omitted or null; unknown or unsupported fields reject with 400. The adapter rejects partial native results and forwards only authoritative worker-emitted usage.",
    request_body = crate::openapi::RerankV2Request,
    params(
        ("X-SIE-MACHINE-PROFILE" = Option<String>, Header, description = "Preferred GPU or machine profile"),
        ("X-SIE-Pool" = Option<String>, Header, description = "Explicit pool routing override"),
        ("X-SIE-SDK-Version" = Option<String>, Header, description = "Client SDK version for skew warnings")
    ),
    responses(
        (status = 200, description = "Cohere v2-compatible subset response", body = crate::openapi::RerankResponse),
        (status = 400, description = "Invalid or unsupported request", body = crate::openapi::RerankError),
        (status = 401, description = "Missing or invalid bearer token", body = crate::openapi::RerankError),
        (status = 404, description = "Model not found", body = crate::openapi::RerankError),
        (status = 409, description = "Bundle override conflicts with model routing", body = crate::openapi::RerankError),
        (status = 413, description = "Request body too large", body = crate::openapi::RerankError),
        (status = 500, description = "Malformed or partial native score result", body = crate::openapi::RerankError),
        (status = 502, description = "MODEL_LOAD_FAILED", body = crate::openapi::RerankError),
        (status = 503, description = "Provisioning, model loading, or capacity exhausted", body = crate::openapi::RerankError),
        (status = 504, description = "Result channel closed", body = crate::openapi::RerankError)
    )
)]
pub async fn proxy_rerank_v2(State(state): State<Arc<AppState>>, req: Request) -> Response {
    proxy_rerank_inner(RerankCompatibilityVersion::V2, state, req).await
}

async fn proxy_rerank_inner(
    version: RerankCompatibilityVersion,
    state: Arc<AppState>,
    req: Request,
) -> Response {
    check_sdk_version(req.headers());
    // Bounds BOTH the rerank request and the inner `score` reply below, and
    // that symmetry is sound here where it was not for embeddings: a score
    // reply is `{index, relevance_score}` per document, capped at
    // [`MAX_RERANK_DOCUMENTS`] (1000) — tens of KiB, with no per-item vector to
    // amplify. The response is smaller than the request that produced it.
    const MAX: usize = 16 * 1024 * 1024;
    let headers = req.headers().clone();
    let (parts, body) = req.into_parts();
    let body = match to_bytes(body, MAX).await {
        Ok(body) => body,
        Err(error) => {
            let (status, _, message) = request_body_error(&error, MAX);
            return rerank_error(status, message);
        }
    };
    let parsed: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return rerank_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {error}"));
        }
    };
    let normalized = match normalize_rerank_request(&parsed, version) {
        Ok(value) => value,
        Err(message) => return rerank_error(StatusCode::BAD_REQUEST, message),
    };

    let score_body = json!({
        "query": {"text": normalized.query},
        "items": normalized.documents.iter().enumerate().map(|(index, document)| {
            json!({"id": index.to_string(), "text": document})
        }).collect::<Vec<_>>(),
        "options": normalized.options,
    });
    let uri = match compatibility_model_uri("score", &normalized.model) {
        Ok(uri) => uri,
        Err(message) => return rerank_error(StatusCode::BAD_REQUEST, message),
    };
    let score_bytes = match serde_json::to_vec(&score_body) {
        Ok(body) => body,
        Err(error) => {
            return rerank_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("score body: {error}"),
            );
        }
    };

    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .version(parts.version);
    for (name, value) in headers.iter() {
        if is_openai_compat_inner_request_header(name.as_str()) {
            builder = builder.header(name, value);
        }
    }
    builder = builder
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .header(axum::http::header::ACCEPT, "application/json");
    let mut inner = match builder.body(Body::from(score_bytes)) {
        Ok(request) => request,
        Err(_) => {
            return rerank_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "failed to build internal score request",
            );
        }
    };
    *inner.extensions_mut() = parts.extensions;
    inner.extensions_mut().insert(CompatibilityRoute);
    let response = proxy_request(State(state), inner, "score").await;
    if response.status() != StatusCode::OK {
        return translate_inner_rerank_error(response).await;
    }

    // From here the worker has already run and reported its units, so every
    // failure below is the gateway's, exactly as on the embeddings and audio
    // surfaces: the client receives zero rerank results and must not be
    // debited for them. Each arm is marked [`GatewayOwnedFault`].
    let response_headers = response.headers().clone();
    let native: Value = match to_bytes(response.into_body(), MAX).await {
        Ok(body) => match serde_json::from_slice(&body) {
            Ok(value) => value,
            Err(error) => {
                return rerank_translation_fault(
                    "decode_score_response",
                    format!("score response is not valid JSON: {error}"),
                );
            }
        },
        Err(_) => {
            return rerank_translation_fault(
                "read_score_response",
                "failed to read score response body",
            );
        }
    };
    let output = match rerank_response_from_score(
        &native,
        &normalized.documents,
        normalized.top_n,
        normalized.return_documents,
    ) {
        Ok(output) => output,
        Err(message) => return rerank_translation_fault("format_rerank", message),
    };
    let mut output = (StatusCode::OK, Json(output)).into_response();
    for (name, value) in response_headers.iter() {
        if is_openai_compat_forwarded_header(name.as_str()) {
            output.headers_mut().insert(name.clone(), value.clone());
        }
    }
    output
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod governed_bridge_route_tests;

#[cfg(test)]
mod unsupported_operation_tests;

#[cfg(test)]
mod worker_outcome_tests;
