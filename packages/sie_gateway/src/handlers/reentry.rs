//! What a dialect handler carries from the caller's request into the inner
//! request it re-enters the gateway with, and from the inner answer back.

use axum::http::{header, HeaderMap, HeaderValue};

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

/// The allowlisted headers of `inbound`, with the inner request's own
/// `Content-Type` and a JSON `Accept`.
pub(crate) fn copy_inner_headers(inbound: &HeaderMap, content_type: &'static str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in inbound {
        if is_openai_compat_inner_request_header(name.as_str()) {
            headers.append(name.clone(), value.clone());
        }
    }
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(header::ACCEPT, HeaderValue::from_static("application/json"));
    headers
}

/// Copy the forwarded headers of an inner answer onto the dialect response.
pub(crate) fn copy_native_response_headers(from: &HeaderMap, to: &mut HeaderMap) {
    for (name, value) in from {
        if is_openai_compat_forwarded_header(name.as_str()) {
            to.insert(name.clone(), value.clone());
        }
    }
}
