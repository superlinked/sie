//! What a dialect handler carries from the caller's request into the inner
//! request it re-enters the gateway with, and from the inner answer back.

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, Extensions, HeaderMap, HeaderValue, Method, Uri, Version};

use super::proxy::CompatibilityRoute;
use super::serving_disclosure::{DeferredFallbackFinish, FallbackAttempt};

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
/// `Content-Type`.
fn copy_allowlisted_headers(inbound: &HeaderMap, content_type: &'static str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in inbound {
        if is_openai_compat_inner_request_header(name.as_str()) {
            headers.append(name.clone(), value.clone());
        }
    }
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers
}

/// [`copy_allowlisted_headers`] with a JSON `Accept`.
pub(crate) fn copy_inner_headers(inbound: &HeaderMap, content_type: &'static str) -> HeaderMap {
    let mut headers = copy_allowlisted_headers(inbound, content_type);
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

/// Which route an inner request enters. It decides the [`CompatibilityRoute`]
/// marker and the `Accept` header.
pub(crate) enum InnerRoute {
    /// A native route. The request is marked with [`CompatibilityRoute`] and
    /// asks for JSON.
    Native,
    /// Another dialect's route, which marks its own inner request. The request
    /// asks for JSON.
    Dialect,
    /// The chat completions route. The request is not marked and carries no
    /// `Accept`.
    Chat,
}

/// The request a dialect handler re-enters the gateway with. Every field is
/// the handler's explicit choice.
pub(crate) struct InnerRequest<'a> {
    pub(crate) route: InnerRoute,
    pub(crate) uri: Uri,
    pub(crate) content_type: &'static str,
    /// All of the caller's headers. Only the allowlisted ones are copied.
    pub(crate) caller_headers: &'a HeaderMap,
    pub(crate) version: Version,
    /// All of the caller's extensions, its authenticated identity included,
    /// and any the handler added. Every one is moved.
    pub(crate) extensions: Extensions,
}

impl InnerRequest<'_> {
    /// The `POST` with `body`.
    pub(crate) fn build(self, body: Vec<u8>) -> Request {
        let mut request = Request::new(Body::from(body));
        *request.method_mut() = Method::POST;
        *request.uri_mut() = self.uri;
        *request.version_mut() = self.version;
        *request.headers_mut() = match self.route {
            InnerRoute::Native | InnerRoute::Dialect => {
                copy_inner_headers(self.caller_headers, self.content_type)
            }
            InnerRoute::Chat => copy_allowlisted_headers(self.caller_headers, self.content_type),
        };
        *request.extensions_mut() = self.extensions;
        if matches!(self.route, InnerRoute::Native) {
            request.extensions_mut().insert(CompatibilityRoute);
        }
        request
    }
}

/// Keep the fallback bridge of `inner` open until the dialect handler has
/// checked the native answer. The handler must call `finish` on the attempt.
pub(crate) fn defer_fallback_finish(inner: &mut Request) -> FallbackAttempt {
    let fallback = FallbackAttempt::install(inner);
    inner.extensions_mut().insert(DeferredFallbackFinish);
    fallback
}
