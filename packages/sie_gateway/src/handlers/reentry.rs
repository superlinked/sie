//! What a dialect handler carries from the caller's request into the inner
//! request it re-enters the gateway with, and from the inner answer back.

use axum::body::Body;
use axum::extract::Request;
use axum::http::{
    header, Extensions, HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, Version,
};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{Map, Value};

use super::proxy::{
    buffer_compat_response_body, failed_input_response, CompatResponseBody, CompatibilityRoute,
};
use super::serving_disclosure::{DeferredFallbackFinish, FallbackAttempt};
use crate::http_error::GatewayOwnedFault;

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

/// Why the body of an inner `200` is not JSON the handler can translate. It is
/// not a response, so each dialect must say what it answers.
pub(crate) enum UnreadAnswer {
    /// Over the bound of [`buffer_compat_response_body`], with the size if the
    /// body announced one.
    TooLarge {
        observed: Option<u64>,
    },
    Unreadable,
    NotJson(serde_json::Error),
}

/// Buffer the body of an inner `200`, up to the bound, and decode it.
pub(crate) async fn read_inner_answer(body: Body) -> Result<Value, UnreadAnswer> {
    match buffer_compat_response_body(body).await {
        CompatResponseBody::Buffered(bytes) => {
            serde_json::from_slice(&bytes).map_err(UnreadAnswer::NotJson)
        }
        CompatResponseBody::TooLarge { observed } => Err(UnreadAnswer::TooLarge { observed }),
        CompatResponseBody::Unreadable => Err(UnreadAnswer::Unreadable),
    }
}

/// `X-SIE-Input-Truncated: true` on a `/v1/embeddings` answer means at least
/// one input was longer than the model's input window and was cut to fit. The
/// OpenAI body has no field for it. The native encode answer reports the same
/// fact per item as `truncated: true`.
const INPUT_TRUNCATED_HEADER: HeaderName = HeaderName::from_static("x-sie-input-truncated");

/// An inner `200` translated for the client. It is always a `200` and carries
/// only the forwarded headers and, when set, [`INPUT_TRUNCATED_HEADER`].
pub(crate) struct Delivered {
    headers: HeaderMap,
    body: Value,
}

impl Delivered {
    /// `body` with the forwarded headers of the inner answer.
    pub(crate) fn new(inner_headers: &HeaderMap, body: Value) -> Self {
        let mut headers = HeaderMap::new();
        copy_native_response_headers(inner_headers, &mut headers);
        Self { headers, body }
    }

    /// Report that at least one input was cut to the model's input window.
    pub(crate) fn with_input_truncated(mut self) -> Self {
        self.headers
            .insert(INPUT_TRUNCATED_HEADER, HeaderValue::from_static("true"));
        self
    }
}

impl IntoResponse for Delivered {
    fn into_response(self) -> Response {
        (StatusCode::OK, self.headers, Json(self.body)).into_response()
    }
}

/// The refusal a client gets in place of an inner `200`.
///
/// The worker has run and its units are metered, so a refusal without
/// [`GatewayOwnedFault`] charges the caller in full for a result it never got.
/// The response is private and only the two constructors build one.
/// `gateway_fault` always adds the marker.
pub(crate) struct Undelivered(Box<Response>);

impl Undelivered {
    /// The gateway could not read or translate the answer. `refusal` is marked
    /// with `stage`.
    pub(crate) fn gateway_fault(stage: &'static str, refusal: Response) -> Self {
        Self(Box::new(GatewayOwnedFault::new(stage).mark(refusal)))
    }

    /// The worker itself failed the input `param`, with the item's `error`.
    /// This is the one refusal without the marker, so `error` must come from
    /// `failed_input` in `proxy.rs`, which passes over items the worker
    /// delivered and the gateway could not decode.
    pub(crate) fn failed_input(param: &str, error: &Map<String, Value>) -> Self {
        Self(Box::new(failed_input_response(param, error)))
    }
}

/// Read access only: a refusal cannot lose its marker.
impl std::ops::Deref for Undelivered {
    type Target = Response;

    fn deref(&self) -> &Response {
        &self.0
    }
}

impl IntoResponse for Undelivered {
    fn into_response(self) -> Response {
        *self.0
    }
}
