//! What a dialect handler carries from the caller's request into the inner
//! request it re-enters the gateway with, and from the inner answer back.

use axum::http::{header, HeaderMap, HeaderValue};

use super::proxy::{is_openai_compat_forwarded_header, is_openai_compat_inner_request_header};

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
