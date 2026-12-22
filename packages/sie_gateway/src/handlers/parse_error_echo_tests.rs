//! A refused JSON body of `POST /v1/pools` or `POST /v1/configs/resolve`
//! repeats the parser's error text. Serde quotes a string it did not expect
//! whole, and names every map key on the path to the error, so the text can
//! carry a caller value of any length. The text is cut after its first 256
//! characters and ended with `…`. A shorter text, its status and its content
//! type are unchanged.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::extract::Request;
use axum::http::{header, StatusCode};
use serde_json::json;
use tower::ServiceExt;

use crate::handlers::test_support::{TestGateway, LOCAL_ENCODE_MODEL};
use crate::server::create_router;

const LONG: usize = 10 * 1024;

async fn send(request: Request) -> (StatusCode, Option<String>, String) {
    let gateway = TestGateway::new(&[LOCAL_ENCODE_MODEL]).await;
    let router = create_router(
        Arc::clone(&gateway.state),
        Arc::clone(&gateway.state.config),
    );
    let response = router.oneshot(request).await.expect("response");
    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .map(|value| value.to_str().expect("content type").to_string());
    let body = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (
        status,
        content_type,
        String::from_utf8(body.to_vec()).expect("UTF-8 body"),
    )
}

fn post_json(uri: &str, body: String) -> Request {
    Request::post(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .expect("request")
}

/// `text` is the cut form of a longer text that starts with `head`.
fn assert_cut(text: &str, head: &str) {
    assert_eq!(text.chars().count(), 257, "{text}");
    assert!(text.ends_with('…'), "{text}");
    assert!(text.starts_with(head), "{text}");
}

const TEXT_PLAIN: &str = "text/plain; charset=utf-8";

#[tokio::test]
async fn a_long_string_of_the_wrong_type_is_cut() {
    let body = json!({"name": "eval", "gpus": "A".repeat(LONG)}).to_string();
    let (status, content_type, text) = send(post_json("/v1/pools", body)).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(content_type.as_deref(), Some(TEXT_PLAIN));
    assert_cut(
        &text,
        "Failed to deserialize the JSON body into the target type: gpus: invalid type: string \"AAAA",
    );
}

#[tokio::test]
async fn a_long_map_key_on_the_path_is_cut() {
    let body = json!({"name": "eval", "gpus": {"K".repeat(LONG): "one"}}).to_string();
    let (status, content_type, text) = send(post_json("/v1/pools", body)).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(content_type.as_deref(), Some(TEXT_PLAIN));
    assert_cut(
        &text,
        "Failed to deserialize the JSON body into the target type: gpus.KKKK",
    );
}

#[tokio::test]
async fn a_long_key_before_a_syntax_error_is_cut() {
    let body = format!(r#"{{"model": "acme/local", "{}": [1,}}"#, "K".repeat(LONG));
    let (status, content_type, text) = send(post_json("/v1/configs/resolve", body)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(content_type.as_deref(), Some(TEXT_PLAIN));
    assert_cut(&text, "Failed to parse the request body as JSON: KKKK");
}

#[tokio::test]
async fn a_short_error_text_is_repeated_whole() {
    let body = json!({"name": "eval", "gpus": "l4"}).to_string();
    let (status, content_type, text) = send(post_json("/v1/pools", body)).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(content_type.as_deref(), Some(TEXT_PLAIN));
    assert_eq!(
        text,
        "Failed to deserialize the JSON body into the target type: gpus: invalid type: \
         string \"l4\", expected a map at line 1 column 26"
    );

    let (status, _, text) = send(post_json("/v1/configs/resolve", "{\"model\": 1}".into())).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        text,
        "Failed to deserialize the JSON body into the target type: model: invalid type: \
         integer `1`, expected a string at line 1 column 11"
    );
}

#[tokio::test]
async fn a_body_without_the_json_content_type_is_refused_as_before() {
    let request = Request::post("/v1/pools")
        .body(Body::from(json!({"name": "eval"}).to_string()))
        .expect("request");
    let (status, content_type, text) = send(request).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(content_type.as_deref(), Some(TEXT_PLAIN));
    assert_eq!(
        text,
        "Expected request with `Content-Type: application/json`"
    );
}

/// A path parameter is a `String`, so its only refusal is invalid UTF-8,
/// which names the parameter and not the value.
#[tokio::test]
async fn a_path_parameter_refusal_names_only_the_parameter() {
    let uri = format!("/v1/pools/{}", "%FF".repeat(LONG / 3));
    let request = Request::get(uri).body(Body::empty()).expect("request");
    let (status, _, text) = send(request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(text, "Invalid URL: Invalid UTF-8 in `name`");
}
