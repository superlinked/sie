//! `/v1/generate/{model}` refuses a model path that holds `/` and repeats the
//! path and its `__` form. Each is cut to its first 64 characters, counted in
//! characters, so a multibyte path is cut whole.

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL};
use axum::body::{to_bytes, Body};

/// The message of the refusal of the model path `encoded`, as sent.
async fn refusal(encoded: &str) -> String {
    let gateway = TestGateway::new(&[HYBRID_GENERATE_MODEL]).await;
    let request = Request::post(format!("/v1/generate/{encoded}"))
        .header("content-type", "application/json")
        .body(Body::from(r#"{"prompt": "hi"}"#))
        .expect("request");
    let response = proxy_generate(State(Arc::clone(&gateway.state)), request)
        .await
        .into_response();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = to_bytes(response.into_body(), 1 << 22).await.expect("body");
    let body: Value = serde_json::from_slice(&bytes).expect("JSON body");
    body["error"]["message"]
        .as_str()
        .expect("message")
        .to_string()
}

fn first_64(text: &str) -> String {
    text.chars().take(64).collect()
}

#[tokio::test]
async fn a_short_slash_path_is_repeated_whole() {
    let message = refusal("acme/short").await;
    assert_eq!(
        message,
        "model path 'acme/short' uses HuggingFace-style slashes; use the SIE-safe ID \
         'acme__short' instead (double-underscore separator)"
    );
}

#[tokio::test]
async fn a_long_slash_path_is_cut_at_64_characters() {
    for (unit, encoded_unit) in [("k", "k"), ("é", "%C3%A9")] {
        let message = refusal(&format!("acme/{}", encoded_unit.repeat(10_000))).await;
        let long = unit.repeat(10_000);
        let (path, safe) = (
            first_64(&format!("acme/{long}")),
            first_64(&format!("acme__{long}")),
        );
        assert_eq!(
            message,
            format!(
                "model path '{path}' uses HuggingFace-style slashes; use the SIE-safe ID \
                 '{safe}' instead (double-underscore separator)"
            ),
            "{unit}"
        );
    }
}
