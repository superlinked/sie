//! A batch whose every item the worker refuses with `INVALID_INPUT` answers
//! with the status the unary table gives `INVALID_INPUT`, and the first
//! item's message.

use super::*;
use crate::handlers::test_support::{TestGateway, LOCAL_ENCODE_MODEL, LOCAL_LANE};
use axum::body::to_bytes;

#[tokio::test]
async fn a_batch_refused_as_invalid_input_answers_with_the_table_status() {
    let gateway = TestGateway::new(&[LOCAL_ENCODE_MODEL]).await;
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &["acme/local"])
        .await;
    gateway
        .dispatcher
        .fail_encode_item(0, INVALID_INPUT_ERROR_CODE, "the first item is empty");
    gateway
        .dispatcher
        .fail_encode_item(1, INVALID_INPUT_ERROR_CODE, "the second item is empty");
    let request = Request::post("/v1/encode/acme/local")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"items": [{"text": "a"}, {"text": "b"}]}).to_string(),
        ))
        .expect("request");
    let response = proxy_request(State(Arc::clone(&gateway.state)), request, "encode")
        .await
        .into_response();

    let (table_status, table_code) =
        unary_terminal_client_error(INVALID_INPUT_ERROR_CODE).expect("a terminal client error");
    assert_eq!(response.status(), table_status);
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        response
            .headers()
            .get("x-sie-error-code")
            .and_then(|value| value.to_str().ok()),
        Some(table_code)
    );
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    assert_eq!(
        String::from_utf8_lossy(&bytes),
        json!({"detail": {"code": "INVALID_INPUT", "message": "the first item is empty"}})
            .to_string()
    );
}
