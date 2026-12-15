//! Pins the pool routes' answer for a pool name they do not hold. The answer
//! repeats at most the first 64 characters of the name from the path.

use super::*;
use crate::handlers::test_support::{TestGateway, LOCAL_ENCODE_MODEL};
use axum::body::to_bytes;
use axum::response::Response;
use serde_json::Value;

/// The pool routes that answer `404` for an unknown pool.
#[derive(Clone, Copy, Debug)]
enum Route {
    Get,
    Renew,
    Delete,
}

const ROUTES: [Route; 3] = [Route::Get, Route::Renew, Route::Delete];

/// The status and body `route` answers for the pool `name`.
async fn answer(route: Route, name: &str) -> (StatusCode, Value) {
    let gateway = TestGateway::new(&[LOCAL_ENCODE_MODEL]).await;
    let (state, name) = (State(Arc::clone(&gateway.state)), Path(name.to_string()));
    let response: Response = match route {
        Route::Get => get_pool(state, name, Request::default())
            .await
            .into_response(),
        Route::Renew => renew_pool(state, name).await.into_response(),
        Route::Delete => delete_pool(state, name).await.into_response(),
    };
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (status, serde_json::from_slice(&bytes).expect("JSON body"))
}

fn not_found(shown: &str) -> Value {
    json!({"detail": {"code": "POOL_NOT_FOUND", "message": format!("Pool '{shown}' not found")}})
}

#[tokio::test]
async fn an_unknown_pool_is_repeated_whole_when_short() {
    for route in ROUTES {
        let (status, body) = answer(route, "zz-short").await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{route:?}");
        assert_eq!(body, not_found("zz-short"), "{route:?}");
    }
}

#[tokio::test]
async fn an_unknown_pool_is_repeated_up_to_64_characters() {
    let name = format!("{}{}", "a".repeat(64), "b".repeat(200));
    for route in ROUTES {
        let (status, body) = answer(route, &name).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{route:?}");
        assert_eq!(body, not_found(&"a".repeat(64)), "{route:?}");
    }
}

/// The refusal of the pool name `name` at creation.
async fn invalid_name(name: &str) -> String {
    let gateway = TestGateway::new(&[LOCAL_ENCODE_MODEL]).await;
    match gateway
        .state
        .pool_manager
        .create_pool(name, HashMap::new(), None, None, 0, Vec::new())
        .await
    {
        Ok(_) => panic!("{name} was accepted as a pool name"),
        Err(error) => error.to_string(),
    }
}

#[tokio::test]
async fn an_invalid_pool_name_is_repeated_whole_when_short() {
    assert!(invalid_name("bad name").await.contains("'bad name'"));
}

#[tokio::test]
async fn an_invalid_pool_name_is_cut_at_64_characters() {
    for unit in ["p", "é"] {
        let message = invalid_name(&unit.repeat(200)).await;
        assert!(
            message.contains(&format!("'{}'", unit.repeat(64))),
            "{message}"
        );
    }
}
