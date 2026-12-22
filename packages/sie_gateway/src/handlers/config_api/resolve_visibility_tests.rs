//! `POST /v1/configs/resolve` takes the admin token when the gateway
//! authenticates, and its operators see every model. When the gateway lets the
//! request through without authenticating it, the deployment's access policy
//! judges it as an anonymous caller, so a model hidden from that caller
//! resolves exactly as an id the registry does not hold.

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL};
use crate::server::ModelAccessPolicy;
use axum::body::to_bytes;
use axum::routing::post;
use axum::Router;
use tower::ServiceExt;

/// Hides `acme/chat` from every caller.
struct HidesChat;

impl ModelAccessPolicy for HidesChat {
    fn visible(&self, resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        resolved_model != "acme/chat"
    }
}

/// A gateway that holds `acme/local` and, when `with_chat`, `acme/chat`,
/// with `auth_mode`.
async fn gateway(with_chat: bool, hides_chat: bool, auth_mode: &str) -> TestGateway {
    let models: &[&str] = if with_chat {
        &[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL]
    } else {
        &[LOCAL_ENCODE_MODEL]
    };
    let mut gateway = TestGateway::new(models).await;
    if hides_chat {
        gateway.install_policy(Arc::new(HidesChat));
    }
    let state = Arc::get_mut(&mut gateway.state).expect("the gateway state is not shared yet");
    Arc::get_mut(&mut state.config)
        .expect("the gateway config is not shared yet")
        .auth_mode = auth_mode.to_string();
    gateway
}

/// The status and body `POST /v1/configs/resolve` answers for `model`.
async fn resolve(gateway: &TestGateway, model: &str) -> (StatusCode, String) {
    let app = Router::new()
        .route("/v1/configs/resolve", post(resolve_config))
        .with_state(Arc::clone(&gateway.state));
    let request = Request::post("/v1/configs/resolve")
        .header("content-type", "application/json")
        .body(Body::from(json!({ "model": model }).to_string()))
        .expect("request");
    let response = app.oneshot(request).await.expect("response");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

#[tokio::test]
async fn without_authentication_a_hidden_model_resolves_as_a_missing_one() {
    let hidden = gateway(true, true, "none").await;
    let missing = gateway(false, false, "none").await;
    for id in ["acme/chat", "Acme/Chat"] {
        let answer = resolve(&hidden, id).await;
        assert_eq!(answer.0, StatusCode::NOT_FOUND, "{id}: {}", answer.1);
        assert_eq!(answer, resolve(&missing, id).await, "{id}");
    }
}

#[tokio::test]
async fn with_authentication_the_admin_resolves_every_model() {
    let hidden = gateway(true, true, "token").await;
    let unfiltered = gateway(true, false, "token").await;
    let answer = resolve(&hidden, "acme/chat").await;
    assert_eq!(answer.0, StatusCode::OK, "{}", answer.1);
    assert_eq!(answer, resolve(&unfiltered, "acme/chat").await);
}

#[tokio::test]
async fn without_authentication_a_visible_model_resolves_as_without_a_policy() {
    let filtered = gateway(true, true, "none").await;
    let unfiltered = gateway(true, false, "none").await;
    let answer = resolve(&filtered, "acme/local").await;
    assert_eq!(answer.0, StatusCode::OK, "{}", answer.1);
    assert_eq!(answer, resolve(&unfiltered, "acme/local").await);
}
