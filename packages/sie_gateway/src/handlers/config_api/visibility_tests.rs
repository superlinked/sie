//! The config read routes answer a caller only about the models the
//! deployment's access policy lets that caller see, as `/v1/models` does. A
//! hidden model is left out of the list, and reading its config or its
//! readiness answers exactly what an id the registry does not hold answers.
//! A visible model reads the same as with no policy.

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL};
use crate::server::ModelAccessPolicy;
use axum::body::to_bytes;
use serde_json::Value;

/// Hides `acme/chat` and every profile route of it.
struct HidesChat;

impl ModelAccessPolicy for HidesChat {
    fn visible(&self, resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        resolved_model != "acme/chat" && !resolved_model.starts_with("acme/chat:")
    }
}

/// A gateway that holds `acme/local` and, when `with_chat`, `acme/chat`.
async fn gateway(with_chat: bool, hides_chat: bool) -> TestGateway {
    let models: &[&str] = if with_chat {
        &[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL]
    } else {
        &[LOCAL_ENCODE_MODEL]
    };
    let mut gateway = TestGateway::new(models).await;
    if hides_chat {
        gateway.install_policy(Arc::new(HidesChat));
    }
    gateway
}

fn get(uri: &str) -> Request {
    Request::get(uri).body(Body::empty()).expect("request")
}

async fn read(response: Response) -> (StatusCode, String, String) {
    let status = response.status();
    let content_type = response
        .headers()
        .get("content-type")
        .map(|value| value.to_str().expect("ascii").to_string())
        .unwrap_or_default();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (
        status,
        content_type,
        String::from_utf8_lossy(&bytes).into_owned(),
    )
}

async fn list(gateway: &TestGateway) -> (StatusCode, String, String) {
    let response = get_model_configs(State(Arc::clone(&gateway.state)), get("/v1/configs/models"))
        .await
        .into_response();
    read(response).await
}

/// `GET /v1/configs/models/{id}`, where `id` may end in `/status`.
async fn model(gateway: &TestGateway, id: &str) -> (StatusCode, String, String) {
    let request = get(&format!("/v1/configs/models/{id}"));
    let response = get_model_config_or_status(
        State(Arc::clone(&gateway.state)),
        Path(id.to_string()),
        request,
    )
    .await;
    read(response).await
}

fn listed_ids(body: &str) -> Vec<String> {
    let body: Value = serde_json::from_str(body).expect("JSON list");
    body["models"]
        .as_array()
        .expect("models")
        .iter()
        .map(|model| model["model_id"].as_str().expect("model_id").to_string())
        .collect()
}

#[tokio::test]
async fn the_list_leaves_out_a_hidden_model() {
    let (status, _, body) = list(&gateway(true, true).await).await;
    assert_eq!(status, StatusCode::OK);
    let ids = listed_ids(&body);
    assert!(ids.contains(&"acme/local".to_string()), "{ids:?}");
    assert!(ids.iter().all(|id| !id.starts_with("acme/chat")), "{ids:?}");
}

#[tokio::test]
async fn the_list_reads_as_if_the_hidden_model_were_missing() {
    assert_eq!(
        list(&gateway(true, true).await).await,
        list(&gateway(false, false).await).await
    );
}

#[tokio::test]
async fn a_hidden_model_reads_as_a_missing_one() {
    for id in ["acme/chat", "acme/chat/status", "Acme/Chat/status"] {
        let hidden = model(&gateway(true, true).await, id).await;
        let missing = model(&gateway(false, false).await, id).await;
        assert_eq!(hidden.0, StatusCode::NOT_FOUND, "{id}");
        assert_eq!(hidden, missing, "{id}");
    }
}

#[tokio::test]
async fn a_visible_model_reads_as_without_a_policy() {
    let (with_policy, without) = (gateway(true, true).await, gateway(true, false).await);
    for id in ["acme/local", "acme/local/status"] {
        let shown = model(&with_policy, id).await;
        assert_eq!(shown.0, StatusCode::OK, "{id}");
        assert_eq!(shown, model(&without, id).await, "{id}");
    }
    assert_eq!(
        listed_ids(&list(&with_policy).await.2),
        listed_ids(&list(&gateway(false, false).await).await.2)
    );
}
