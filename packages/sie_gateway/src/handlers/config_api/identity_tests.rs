//! The config reads judge models for the caller in the request's
//! extensions, not for an empty set. Two callers that the policy treats
//! differently read the same gateway in turn: the list, a model's config and
//! its status. Each answers for its own caller.

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL};
use crate::server::ModelAccessPolicy;
use axum::body::to_bytes;
use serde_json::Value;

/// The caller identity a server-side layer would set.
#[derive(Clone, PartialEq)]
struct Caller(&'static str);

/// Shows `acme/chat` and its profile routes only to the caller `chat-team`.
struct ChatTeamOnly;

impl ModelAccessPolicy for ChatTeamOnly {
    fn visible(&self, resolved_model: &str, ext: &Extensions) -> bool {
        let chat = resolved_model == "acme/chat" || resolved_model.starts_with("acme/chat:");
        !chat || ext.get::<Caller>() == Some(&Caller("chat-team"))
    }
}

fn get_as(uri: &str, caller: &'static str) -> Request {
    let mut request = Request::get(uri).body(Body::empty()).expect("request");
    request.extensions_mut().insert(Caller(caller));
    request
}

async fn status_and_body(response: Response) -> (StatusCode, String) {
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// Whether `caller` finds `acme/chat` in the list, in its config and in its
/// status.
async fn sees_chat(gateway: &TestGateway, caller: &'static str) -> (bool, bool, bool) {
    let (status, body) = status_and_body(
        get_model_configs(
            State(Arc::clone(&gateway.state)),
            get_as("/v1/configs/models", caller),
        )
        .await
        .into_response(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let list: Value = serde_json::from_str(&body).expect("JSON list");
    let listed = list["models"]
        .as_array()
        .expect("models")
        .iter()
        .any(|model| model["model_id"] == "acme/chat");
    let mut found = Vec::new();
    for id in ["acme/chat", "acme/chat/status"] {
        let (status, _) = status_and_body(
            get_model_config_or_status(
                State(Arc::clone(&gateway.state)),
                Path(id.to_string()),
                get_as(&format!("/v1/configs/models/{id}"), caller),
            )
            .await
            .into_response(),
        )
        .await;
        found.push(status == StatusCode::OK);
    }
    (listed, found[0], found[1])
}

#[tokio::test]
async fn each_caller_reads_the_models_the_policy_lets_it_see() {
    let mut gateway = TestGateway::new(&[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL]).await;
    gateway.install_policy(Arc::new(ChatTeamOnly));
    for _ in 0..2 {
        assert_eq!(sees_chat(&gateway, "chat-team").await, (true, true, true));
        assert_eq!(sees_chat(&gateway, "guest").await, (false, false, false));
    }
}
