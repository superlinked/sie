//! The pool reads judge pins for the caller in the request's extensions, not
//! for an empty set. Two callers that the policy treats differently read the
//! same gateway in turn, on both routes, and each sees its own pins. Reading
//! leaves the stored pins as they were.

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL};
use crate::server::ModelAccessPolicy;
use axum::body::{to_bytes, Body};
use serde_json::Value;

/// The caller identity a server-side layer would set.
#[derive(Clone, PartialEq)]
struct Caller(&'static str);

/// Shows `acme/chat` only to the caller `chat-team`.
struct ChatTeamOnly;

impl ModelAccessPolicy for ChatTeamOnly {
    fn visible(&self, resolved_model: &str, ext: &Extensions) -> bool {
        resolved_model != "acme/chat" || ext.get::<Caller>() == Some(&Caller("chat-team"))
    }
}

async fn gateway() -> TestGateway {
    let mut gateway = TestGateway::new(&[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL]).await;
    gateway.install_policy(Arc::new(ChatTeamOnly));
    gateway
        .state
        .pool_manager
        .create_pool(
            "eval",
            HashMap::from([("l4".to_string(), 1)]),
            None,
            None,
            0,
            vec!["acme/local".to_string(), "acme/chat".to_string()],
        )
        .await
        .expect("pool");
    gateway
}

fn get_as(uri: &str, caller: &'static str) -> Request {
    let mut request = Request::get(uri).body(Body::empty()).expect("request");
    request.extensions_mut().insert(Caller(caller));
    request
}

async fn json_body(response: axum::response::Response) -> Value {
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    serde_json::from_slice(&bytes).expect("JSON body")
}

/// The pinned models of `eval` that `caller` reads, from the list and from
/// the detail route.
async fn pinned_as(gateway: &TestGateway, caller: &'static str) -> (Value, Value) {
    let list = json_body(
        list_pools(
            State(Arc::clone(&gateway.state)),
            get_as("/v1/pools", caller),
        )
        .await
        .into_response(),
    )
    .await;
    let listed = list["pools"]
        .as_array()
        .expect("pools")
        .iter()
        .find(|pool| pool["spec"]["name"] == "eval")
        .expect("eval listed")["spec"]["pinned_models"]
        .clone();
    let detail = json_body(
        get_pool(
            State(Arc::clone(&gateway.state)),
            Path("eval".to_string()),
            get_as("/v1/pools/eval", caller),
        )
        .await
        .into_response(),
    )
    .await;
    (listed, detail["spec"]["pinned_models"].clone())
}

#[tokio::test]
async fn each_caller_reads_the_pins_the_policy_lets_it_see() {
    let gateway = gateway().await;
    let both = json!(["acme/local", "acme/chat"]);
    let local = json!(["acme/local"]);
    for _ in 0..2 {
        assert_eq!(
            pinned_as(&gateway, "chat-team").await,
            (both.clone(), both.clone())
        );
        assert_eq!(
            pinned_as(&gateway, "guest").await,
            (local.clone(), local.clone())
        );
    }
}
