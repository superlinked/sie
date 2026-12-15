//! The pool reads name only the pinned models the deployment's access policy
//! lets the caller see, as `/v1/models` lists them. With no policy, a pool
//! names every pinned model.

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL};
use crate::server::ModelAccessPolicy;
use axum::body::{to_bytes, Body};
use serde_json::Value;

/// Hides `acme/chat`.
struct HidesChat;

impl ModelAccessPolicy for HidesChat {
    fn visible(&self, resolved_model: &str, _ext: &Extensions) -> bool {
        resolved_model != "acme/chat"
    }
}

/// A gateway with the pool `eval`, which pins both models.
async fn gateway(hides_chat: bool) -> TestGateway {
    let mut gateway = TestGateway::new(&[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL]).await;
    if hides_chat {
        gateway.install_policy(Arc::new(HidesChat));
    }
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

fn get(uri: &str) -> Request {
    Request::get(uri).body(Body::empty()).expect("request")
}

async fn json_body(response: axum::response::Response) -> Value {
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    serde_json::from_slice(&bytes).expect("JSON body")
}

/// The pinned models of `eval`, from the list and from the detail route.
async fn pinned(gateway: &TestGateway) -> (Value, Value) {
    let list = json_body(
        list_pools(State(Arc::clone(&gateway.state)), get("/v1/pools"))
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
            get("/v1/pools/eval"),
        )
        .await
        .into_response(),
    )
    .await;
    (listed, detail["spec"]["pinned_models"].clone())
}

#[tokio::test]
async fn a_pool_leaves_out_a_hidden_pinned_model() {
    let (listed, detail) = pinned(&gateway(true).await).await;
    assert_eq!(listed, json!(["acme/local"]));
    assert_eq!(detail, json!(["acme/local"]));
}

#[tokio::test]
async fn without_a_policy_a_pool_names_every_pinned_model() {
    let (listed, detail) = pinned(&gateway(false).await).await;
    assert_eq!(listed, json!(["acme/local", "acme/chat"]));
    assert_eq!(detail, json!(["acme/local", "acme/chat"]));
}
