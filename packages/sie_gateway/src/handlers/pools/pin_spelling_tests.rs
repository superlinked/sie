//! A pool's pins are stored as written. A static pool can name a model by an
//! alias or by another spelling of its id, while the access policy judges
//! the canonical id, as the inference routes and `POST /v1/configs/resolve`
//! pass it. The pool reads resolve each pin the same way before they ask
//! the policy, so no spelling of a hidden model is named.

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL};
use crate::server::ModelAccessPolicy;
use axum::body::{to_bytes, Body};
use serde_json::Value;

/// Hides `acme/chat`, judged by its canonical id.
struct HidesChat;

impl ModelAccessPolicy for HidesChat {
    fn visible(&self, resolved_model: &str, _ext: &Extensions) -> bool {
        resolved_model != "acme/chat"
    }
}

/// The spellings of `acme/chat` a pool can pin: an alias, an alias with a
/// profile, another case, the double-underscore form and a bundle spec.
const HIDDEN_SPELLINGS: [&str; 5] = [
    "friendly-chat",
    "friendly-chat:fast",
    "ACME/CHAT",
    "acme__chat",
    "somebundle:/acme/chat",
];

/// A gateway that registers `models`, with the alias `friendly-chat` for
/// `acme/chat`, and the pool `eval`, which pins `pins`.
async fn gateway_pinning(models: &[&str], hides_chat: bool, pins: &[&str]) -> TestGateway {
    let mut gateway = TestGateway::new(models).await;
    gateway.add_model_alias("friendly-chat", "acme/chat");
    if hides_chat {
        gateway.install_policy(Arc::new(HidesChat));
    }
    let pins = pins.iter().map(|pin| pin.to_string()).collect();
    gateway
        .state
        .pool_manager
        .create_pool(
            "eval",
            HashMap::from([("l4".to_string(), 1)]),
            None,
            None,
            0,
            pins,
        )
        .await
        .expect("pool");
    gateway
}

/// A gateway with both models, whose pool `eval` pins `acme/local` and each
/// spelling of `acme/chat`.
async fn gateway(hides_chat: bool) -> TestGateway {
    let pins: Vec<&str> = std::iter::once("acme/local")
        .chain(HIDDEN_SPELLINGS)
        .collect();
    gateway_pinning(
        &[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL],
        hides_chat,
        &pins,
    )
    .await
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
async fn no_spelling_of_a_hidden_pinned_model_is_named() {
    let (listed, detail) = pinned(&gateway(true).await).await;
    assert_eq!(listed, json!(["acme/local"]));
    assert_eq!(detail, json!(["acme/local"]));
}

#[tokio::test]
async fn without_a_policy_each_pin_is_named_as_written() {
    let (listed, detail) = pinned(&gateway(false).await).await;
    let mut every = vec!["acme/local"];
    every.extend(HIDDEN_SPELLINGS);
    assert_eq!(listed, json!(every));
    assert_eq!(detail, json!(every));
}

/// A pin that resolves to no registered model is left out under a policy,
/// whatever its text names, rather than judged as written.
#[tokio::test]
async fn a_pin_that_resolves_to_no_model_is_left_out() {
    let pins = ["acme/local", "acme/chat:typo", "acme/local:typo"];
    let gateway = gateway_pinning(&[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL], true, &pins).await;
    let (listed, detail) = pinned(&gateway).await;
    assert_eq!(listed, json!(["acme/local"]));
    assert_eq!(detail, json!(["acme/local"]));
}

/// Before the registry holds any model, a policy leaves every pin out. With
/// no policy, each pin is named as written.
#[tokio::test]
async fn before_the_registry_loads_every_pin_is_left_out_under_a_policy() {
    let pins = ["acme/local", "acme/chat"];
    // A pool with no pin to name leaves `pinned_models` out of its spec.
    let (listed, detail) = pinned(&gateway_pinning(&[], true, &pins).await).await;
    assert_eq!(listed, Value::Null);
    assert_eq!(detail, Value::Null);
    let (listed, detail) = pinned(&gateway_pinning(&[], false, &pins).await).await;
    assert_eq!(listed, json!(pins));
    assert_eq!(detail, json!(pins));
}
