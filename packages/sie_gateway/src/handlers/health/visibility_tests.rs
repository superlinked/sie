//! The operational routes name only the models the deployment's access policy
//! lets the caller see. A route the gateway lets through without
//! authentication answers as for an anonymous caller, whatever the request
//! carries. With no policy, every model is named.

use super::*;
use crate::handlers::test_support::{
    TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL, LOCAL_LANE,
};
use crate::server::ModelAccessPolicy;
use axum::body::{to_bytes, Body};
use futures_util::StreamExt;
use serde_json::Value;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

/// Marks a caller that may see `acme/chat`, as a deployment's authentication
/// would mark its identity.
#[derive(Clone)]
struct SeesChat;

/// Lets only a caller marked [`SeesChat`] see `acme/chat`.
struct ChatForMarked;

impl ModelAccessPolicy for ChatForMarked {
    fn visible(&self, resolved_model: &str, ext: &Extensions) -> bool {
        resolved_model != "acme/chat" || ext.get::<SeesChat>().is_some()
    }
}

/// How the gateway authenticates the operational routes.
#[derive(Clone, Copy, Debug)]
enum Auth {
    Token,
    ExemptOperational,
    Off,
}

/// A gateway with one worker that loads both models.
async fn gateway(policy: bool, auth: Auth) -> TestGateway {
    let mut gateway = TestGateway::new(&[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL]).await;
    if policy {
        gateway.install_policy(Arc::new(ChatForMarked));
    }
    {
        let state = Arc::get_mut(&mut gateway.state).expect("the gateway state is not shared yet");
        let config = Arc::get_mut(&mut state.config).expect("the gateway config is not shared yet");
        config.auth_mode = match auth {
            Auth::Off => "none".to_string(),
            Auth::Token | Auth::ExemptOperational => "token".to_string(),
        };
        config.auth_exempt_operational = matches!(auth, Auth::ExemptOperational);
    }
    gateway
        .add_worker("both", LOCAL_LANE, &["acme/local", "acme/chat"])
        .await;
    gateway
}

fn get(path: &str, marked: bool) -> Request {
    let mut request = Request::get(path).body(Body::empty()).expect("request");
    if marked {
        request.extensions_mut().insert(SeesChat);
    }
    request
}

async fn health_json(gateway: &TestGateway, marked: bool) -> Value {
    let response = health(State(Arc::clone(&gateway.state)), get("/health", marked))
        .await
        .into_response();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    serde_json::from_slice(&bytes).expect("JSON body")
}

async fn status_page_html(gateway: &TestGateway, marked: bool) -> String {
    let response = status_page(State(Arc::clone(&gateway.state)), get("/", marked))
        .await
        .into_response();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The model names a `/health` or `/ws/cluster-status` body carries: the
/// model list, then each worker's loaded models.
fn named_models(body: &Value) -> (Vec<String>, Vec<String>, i64) {
    let mut listed: Vec<String> = body["models"]
        .as_array()
        .expect("models")
        .iter()
        .map(|model| model["name"].as_str().expect("name").to_string())
        .collect();
    listed.sort();
    let mut loaded: Vec<String> = body["workers"]
        .as_array()
        .expect("workers")
        .iter()
        .flat_map(|worker| worker["loaded_models"].as_array().expect("loaded").clone())
        .map(|model| model.as_str().expect("model").to_string())
        .collect();
    loaded.sort();
    let count = body["cluster"]["models_loaded"].as_i64().expect("count");
    (listed, loaded, count)
}

fn only_local() -> (Vec<String>, Vec<String>, i64) {
    (vec!["acme/local".into()], vec!["acme/local".into()], 1)
}

fn both() -> (Vec<String>, Vec<String>, i64) {
    let both = vec!["acme/chat".to_string(), "acme/local".to_string()];
    (both.clone(), both, 2)
}

#[tokio::test]
async fn health_names_only_the_models_an_authenticated_caller_may_see() {
    let gateway = gateway(true, Auth::Token).await;
    assert_eq!(
        named_models(&health_json(&gateway, false).await),
        only_local()
    );
    assert_eq!(named_models(&health_json(&gateway, true).await), both());
}

#[tokio::test]
async fn an_unauthenticated_operational_read_answers_as_for_an_anonymous_caller() {
    for auth in [Auth::ExemptOperational, Auth::Off] {
        let gateway = gateway(true, auth).await;
        assert_eq!(
            named_models(&health_json(&gateway, true).await),
            only_local(),
            "{auth:?}"
        );
        let ext = caller_view::judged_extensions(&gateway.state, "/ws/cluster-status", &{
            let mut ext = Extensions::new();
            ext.insert(SeesChat);
            ext
        });
        assert_eq!(
            named_models(&cluster_status_message(&gateway.state, &ext).await),
            only_local(),
            "{auth:?}"
        );
    }
}

#[tokio::test]
async fn the_cluster_feed_names_only_the_models_the_caller_may_see() {
    let gateway = gateway(true, Auth::Token).await;
    let path = "/ws/cluster-status";
    let unmarked = caller_view::judged_extensions(&gateway.state, path, &Extensions::new());
    assert_eq!(
        named_models(&cluster_status_message(&gateway.state, &unmarked).await),
        only_local()
    );
    let mut marked = Extensions::new();
    marked.insert(SeesChat);
    let marked = caller_view::judged_extensions(&gateway.state, path, &marked);
    assert_eq!(
        named_models(&cluster_status_message(&gateway.state, &marked).await),
        both()
    );
}

#[tokio::test]
async fn the_status_page_names_only_the_models_the_caller_may_see() {
    let gateway = gateway(true, Auth::Token).await;
    let page = status_page_html(&gateway, false).await;
    assert!(page.contains("acme/local"), "{page}");
    assert!(!page.contains("acme/chat"), "{page}");
    assert!(page.contains("Models loaded: 1"), "{page}");
    assert!(status_page_html(&gateway, true).await.contains("acme/chat"));
}

#[tokio::test]
async fn without_a_policy_every_model_is_named() {
    for auth in [Auth::Token, Auth::ExemptOperational, Auth::Off] {
        let gateway = gateway(false, auth).await;
        assert_eq!(
            named_models(&health_json(&gateway, false).await),
            both(),
            "{auth:?}"
        );
        assert!(status_page_html(&gateway, false)
            .await
            .contains("acme/chat"));
    }
}

/// The first `/ws/cluster-status` frame over a real upgrade, through a layer
/// that marks the caller as a deployment's authentication would.
async fn first_feed_frame(gateway: &TestGateway, marked: bool) -> Value {
    let app = axum::Router::new()
        .route("/ws/cluster-status", axum::routing::get(ws_cluster_status))
        .layer(axum::middleware::from_fn(
            |mut request: Request, next: axum::middleware::Next| async move {
                if request.headers().contains_key("x-test-sees-chat") {
                    request.extensions_mut().insert(SeesChat);
                }
                next.run(request).await
            },
        ))
        .with_state(Arc::clone(&gateway.state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let address = listener.local_addr().expect("address");
    let server = tokio::spawn(async move { axum::serve(listener, app).await });

    let mut request = format!("ws://{address}/ws/cluster-status")
        .into_client_request()
        .expect("request");
    if marked {
        request
            .headers_mut()
            .insert("x-test-sees-chat", "1".parse().expect("header"));
    }
    let (mut socket, _) = tokio_tungstenite::connect_async(request)
        .await
        .expect("upgrade");
    let frame = tokio::time::timeout(Duration::from_secs(5), socket.next())
        .await
        .expect("a frame within 5 s")
        .expect("open socket")
        .expect("frame");
    server.abort();
    serde_json::from_str(frame.to_text().expect("text frame")).expect("JSON frame")
}

#[tokio::test]
async fn the_cluster_feed_judges_the_upgrading_request() {
    let token = gateway(true, Auth::Token).await;
    assert_eq!(
        named_models(&first_feed_frame(&token, false).await),
        only_local()
    );
    assert_eq!(named_models(&first_feed_frame(&token, true).await), both());
    let exempt = gateway(true, Auth::ExemptOperational).await;
    assert_eq!(
        named_models(&first_feed_frame(&exempt, true).await),
        only_local()
    );
}

/// A worker whose numerical inventory observes a profile of each model.
async fn numerical_gateway() -> TestGateway {
    let mut gateway = TestGateway::new(&[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL]).await;
    gateway.install_policy(Arc::new(ChatForMarked));
    {
        let state = Arc::get_mut(&mut gateway.state).expect("the gateway state is not shared yet");
        let config = Arc::get_mut(&mut state.config).expect("the gateway config is not shared yet");
        config.auth_mode = "token".to_string();
    }
    let profile = |model: &str| {
        json!({
            "model_id": model,
            "model_contract_sha256": "c".repeat(64),
            "local_identity": null,
        })
    };
    let inventory = json!({
        "observed_at_unix_ms": 1,
        "children": [{
            "child_index": 0,
            "status": "observed",
            "snapshot": {
                "runtime_instance_id": "9".repeat(64),
                "complete": true,
                "profiles": [profile("acme/local"), profile("acme/chat")],
            },
        }],
    });
    gateway
        .add_numerical_worker(
            "both",
            LOCAL_LANE,
            &["acme/local", "acme/chat"],
            true,
            inventory,
        )
        .await;
    gateway
}

/// The model ids the first worker's numerical inventory observes.
fn observed_models(body: &Value) -> Vec<String> {
    body["workers"][0]["numerical_process_inventory"]["children"][0]["snapshot"]["profiles"]
        .as_array()
        .expect("profiles")
        .iter()
        .map(|profile| profile["model_id"].as_str().expect("model_id").to_string())
        .collect()
}

#[tokio::test]
async fn the_numerical_inventory_observes_only_the_models_the_caller_may_see() {
    let gateway = numerical_gateway().await;
    assert_eq!(
        observed_models(&health_json(&gateway, false).await),
        ["acme/local"]
    );
    assert_eq!(
        observed_models(&health_json(&gateway, true).await),
        ["acme/local", "acme/chat"]
    );
    let ext =
        caller_view::judged_extensions(&gateway.state, "/ws/cluster-status", &Extensions::new());
    assert_eq!(
        observed_models(&cluster_status_message(&gateway.state, &ext).await),
        ["acme/local"]
    );
}
