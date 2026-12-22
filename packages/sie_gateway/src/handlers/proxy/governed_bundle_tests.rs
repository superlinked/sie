//! Pins the governed bundle check on the native generate path and the
//! OpenAI-compatible chat path. Under a generation route policy, an explicit
//! bundle override must name the route's bundle, and the route's bundle must
//! be one the registry resolves for the route's model. A miss on the second
//! check fails closed with the generic route-unavailable answer. The
//! override is checked first, so a conflicting override is a client error
//! even when the route's bundle would also fail.

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, LOCAL_LANE, REMOTE_LANE};
use axum::body::to_bytes;
use axum::http::Method;

/// The exact body of a bundle override that conflicts with the governed
/// route, on both paths.
const CONFLICT_BODY: &str = concat!(
    r#"{"error":{"message":"Bundle override 'default' conflicts with the deployment route for this model","#,
    r#""type":"invalid_request_error","param":"model","code":"invalid_request"}}"#,
);

/// Governs generation of `acme/chat` on one fixed bundle. Its remote route,
/// used only when a request is bridged, is the test gateway's remote lane.
struct FixedBundle(&'static str);

impl crate::server::GenerationRoutePolicy for FixedBundle {
    fn resolve(
        &self,
        customer_model: &str,
        _intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        let (pool, machine_profile, _) = LOCAL_LANE;
        (customer_model == "acme/chat").then(|| GovernedGenerationRoute {
            model: "acme/chat".to_string(),
            bundle: self.0.to_string(),
            pool: pool.to_string(),
            machine_profile: machine_profile.to_string(),
        })
    }

    fn resolve_remote(
        &self,
        customer_model: &str,
        _intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        let (pool, machine_profile, bundle) = REMOTE_LANE;
        (customer_model == "acme/chat").then(|| GovernedGenerationRoute {
            model: "acme/chat:remote".to_string(),
            bundle: bundle.to_string(),
            pool: pool.to_string(),
            machine_profile: machine_profile.to_string(),
        })
    }
}

struct Governs(FixedBundle);

impl ModelAccessPolicy for Governs {
    fn visible(&self, _resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        true
    }

    fn generation_route_policy(&self) -> Option<&dyn crate::server::GenerationRoutePolicy> {
        Some(&self.0)
    }
}

pub(super) async fn gateway(route_bundle: &'static str) -> TestGateway {
    let mut gateway = TestGateway::new(&[HYBRID_GENERATE_MODEL]).await;
    gateway.install_policy(Arc::new(Governs(FixedBundle(route_bundle))));
    gateway.set_request_timeout(0.2);
    gateway
        .add_verified_worker("local", LOCAL_LANE, &["acme/chat"])
        .await;
    gateway
}

fn post(uri: &str, body: &Value) -> Request {
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(body).expect("body")))
        .expect("request")
}

async fn text(response: Response) -> (StatusCode, String) {
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn answer(response: Response) -> (StatusCode, Value) {
    let (status, body) = text(response).await;
    (
        status,
        serde_json::from_str(&body).unwrap_or(Value::String(body)),
    )
}

pub(super) async fn generate_text(gateway: &TestGateway, model: &str) -> (StatusCode, String) {
    let request = post(
        &format!("/v1/generate/{model}"),
        &json!({"prompt": "hello", "max_new_tokens": 4}),
    );
    text(
        proxy_request(State(Arc::clone(&gateway.state)), request, "generate")
            .await
            .into_response(),
    )
    .await
}

pub(super) async fn chat_text(gateway: &TestGateway, model: &str) -> (StatusCode, String) {
    let request = post(
        "/v1/chat/completions",
        &json!({
            "model": model,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        }),
    );
    text(proxy_chat(State(Arc::clone(&gateway.state)), request).await).await
}

async fn generate(gateway: &TestGateway, model: &str) -> (StatusCode, Value) {
    let request = post(
        &format!("/v1/generate/{model}"),
        &json!({"prompt": "hello", "max_new_tokens": 4}),
    );
    answer(
        proxy_request(State(Arc::clone(&gateway.state)), request, "generate")
            .await
            .into_response(),
    )
    .await
}

async fn chat(gateway: &TestGateway, model: &str) -> (StatusCode, Value) {
    let request = post(
        "/v1/chat/completions",
        &json!({
            "model": model,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        }),
    );
    answer(proxy_chat(State(Arc::clone(&gateway.state)), request).await).await
}

/// A route whose bundle the registry does not resolve for the route's model
/// fails closed on both paths with the same 503, before anything is sent.
#[tokio::test]
async fn a_route_bundle_the_registry_rejects_fails_closed_on_both_paths() {
    let gateway = gateway("missing-bundle").await;
    let expected = json!({
        "error": {
            "message": "Generation route is unavailable for this deployment",
            "type": "server_error",
            "param": null,
            "code": "transport_failure",
        }
    });

    let (status, body) = generate(&gateway, "acme/chat").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body, expected);

    let (status, body) = chat(&gateway, "acme/chat").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body, expected);

    assert!(gateway.dispatcher.dispatched().is_empty());
}

/// An explicit override that names the route's own bundle is accepted, and
/// both paths dispatch on the governed lane.
#[tokio::test]
async fn an_override_naming_the_route_bundle_is_accepted_on_both_paths() {
    let gateway = gateway("default").await;

    let (status, body) = generate(&gateway, "default:/acme/chat").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = chat(&gateway, "default:/acme/chat").await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (pool, machine_profile, bundle) = LOCAL_LANE;
    let lanes: Vec<(String, String, String, String)> = gateway
        .dispatcher
        .dispatched()
        .into_iter()
        .map(|work| (work.pool, work.machine_profile, work.bundle, work.model))
        .collect();
    let governed = (
        pool.to_string(),
        machine_profile.to_string(),
        bundle.to_string(),
        "acme/chat".to_string(),
    );
    assert_eq!(lanes, vec![governed.clone(), governed]);
}

/// A bundle override that names another bundle than the governed route's is
/// a 400 with one exact body on both paths, and nothing is sent.
#[tokio::test]
async fn a_conflicting_override_gets_the_exact_400_on_both_paths() {
    let gateway = gateway("remote").await;

    let native = generate_text(&gateway, "default:/acme/chat").await;
    assert_eq!(native, (StatusCode::BAD_REQUEST, CONFLICT_BODY.to_string()));
    let compatible = chat_text(&gateway, "default:/acme/chat").await;
    assert_eq!(
        compatible,
        (StatusCode::BAD_REQUEST, CONFLICT_BODY.to_string())
    );
    assert!(gateway.dispatcher.dispatched().is_empty());
}

/// The override is checked before the registry. A conflicting override on a
/// route whose bundle the registry also rejects is the client's 400, not the
/// deployment's 503.
#[tokio::test]
async fn a_conflicting_override_wins_over_a_rejected_route_bundle_on_both_paths() {
    let gateway = gateway("missing-bundle").await;

    let native = generate_text(&gateway, "default:/acme/chat").await;
    assert_eq!(native, (StatusCode::BAD_REQUEST, CONFLICT_BODY.to_string()));
    let compatible = chat_text(&gateway, "default:/acme/chat").await;
    assert_eq!(
        compatible,
        (StatusCode::BAD_REQUEST, CONFLICT_BODY.to_string())
    );
    assert!(gateway.dispatcher.dispatched().is_empty());
}

/// A bridged chat request checks the override against the governed remote
/// route too. Neither bridge planner bridges a request with an explicit
/// bundle, so no HTTP request reaches this arm with one today. The pin calls
/// the resolver with a planted bridge, so the arm stays guarded if a planner
/// ever does.
#[tokio::test]
async fn a_bridged_request_checks_the_override_against_the_remote_route() {
    let config = format!(
        "{HYBRID_GENERATE_MODEL}\nrouting:\n  policy: fallback\n  fallback_profile: remote\n"
    );
    let mut gateway = TestGateway::new(&[&config]).await;
    gateway.install_policy(Arc::new(Governs(FixedBundle("default"))));
    let plan = gateway
        .state
        .model_registry
        .remote_fallback_plan("acme/chat", FallbackTrigger::Provisioning)
        .expect("remote plan");
    let mut ext = axum::http::Extensions::new();
    ext.insert(RemoteFallbackOverride(plan));

    let result = resolve_generation_route(
        &gateway.state,
        &HeaderMap::new(),
        "default",
        "default:/acme/chat",
        "acme/chat",
        "acme/chat",
        GenerationRequestIntent::Default,
        "default",
        &ext,
        true,
        (4, "max_tokens"),
        None,
    )
    .await;
    let Err(response) = result else {
        panic!("a conflicting override on a bridged request must be refused");
    };
    assert_eq!(
        text(response).await,
        (StatusCode::BAD_REQUEST, CONFLICT_BODY.to_string())
    );
    assert!(gateway.dispatcher.dispatched().is_empty());
}
