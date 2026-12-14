//! Pins the governed bundle check on the native generate path and the
//! OpenAI-compatible chat path. Under a generation route policy, an explicit
//! bundle override must name the route's bundle, and the route's bundle must
//! be one the registry resolves for the route's model. A miss on the second
//! check fails closed with the generic route-unavailable answer.

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, LOCAL_LANE};
use axum::body::to_bytes;

/// Governs generation of `acme/chat` on one fixed bundle.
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

async fn gateway(route_bundle: &'static str) -> TestGateway {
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

async fn answer(response: Response) -> (StatusCode, Value) {
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (
        status,
        serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned())),
    )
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
