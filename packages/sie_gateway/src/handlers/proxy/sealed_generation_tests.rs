//! Grammars and tools for a model the access policy serves from a sealed lane.
//! No catalog entry describes such a model, so the policy names what it can do.

use std::sync::Mutex;

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, REMOTE_LANE};
use crate::server::SealedGenerationFuture;
use axum::http::{header, Method};

const SEALED: &str = "org-1/chat";
/// [`SEALED`] as the native route spells it.
const SEALED_PATH: &str = "org-1__chat";

/// What the policy knows about the output controls of its sealed models.
#[derive(Clone, Copy)]
enum Lookup {
    Unknown,
    Known(&'static [&'static str], bool),
    Failed,
}

/// Serves [`SEALED`] from a sealed lane and hides `org-9/`. Records every model
/// it is asked the output controls of.
struct SealingPolicy {
    lookup: Lookup,
    asked: Mutex<Vec<String>>,
}

impl ModelAccessPolicy for SealingPolicy {
    fn visible(&self, resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        !resolved_model.starts_with("org-9/")
    }

    fn sealed_route(
        &self,
        resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<SealedRoute> {
        let (pool, machine_profile, bundle) = REMOTE_LANE;
        [SEALED, SEALED_PATH]
            .contains(&resolved_model)
            .then(|| SealedRoute {
                engine: "sealed".to_string(),
                bundle: bundle.to_string(),
                pool: pool.to_string(),
                machine_profile: machine_profile.to_string(),
            })
    }

    fn sealed_generation<'a>(
        &'a self,
        resolved_model: &'a str,
        _ext: &'a axum::http::Extensions,
    ) -> SealedGenerationFuture<'a> {
        self.asked.lock().unwrap().push(resolved_model.to_string());
        Box::pin(async move {
            match self.lookup {
                Lookup::Unknown => Ok(None),
                Lookup::Known(grammar, tools) => Ok(Some(SealedGeneration {
                    grammar: grammar.iter().map(|kind| kind.to_string()).collect(),
                    tools,
                })),
                Lookup::Failed => {
                    Err((StatusCode::SERVICE_UNAVAILABLE, "retry shortly").into_response())
                }
            }
        })
    }
}

struct Sealed {
    gateway: TestGateway,
    policy: Arc<SealingPolicy>,
}

impl Sealed {
    async fn new(lookup: Lookup) -> Self {
        let policy = Arc::new(SealingPolicy {
            lookup,
            asked: Mutex::default(),
        });
        let mut gateway = TestGateway::new(&[HYBRID_GENERATE_MODEL]).await;
        gateway.install_policy(Arc::clone(&policy) as Arc<dyn ModelAccessPolicy>);
        gateway
            .add_verified_worker("sealed-1", REMOTE_LANE, &[SEALED, SEALED_PATH])
            .await;
        Self { gateway, policy }
    }

    async fn send(&self, path: &str, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
        let request = Request::builder()
            .method(Method::POST)
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::ACCEPT, "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap();
        let state = State(Arc::clone(&self.gateway.state));
        let response = if path == "/v1/chat/completions" {
            proxy_chat(state, request).await
        } else {
            proxy_generate(state, request).await.into_response()
        };
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or_default())
    }

    async fn chat(&self, more: serde_json::Value) -> (StatusCode, serde_json::Value) {
        let mut body = json!({"model": SEALED, "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        self.send("/v1/chat/completions", body).await
    }

    async fn generate(&self, more: serde_json::Value) -> (StatusCode, serde_json::Value) {
        let mut body = json!({"prompt": "hi", "max_new_tokens": 8});
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        self.send(&format!("/v1/generate/{SEALED_PATH}"), body)
            .await
    }

    fn asked(&self) -> Vec<String> {
        self.policy.asked.lock().unwrap().clone()
    }

    fn published(&self) -> Vec<serde_json::Value> {
        self.gateway.dispatcher.generate_params()
    }
}

fn format() -> serde_json::Value {
    let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}});
    json!({"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": schema}}})
}

fn tools() -> serde_json::Value {
    let function = json!({"name": "look", "parameters": {"type": "object", "properties": {}}});
    json!({"tools": [{"type": "function", "function": function}]})
}

fn grammar() -> serde_json::Value {
    json!({"grammar": {"json_schema": {"type": "object"}}})
}

#[tokio::test]
async fn a_sealed_model_receives_the_format_and_the_tools_the_policy_names() {
    let sealed = Sealed::new(Lookup::Known(&["json_schema"], true)).await;

    let (status, body) = sealed.chat(format()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = sealed.chat(tools()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = sealed.generate(grammar()).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let published = sealed.published();
    assert_eq!(published.len(), 3);
    assert!(published[0]["generate"]["grammar"].is_object());
    assert_eq!(
        published[1]["generate"]["tools"][0]["function"]["name"],
        "look"
    );
    assert!(published[2]["generate"]["grammar"].is_object());
    assert_eq!(sealed.gateway.dispatcher.engines(), vec!["sealed"; 3]);
    assert_eq!(
        sealed.asked(),
        [SEALED, SEALED, SEALED_PATH],
        "one lookup for each request"
    );
}

#[tokio::test]
async fn a_sealed_model_is_refused_what_the_policy_does_not_name() {
    for (lookup, more, param, message) in [
        (
            Lookup::Unknown,
            format(),
            "response_format",
            "Model 'org-1/chat' does not support grammar (no model info)",
        ),
        (
            Lookup::Unknown,
            tools(),
            "tools",
            "Model 'org-1/chat' does not support tool calling (no model info)",
        ),
        (
            Lookup::Known(&["regex"], true),
            format(),
            "grammar.json_schema",
            "Model 'org-1/chat' does not declare 'json_schema' grammar support",
        ),
        (
            Lookup::Known(&["json_schema"], false),
            tools(),
            "tools",
            "Model 'org-1/chat' does not support tool calling",
        ),
    ] {
        let sealed = Sealed::new(lookup).await;
        let (status, body) = sealed.chat(more).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["param"], param, "{body}");
        assert_eq!(body["error"]["message"], message);
        assert_eq!(body["error"]["code"], "unsupported_field");
        assert!(sealed.published().is_empty());
    }
    for lookup in [Lookup::Unknown, Lookup::Known(&["regex"], true)] {
        let sealed = Sealed::new(lookup).await;
        let (status, body) = sealed.generate(grammar()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["param"], "grammar.json_schema", "{body}");
        assert!(sealed.published().is_empty());
    }
}

/// A known format does not open what the policy says nothing about.
#[tokio::test]
async fn a_format_beside_an_unknown_control_is_still_refused() {
    let sealed = Sealed::new(Lookup::Known(&["json_schema"], false)).await;
    for (more, param) in [
        (tools(), "tools"),
        (json!({"reasoning_effort": "low"}), "reasoning_effort"),
        (
            json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
            ]}]}),
            "messages",
        ),
    ] {
        let mut body = format();
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        let (status, body) = sealed.chat(body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["param"], param, "{body}");
    }
    assert!(sealed.published().is_empty());
}

#[tokio::test]
async fn a_failed_lookup_is_the_answer_and_nothing_is_published() {
    let sealed = Sealed::new(Lookup::Failed).await;
    assert_eq!(
        sealed.chat(format()).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        sealed.chat(tools()).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        sealed.generate(grammar()).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert!(sealed.published().is_empty());
}

#[tokio::test]
async fn a_plain_request_a_hidden_model_and_a_catalog_model_cost_no_lookup() {
    let sealed = Sealed::new(Lookup::Failed).await;
    assert_eq!(sealed.chat(json!({})).await.0, StatusCode::OK);
    assert_eq!(sealed.generate(json!({})).await.0, StatusCode::OK);

    for (model, expected) in [
        ("org-9/chat", StatusCode::NOT_FOUND),
        ("acme/chat", StatusCode::BAD_REQUEST),
    ] {
        let mut body = format();
        body["model"] = json!(model);
        let (status, body) = sealed.chat(body).await;
        assert_eq!(status, expected, "{model}: {body}");
    }
    assert!(sealed.asked().is_empty());
}
