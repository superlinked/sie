use super::*;
use crate::handlers::messages::proxy_messages;
use crate::handlers::responses::proxy_responses;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL};
use axum::http::Method;

/// A score-only model.
const SCORE_MODEL: &str = "\
sie_id: acme/rerank
hf_id: acme/rerank
tasks:
  score: {}
profiles:
  default:
    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter
    max_batch_tokens: 4096
";

/// A late-interaction model: multivector encode output, no score task.
const MULTIVECTOR_MODEL: &str = "\
sie_id: acme/late
hf_id: acme/late
tasks:
  encode:
    multivector:
      dim: 128
profiles:
  default:
    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter
    max_batch_tokens: 4096
";

/// A model whose YAML declares no tasks.
const UNDECLARED_MODEL: &str = "\
sie_id: acme/plain
hf_id: acme/plain
profiles:
  default:
    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter
    max_batch_tokens: 4096
";

/// A generation model under an organization the caller cannot see.
const HIDDEN_GENERATE_MODEL: &str = "\
sie_id: org-42/chat
hf_id: org-42/chat
tasks:
  generate: {}
profiles:
  default:
    adapter_path: sie_server.adapters.sglang:SGLangAdapter
    max_batch_tokens: 8192
";

/// A generation model that takes a prompt and no chat messages.
const PROMPT_MODEL: &str = "\
sie_id: acme/translate
hf_id: acme/translate
tasks:
  generate:
    capabilities:
      chat: false
profiles:
  default:
    adapter_path: sie_server.adapters.sglang:SGLangAdapter
    max_batch_tokens: 8192
";

struct HidesOrganization(&'static str);

impl ModelAccessPolicy for HidesOrganization {
    fn visible(&self, resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        !resolved_model.starts_with(self.0)
    }
}

async fn gateway() -> TestGateway {
    let mut gateway = TestGateway::new(&[
        LOCAL_ENCODE_MODEL,
        HYBRID_GENERATE_MODEL,
        SCORE_MODEL,
        MULTIVECTOR_MODEL,
        UNDECLARED_MODEL,
        HIDDEN_GENERATE_MODEL,
        PROMPT_MODEL,
    ])
    .await;
    gateway.install_policy(Arc::new(HidesOrganization("org-42/")));
    gateway.set_request_timeout(0.2);
    gateway
}

fn request(uri: &str, body: Value) -> Request {
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap()
}

fn native_body(endpoint: &str) -> Value {
    match endpoint {
        "generate" => json!({"prompt": "hello", "max_new_tokens": 4}),
        "score" => json!({"query": {"text": "q"}, "items": [{"text": "d"}]}),
        _ => json!({"items": [{"text": "hello"}]}),
    }
}

async fn native(gateway: &TestGateway, endpoint: &str, model: &str) -> (StatusCode, Value) {
    let response = proxy_request(
        State(Arc::clone(&gateway.state)),
        request(&format!("/v1/{endpoint}/{model}"), native_body(endpoint)),
        endpoint,
    )
    .await;
    body_of(response).await
}

async fn body_of(response: Response) -> (StatusCode, Value) {
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (
        status,
        serde_json::from_slice(&bytes)
            .unwrap_or(Value::String(String::from_utf8_lossy(&bytes).into_owned())),
    )
}

#[tokio::test]
async fn native_operation_the_model_does_not_declare_is_refused_with_its_operations() {
    let gateway = gateway().await;
    for (endpoint, model, supported) in [
        ("encode", "acme/chat", "generate"),
        ("score", "acme/local", "encode"),
        ("extract", "acme/local", "encode"),
        ("extract", "acme/rerank", "score"),
        ("encode", "acme/rerank", "score"),
    ] {
        let (status, body) = native(&gateway, endpoint, model).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{endpoint} {model}: {body}"
        );
        assert_eq!(body["detail"]["code"], err_code::INVALID_REQUEST);
        assert_eq!(
            body["detail"]["message"],
            format!("Model '{model}' does not support {endpoint}; it supports: {supported}")
        );
    }
    assert!(gateway.dispatcher.dispatched().is_empty());
}

#[tokio::test]
async fn generation_routes_refuse_a_model_without_generate() {
    let gateway = gateway().await;
    let message = "Model 'acme/local' does not support generate; it supports: encode";

    let (status, body) = native(&gateway, "generate", "acme/local").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], oai_code::INVALID_REQUEST);
    assert_eq!(body["error"]["param"], "model");
    assert_eq!(body["error"]["message"], message);

    let state = || State(Arc::clone(&gateway.state));
    let chat = json!({
        "model": "acme/local",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4,
    });
    let completions = json!({"model": "acme/local", "prompt": "hello", "max_tokens": 4});
    let responses = json!({"model": "acme/local", "input": "hello"});
    for response in [
        proxy_chat(state(), request("/v1/chat/completions", chat)).await,
        proxy_completions(state(), request("/v1/completions", completions)).await,
        proxy_responses(state(), request("/v1/responses", responses)).await,
    ] {
        let (status, body) = body_of(response).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["type"], oai_type::INVALID_REQUEST);
        assert_eq!(body["error"]["code"], oai_code::INVALID_REQUEST);
        assert_eq!(body["error"]["param"], "model");
        assert_eq!(body["error"]["message"], message);
    }
    assert!(gateway.dispatcher.dispatched().is_empty());
}

/// A model that declares `chat: false` refuses every chat route before
/// dispatch, with or without a stream, and still takes a prompt.
#[tokio::test]
async fn chat_routes_refuse_a_model_that_only_takes_a_prompt() {
    let gateway = gateway().await;
    let state = || State(Arc::clone(&gateway.state));
    let message = "Model 'acme/translate' does not support chat; send it a prompt through \
                   /v1/generate or /v1/completions";
    for stream in [false, true] {
        let chat = json!({
            "model": "acme/translate",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "stream": stream,
        });
        let responses = json!({"model": "acme/translate", "input": "hello", "stream": stream});
        for response in [
            proxy_chat(state(), request("/v1/chat/completions", chat.clone())).await,
            proxy_responses(state(), request("/v1/responses", responses)).await,
        ] {
            let (status, body) = body_of(response).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(body["error"]["type"], oai_type::INVALID_REQUEST);
            assert_eq!(body["error"]["code"], oai_code::INVALID_REQUEST);
            assert_eq!(body["error"]["param"], "model");
            assert_eq!(body["error"]["message"], message);
        }
        let (status, body) =
            body_of(proxy_messages(state(), request("/v1/messages", chat)).await).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body.to_string().contains("does not support chat"), "{body}");
    }
    assert!(gateway.dispatcher.dispatched().is_empty());

    let completions = json!({"model": "acme/translate", "prompt": "hello", "max_tokens": 4});
    for (status, body) in [
        native(&gateway, "generate", "acme/translate").await,
        body_of(proxy_completions(state(), request("/v1/completions", completions)).await).await,
    ] {
        assert_ne!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(!body.to_string().contains("does not support"), "{body}");
    }
}

#[tokio::test]
async fn compatibility_embeddings_and_rerank_refuse_the_wrong_operation() {
    let gateway = gateway().await;
    let state = || State(Arc::clone(&gateway.state));
    let embeddings = proxy_openai_embeddings(
        state(),
        request(
            "/v1/embeddings",
            json!({"model": "acme/chat", "input": "hello"}),
        ),
    )
    .await;
    let (status, body) = body_of(embeddings).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["error"]["message"],
        "Model 'acme/chat' does not support encode; it supports: generate"
    );

    let rerank = proxy_rerank(
        state(),
        request(
            "/v1/rerank",
            json!({"model": "acme/local", "query": "q", "documents": ["d"]}),
        ),
    )
    .await;
    let (status, body) = body_of(rerank).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["message"],
        "Model 'acme/local' does not support score; it supports: encode"
    );
    assert!(gateway.dispatcher.dispatched().is_empty());
}

#[tokio::test]
async fn a_declared_operation_is_not_refused() {
    let gateway = gateway().await;
    for (endpoint, model) in [
        ("encode", "acme/local"),
        ("score", "acme/rerank"),
        ("generate", "acme/chat"),
    ] {
        let (status, body) = native(&gateway, endpoint, model).await;
        assert_ne!(
            status,
            StatusCode::BAD_REQUEST,
            "{endpoint} {model}: {body}"
        );
        assert!(!body.to_string().contains("does not support"), "{body}");
    }
    let chat = proxy_chat(
        State(Arc::clone(&gateway.state)),
        request(
            "/v1/chat/completions",
            json!({
                "model": "acme/chat",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
            }),
        ),
    )
    .await;
    let (status, body) = body_of(chat).await;
    assert_ne!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(!body.to_string().contains("does not support"), "{body}");
}

/// Late-interaction adapters score through their own MaxSim without a
/// score task, so score on a multivector model is left to the worker.
/// Its other undeclared operations are still refused.
#[tokio::test]
async fn score_on_a_multivector_model_is_left_to_the_worker() {
    let gateway = gateway().await;
    let (status, body) = native(&gateway, "score", "acme/late").await;
    assert_ne!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(!body.to_string().contains("does not support"), "{body}");

    let (status, body) = native(&gateway, "extract", "acme/late").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["detail"]["message"],
        "Model 'acme/late' does not support extract; it supports: encode"
    );
}

struct NoCompiledRoutes;

impl crate::server::GenerationRoutePolicy for NoCompiledRoutes {
    fn resolve(
        &self,
        _customer_model: &str,
        _intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        None
    }
}

struct GovernsGeneration(NoCompiledRoutes);

impl ModelAccessPolicy for GovernsGeneration {
    fn visible(&self, _resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        true
    }

    fn generation_route_policy(&self) -> Option<&dyn crate::server::GenerationRoutePolicy> {
        Some(&self.0)
    }
}

/// Under a generation route policy, a model without a `generate` task has
/// no route. It is refused as an unsupported operation, not answered with
/// the retryable 503 a missing route gets. A model that declares
/// `generate` and has no route keeps that 503.
#[tokio::test]
async fn governed_native_generate_refuses_a_model_without_generate_before_the_route_lookup() {
    let mut gateway = gateway().await;
    gateway.install_policy(Arc::new(GovernsGeneration(NoCompiledRoutes)));

    let (status, body) = native(&gateway, "generate", "acme/local").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], oai_code::INVALID_REQUEST);
    assert_eq!(
        body["error"]["message"],
        "Model 'acme/local' does not support generate; it supports: encode"
    );

    let (status, body) = native(&gateway, "generate", "acme/chat").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(gateway.dispatcher.dispatched().is_empty());
}

#[tokio::test]
async fn a_model_without_declared_tasks_keeps_its_current_answers() {
    let gateway = gateway().await;
    for endpoint in ["encode", "score", "generate"] {
        let (status, body) = native(&gateway, endpoint, "acme/plain").await;
        assert_ne!(status, StatusCode::BAD_REQUEST, "{endpoint}: {body}");
        assert!(!body.to_string().contains("does not support"), "{body}");
    }
    let (status, body) = native(&gateway, "extract", "acme/plain").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        body["detail"]["message"],
        "Model does not support extraction"
    );
}

#[tokio::test]
async fn a_hidden_or_unknown_model_is_still_not_found() {
    let gateway = gateway().await;
    for model in ["org-42/chat", "acme/absent"] {
        for endpoint in ["encode", "score", "extract"] {
            let (status, body) = native(&gateway, endpoint, model).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{endpoint} {model}: {body}");
            assert_eq!(body["detail"]["code"], err_code::MODEL_NOT_FOUND);
            assert!(!body.to_string().contains("supports"), "{body}");
        }
    }
    let (status, body) = native(&gateway, "encode", "org-42/chat").await;
    let (_, absent) = native(&gateway, "encode", "org-42/absent").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        body["detail"]["code"], absent["detail"]["code"],
        "a hidden model answers like an absent one"
    );
}
