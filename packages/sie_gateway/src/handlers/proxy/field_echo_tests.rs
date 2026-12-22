//! The OpenAI-compatible parsers and the LoRA checks repeat a field name or
//! value the caller chose, in the message and in `param`. A value over 64
//! characters is cut to its first 64, counted in characters, so a multibyte
//! value is cut whole.

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, LOCAL_LANE};
use axum::body::{to_bytes, Body};

/// The message and `param` of a 400 OpenAI error.
async fn refusal(response: Response) -> (String, String) {
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = to_bytes(response.into_body(), 1 << 22).await.expect("body");
    let body: Value = serde_json::from_slice(&bytes).expect("JSON body");
    (
        body["error"]["message"]
            .as_str()
            .expect("message")
            .to_string(),
        body["error"]["param"]
            .as_str()
            .unwrap_or_default()
            .to_string(),
    )
}

fn chat_body(extra: Value) -> Value {
    let mut body = json!({"model": "acme/chat", "messages": [{"role": "user", "content": "hi"}]});
    body.as_object_mut()
        .expect("object")
        .extend(extra.as_object().expect("object").clone());
    body
}

fn chat(body: Value) -> Response {
    match chat_params_from_json(&body) {
        ChatParamsResult::Ok(_) => panic!("accepted: {body}"),
        ChatParamsResult::Err(response) => response,
    }
}

fn completions(body: Value) -> Response {
    match completions_params_from_json(&body) {
        CompletionsParamsResult::Ok(_) => panic!("accepted: {body}"),
        CompletionsParamsResult::Err(response) => response,
    }
}

/// Every parser refusal of `value`, as (case, message, param).
async fn parser_refusals(value: &str) -> Vec<(&'static str, String, String)> {
    let mut answers = Vec::new();
    let mut push = |case, (message, param)| answers.push((case, message, param));
    push(
        "chat field",
        refusal(chat(chat_body(json!({ value: 1 })))).await,
    );
    push(
        "chat stream_options",
        refusal(chat(chat_body(
            json!({"stream": true, "stream_options": { value: true }}),
        )))
        .await,
    );
    push(
        "chat content part",
        refusal(chat(json!({
            "model": "acme/chat",
            "messages": [{"role": "user", "content": [{"type": value}]}],
        })))
        .await,
    );
    let message = |message: Value| chat(json!({"model": "acme/chat", "messages": [message]}));
    push(
        "chat role",
        refusal(message(json!({"role": value, "content": "hi"}))).await,
    );
    push(
        "chat tool call type",
        refusal(message(json!({
            "role": "assistant",
            "content": "hi",
            "tool_calls": [{"id": "c1", "type": value, "function": {"name": "f", "arguments": "{}"}}],
        })))
        .await,
    );
    push(
        "chat logit_bias",
        refusal(chat(chat_body(json!({"logit_bias": { value: 1 }})))).await,
    );
    push(
        "chat tool_choice",
        refusal(chat(chat_body(json!({"tool_choice": value})))).await,
    );
    push(
        "chat response_format",
        refusal(chat(chat_body(json!({"response_format": {"type": value}})))).await,
    );
    push(
        "chat chat_template_kwargs",
        refusal(chat(chat_body(
            json!({"chat_template_kwargs": { value: true }}),
        )))
        .await,
    );
    push(
        "chat guardian_config",
        refusal(chat(chat_body(
            json!({"chat_template_kwargs": {"guardian_config": { value: "x" }}}),
        )))
        .await,
    );
    let completion = |extra: Value| {
        let mut body = json!({"model": "acme/chat", "prompt": "hi"});
        body.as_object_mut()
            .expect("object")
            .extend(extra.as_object().expect("object").clone());
        completions(body)
    };
    push(
        "completions field",
        refusal(completion(json!({ value: 1 }))).await,
    );
    push(
        "completions stream_options",
        refusal(completion(
            json!({"stream": true, "stream_options": { value: true }}),
        ))
        .await,
    );
    let rerank_options =
        normalize_rerank_options(Some(&json!({ value: 1 }))).expect_err("rerank options accepted");
    push("rerank options", (rerank_options, String::new()));
    let rerank = match normalize_rerank_request(
        &json!({"model": "acme/rank", "query": "q", "documents": ["d"], value: 1}),
        RerankCompatibilityVersion::V1,
    ) {
        Ok(_) => panic!("rerank field accepted"),
        Err(message) => message,
    };
    push("rerank field", (rerank, String::new()));
    answers
}

/// A gateway serving the generation model on a verified local worker.
async fn gateway() -> TestGateway {
    let gateway = TestGateway::new(&[HYBRID_GENERATE_MODEL]).await;
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &["acme/chat"])
        .await;
    gateway
}

fn post(uri: &str, body: &Value) -> Request {
    Request::post(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("request")
}

/// Every LoRA refusal of `value`, as (case, message, param).
async fn lora_refusals(value: &str) -> Vec<(&'static str, String, String)> {
    let gateway = gateway().await;
    let state = || State(Arc::clone(&gateway.state));
    let mut answers = Vec::new();
    let (message, param) = refusal(
        proxy_chat(
            state(),
            post(
                "/v1/chat/completions",
                &chat_body(json!({"lora_adapter": value})),
            ),
        )
        .await,
    )
    .await;
    answers.push(("chat lora_adapter", message, param));
    let (message, param) = refusal(
        proxy_request(
            state(),
            post(
                "/v1/generate/acme/chat",
                &json!({"prompt": "hi", "max_new_tokens": 4, "lora_adapter": value}),
            ),
            "generate",
        )
        .await
        .into_response(),
    )
    .await;
    answers.push(("generate lora_adapter", message, param));
    let response = undeclared_lora_refusal(
        &gateway.state,
        "generate",
        "acme/chat",
        "acme/chat",
        Some(&json!({"lora": value})),
    )
    .expect("an undeclared LoRA is refused");
    let (message, param) = refusal(response).await;
    answers.push(("options.lora", message, param));
    answers
}

async fn all_refusals(value: &str) -> Vec<(&'static str, String, String)> {
    let mut answers = parser_refusals(value).await;
    answers.extend(lora_refusals(value).await);
    answers
}

#[tokio::test]
async fn a_short_value_is_repeated_whole() {
    for (case, message, _) in all_refusals("short_value").await {
        assert!(message.contains("short_value"), "{case}: {message}");
    }
}

#[tokio::test]
async fn a_long_value_is_cut_at_64_characters() {
    for unit in ["k", "é"] {
        let (long, cut, over) = (unit.repeat(200), unit.repeat(64), unit.repeat(65));
        for (case, message, param) in all_refusals(&long).await {
            assert!(message.contains(&cut), "{case} {unit}: {message}");
            assert!(!message.contains(&over), "{case} {unit}: {message}");
            assert!(!param.contains(&over), "{case} {unit}: {param}");
        }
    }
}
