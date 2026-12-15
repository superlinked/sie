//! With no model registered, the gateway routes any model name to the
//! default bundle, so a refusal that names the model repeats a string the
//! caller chose. Each such refusal repeats at most its first 64 characters,
//! counted in characters, so a multibyte name is cut whole.

use super::*;
use crate::handlers::test_support::{TestGateway, LOCAL_LANE};
use axum::body::{to_bytes, Body};

const SHORT: &str = "acme";

/// The `error.message` of `response`.
async fn message_of(response: Response) -> String {
    let bytes = to_bytes(response.into_body(), 1 << 22).await.expect("body");
    let body: Value = serde_json::from_slice(&bytes).expect("JSON body");
    body["error"]["message"]
        .as_str()
        .expect("message")
        .to_string()
}

fn post(uri: &str, body: &Value) -> Request {
    Request::post(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(body).expect("JSON")))
        .expect("request")
}

/// The chat requests that each reach one refusal for a model without model
/// info, with the model left for the caller to fill in.
fn chat_cases() -> Vec<(&'static str, Value)> {
    let user = |content: Value| json!([{"role": "user", "content": content}]);
    vec![
        (
            "grammar",
            json!({
                "messages": user(json!("hi")),
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "x", "schema": {"type": "object"}},
                },
            }),
        ),
        (
            "tools",
            json!({
                "messages": user(json!("hi")),
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            }),
        ),
        (
            "reasoning_effort",
            json!({"messages": user(json!("hi")), "reasoning_effort": "low"}),
        ),
        (
            "image input",
            json!({"messages": user(json!([
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
            ]))}),
        ),
        (
            "video input",
            json!({"messages": user(json!([
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAGGZ0eXBtcDQyAAAAAG1wNDJpc29t"}},
            ]))}),
        ),
    ]
}

async fn chat_refusal(model: &str, body: &Value) -> String {
    let gateway = TestGateway::new(&[]).await;
    let mut body = body.clone();
    body["model"] = json!(model);
    message_of(
        proxy_chat(
            State(Arc::clone(&gateway.state)),
            post("/v1/chat/completions", &body),
        )
        .await,
    )
    .await
}

/// The native generate bodies that each reach one refusal for a model
/// without model info.
fn generate_cases() -> Vec<(&'static str, Value)> {
    vec![
        (
            "grammar",
            json!({"prompt": "hi", "max_new_tokens": 4, "grammar": {"json_schema": {"type": "object"}}}),
        ),
        (
            "image input",
            json!({"prompt": "hi", "max_new_tokens": 4, "images": [{"data": "aGVsbG8=", "format": "png"}]}),
        ),
    ]
}

async fn generate_refusal(encoded_model: &str, body: &Value) -> String {
    let gateway = TestGateway::new(&[]).await;
    let request = post(&format!("/v1/generate/{encoded_model}"), body);
    message_of(
        proxy_generate(State(Arc::clone(&gateway.state)), request)
            .await
            .into_response(),
    )
    .await
}

/// `short`, the refusal of the model [`SHORT`], with the model `shown`.
fn naming(short: &str, shown: &str) -> String {
    short.replace(&format!("'{SHORT}'"), &format!("'{shown}'"))
}

#[tokio::test]
async fn a_chat_refusal_cuts_an_unregistered_model_at_64_characters() {
    for (case, body) in chat_cases() {
        let short = chat_refusal(SHORT, &body).await;
        assert!(
            short.starts_with(&format!("Model '{SHORT}' ")),
            "{case}: {short}"
        );
        for unit in ["k", "é"] {
            let long = chat_refusal(&unit.repeat(10_000), &body).await;
            assert_eq!(long, naming(&short, &unit.repeat(64)), "{case} {unit}");
        }
    }
}

#[tokio::test]
async fn a_native_generate_refusal_cuts_an_unregistered_model_at_64_characters() {
    for (case, body) in generate_cases() {
        let short = generate_refusal(SHORT, &body).await;
        assert!(
            short.starts_with(&format!("Model '{SHORT}' ")),
            "{case}: {short}"
        );
        for (unit, encoded) in [("k", "k"), ("é", "%C3%A9")] {
            let long = generate_refusal(&encoded.repeat(10_000), &body).await;
            assert_eq!(long, naming(&short, &unit.repeat(64)), "{case} {unit}");
        }
    }
}

async fn timeout_message(model: &str) -> String {
    let response = build_queue_result_timeout_response(model, 30.0);
    let bytes = to_bytes(response.into_body(), 1 << 22).await.expect("body");
    let body: Value = serde_json::from_slice(&bytes).expect("JSON body");
    body["detail"]["message"]
        .as_str()
        .expect("message")
        .to_string()
}

#[tokio::test]
async fn a_queue_timeout_cuts_the_model_at_64_characters() {
    let short = timeout_message(SHORT).await;
    for unit in ["k", "é"] {
        assert_eq!(
            timeout_message(&unit.repeat(10_000)).await,
            naming(&short, &unit.repeat(64)),
            "{unit}"
        );
    }
}

async fn speech_refusal(model: &str) -> String {
    let gateway = TestGateway::new(&[]).await;
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &[model])
        .await;
    gateway.dispatcher.return_extract_data(json!({}));
    let body = json!({"model": model, "input": "Hello.", "voice": "af_heart"});
    message_of(
        super::super::speech::proxy_openai_speech(
            State(Arc::clone(&gateway.state)),
            post("/v1/audio/speech", &body),
        )
        .await,
    )
    .await
}

#[tokio::test]
async fn a_speech_refusal_cuts_an_unregistered_model_at_64_characters() {
    // A name outside ASCII is refused as a path before a worker answers.
    let short = speech_refusal(SHORT).await;
    assert_eq!(
        short,
        format!("Model '{SHORT}' did not return speech audio")
    );
    assert_eq!(
        speech_refusal(&"k".repeat(10_000)).await,
        naming(&short, &"k".repeat(64))
    );
}
