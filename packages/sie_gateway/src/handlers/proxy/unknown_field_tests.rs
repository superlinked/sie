//! A refusal of a field name or model path the caller chose repeats at most
//! its first 64 characters, in `param` and in the message.

use super::*;
use axum::body::to_bytes;

const MAX_ECHO: usize = 64;

fn cut(name: &str) -> String {
    name.chars().take(MAX_ECHO).collect()
}

async fn refusal(response: Response) -> Value {
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap()
}

/// `message` names `shown` and never repeats more of `sent` than that.
fn assert_bounded(message: &str, sent: &str, shown: &str, case: &str) {
    assert!(message.contains(shown), "{case}: {message}");
    if sent.chars().count() > MAX_ECHO {
        let longer: String = sent.chars().take(MAX_ECHO + 1).collect();
        assert!(!message.contains(&longer), "{case}: {message}");
    }
}

#[tokio::test]
async fn unknown_field_vectors_are_bounded_on_chat_completions_and_rerank() {
    let vectors: Value = serde_json::from_str(include_str!(
        "../../../../../conformance/openai_generation/unknown_field_vectors.json"
    ))
    .unwrap();
    let cases = vectors["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let param = case["param"].as_str().unwrap();
        let body = &case["body"];
        let sent = body
            .as_object()
            .unwrap()
            .keys()
            .find(|key| key.starts_with(param))
            .unwrap_or_else(|| panic!("{name}: no unknown field in the body"));
        assert_eq!(cut(sent), param, "{name}");
        match case["route"].as_str().unwrap() {
            "/v1/chat/completions" => {
                let ChatParamsResult::Err(response) = chat_params_from_json(body) else {
                    panic!("{name}: accepted");
                };
                let error = refusal(response).await;
                assert_eq!(error["error"]["param"], param, "{name}");
                assert_bounded(
                    error["error"]["message"].as_str().unwrap(),
                    sent,
                    param,
                    name,
                );
            }
            "/v1/completions" => {
                let CompletionsParamsResult::Err(response) = completions_params_from_json(body)
                else {
                    panic!("{name}: accepted");
                };
                let error = refusal(response).await;
                assert_eq!(error["error"]["param"], param, "{name}");
                assert_bounded(
                    error["error"]["message"].as_str().unwrap(),
                    sent,
                    param,
                    name,
                );
            }
            "/v1/rerank" => {
                // A rerank refusal carries no `param`, only the message.
                for version in [
                    RerankCompatibilityVersion::V1,
                    RerankCompatibilityVersion::V2,
                ] {
                    let message = normalize_rerank_request(body, version)
                        .err()
                        .unwrap_or_else(|| panic!("{name}: accepted"));
                    assert_bounded(&message, sent, &format!("'{param}'"), name);
                }
            }
            route => panic!("{name}: unknown route {route}"),
        }
    }
}

#[tokio::test]
async fn nested_and_native_unknown_field_names_are_bounded() {
    let sent = "é".repeat(100);
    let shown = cut(&sent);

    let chat = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "x"}],
        "stream": true,
        "stream_options": {sent.clone(): true},
    });
    let ChatParamsResult::Err(response) = chat_params_from_json(&chat) else {
        panic!("chat stream_options accepted");
    };
    let error = refusal(response).await;
    let param = format!("stream_options.{shown}");
    assert_eq!(error["error"]["param"], param);
    assert_bounded(
        error["error"]["message"].as_str().unwrap(),
        &sent,
        &param,
        "chat",
    );

    let completions = json!({
        "model": "m",
        "prompt": "x",
        "stream": true,
        "stream_options": {sent.clone(): true},
    });
    let CompletionsParamsResult::Err(response) = completions_params_from_json(&completions) else {
        panic!("completions stream_options accepted");
    };
    let error = refusal(response).await;
    assert_eq!(error["error"]["param"], param);
    assert_bounded(
        error["error"]["message"].as_str().unwrap(),
        &sent,
        &param,
        "completions",
    );

    for (case, body, param) in [
        (
            "generate field",
            json!({"prompt": "x", "max_new_tokens": 8, sent.clone(): 1}),
            shown.clone(),
        ),
        (
            "generate option",
            json!({"prompt": "x", "max_new_tokens": 8, "options": {sent.clone(): 1}}),
            format!("options.{shown}"),
        ),
        (
            "generate default sampler",
            json!({"prompt": "x", "max_new_tokens": 8, "options": {"default_sampling": {sent.clone(): 1}}}),
            format!("options.default_sampling.{shown}"),
        ),
        (
            "generate image field",
            json!({"prompt": "x", "max_new_tokens": 8, "images": [{"data": "aGk=", "format": "png", sent.clone(): 1}]}),
            format!("images[0].{shown}"),
        ),
    ] {
        let response = generate_params_from_json(&body)
            .err()
            .unwrap_or_else(|| panic!("{case}: accepted"));
        let error = refusal(response).await;
        assert_eq!(error["error"]["param"], param, "{case}");
        assert_bounded(
            error["error"]["message"].as_str().unwrap(),
            &sent,
            &param,
            case,
        );
    }

    let rmpv::Value::Map(map) =
        json_to_rmpv(json!({"prompt": "x", "max_new_tokens": 8, sent.clone(): 1}))
    else {
        panic!("object must map");
    };
    let Err(response) = generate_params_from_rmpv(&map) else {
        panic!("msgpack generate field accepted");
    };
    let error = refusal(response).await;
    assert_eq!(error["error"]["param"], shown);
    assert_bounded(
        error["error"]["message"].as_str().unwrap(),
        &sent,
        &shown,
        "msgpack",
    );

    let rerank =
        json!({"model": "m", "query": "q", "documents": ["a"], "options": {sent.clone(): 1}});
    let Err(message) = normalize_rerank_request(&rerank, RerankCompatibilityVersion::V1) else {
        panic!("rerank option accepted");
    };
    assert_bounded(&message, &sent, &format!("'{shown}'"), "rerank option");
}

/// `model` in a request path: each byte outside the unreserved set and `/`
/// percent-encoded, so the gateway decodes it back to `model`.
fn path_encoded(model: &str) -> String {
    model
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => {
                char::from(byte).to_string()
            }
            _ => format!("%{byte:02X}"),
        })
        .collect()
}

#[tokio::test]
async fn slash_model_path_vectors_are_bounded_on_native_generate() {
    let vectors: Value = serde_json::from_str(include_str!(
        "../../../../../conformance/model_not_found/echo_vectors.json"
    ))
    .unwrap();
    let cases = vectors["slash_path_cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    let gateway = crate::handlers::test_support::TestGateway::new(&[]).await;
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let model = case["model"].as_str().unwrap();
        let (shown, sie_safe) = (
            case["shown"].as_str().unwrap(),
            case["sie_safe"].as_str().unwrap(),
        );
        let request = Request::builder()
            .method("POST")
            .uri(format!("/v1/generate/{}", path_encoded(model)))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"prompt": "hi", "max_new_tokens": 8}"#))
            .unwrap();
        let response = proxy_generate(State(Arc::clone(&gateway.state)), request)
            .await
            .into_response();
        let body = refusal(response).await;
        assert_eq!(
            body["error"]["message"],
            format!(
                "model path '{shown}' uses HuggingFace-style slashes; \
                 use the SIE-safe ID '{sie_safe}' instead (double-underscore separator)"
            ),
            "{name}"
        );
        assert_eq!(body["error"]["param"], "model", "{name}");
        assert_eq!(body["error"]["code"], "invalid_request", "{name}");
    }
}
