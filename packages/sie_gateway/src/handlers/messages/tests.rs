use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::extract::{Request, State};
use axum::http::{HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::{from_fn, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::Router;
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use super::error::{anthropic_error_response, ErrorContext};
use super::request::{messages_to_chat, MAX_TOOLS};
use super::response::chat_completion_to_message;
use super::stream::{stream_body, FrameParser, StreamMachine};
use super::{messages_dispatch_inputs, proxy_messages};
use crate::handlers::proxy::{chat_completions_dispatch_inputs, proxy_chat};
use crate::handlers::test_support::{
    add_reentry_headers, assert_inner_request_headers, with_inner_requests, Caller, CallerOnly,
    TestGateway, HYBRID_GENERATE_MODEL, LOCAL_LANE,
};

const CODER_MODEL: &str = "\
sie_id: acme/coder
hf_id: acme/coder
tasks:
  generate:
    max_output_tokens: 64
    capabilities:
      tools: true
profiles:
  default:
    adapter_path: sie_server.adapters.sglang:SGLangAdapter
    max_batch_tokens: 8192
";

fn vectors(name: &str) -> Value {
    let path = format!(
        "{}/../../conformance/anthropic_messages/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn messages_request(body: Value) -> Request {
    versioned_request(body, "2023-06-01")
}

fn versioned_request(body: Value, anthropic_version: &str) -> Request {
    Request::builder()
        .method(Method::POST)
        .uri("/v1/messages?beta=true")
        .header("content-type", "application/json")
        .header("anthropic-version", anthropic_version)
        .header(
            "anthropic-beta",
            "claude-code-20250219,interleaved-thinking-2025-05-14",
        )
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn json_body(response: Response) -> Value {
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn parse_events(bytes: &[u8]) -> Vec<Value> {
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    text.split("\n\n")
        .filter(|frame| !frame.trim().is_empty())
        .map(|frame| {
            let mut name = "";
            let mut data = Value::Null;
            for line in frame.lines() {
                if let Some(rest) = line.strip_prefix("event: ") {
                    name = rest;
                } else if let Some(rest) = line.strip_prefix("data: ") {
                    data = serde_json::from_str(rest).unwrap();
                }
            }
            assert_eq!(data["type"], name, "event name and data type agree");
            json!({"event": name, "data": data})
        })
        .collect()
}

async fn events_of(response: Response) -> Vec<Value> {
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    parse_events(&bytes)
}

fn event_names(events: &[Value]) -> Vec<String> {
    events
        .iter()
        .map(|event| event["event"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn request_vectors_translate_onto_the_chat_body() {
    let vectors = vectors("request_vectors.json");
    for case in vectors["accepted"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let version = case.get("anthropic_version").and_then(Value::as_str);
        let translation = messages_to_chat(&case["body"], version)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        assert_eq!(translation.chat, case["chat"], "{name}");
        assert_eq!(
            translation.first_image.as_deref(),
            case.get("first_image").and_then(Value::as_str),
            "{name}"
        );
        assert!(
            chat_completions_dispatch_inputs(&translation.chat).is_ok(),
            "{name}: the chat route accepts the translation"
        );
    }
    for case in vectors["rejected"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let version = case.get("anthropic_version").and_then(Value::as_str);
        let error = messages_to_chat(&case["body"], version).expect_err(name);
        assert_eq!(error.status, StatusCode::BAD_REQUEST, "{name}");
        assert_eq!(error.message, case["message"].as_str().unwrap(), "{name}");
    }
}

#[test]
fn every_captured_client_request_translates_or_fails_with_the_recovery_wording() {
    let fixtures = [
        vectors("claude_code_requests.json"),
        vectors("anthropic_client_requests.json"),
    ];
    for fixture in &fixtures {
        assert!(!fixture["cases"].as_array().unwrap().is_empty());
    }
    for case in fixtures
        .iter()
        .flat_map(|fixture| fixture["cases"].as_array().unwrap())
    {
        let name = case["name"].as_str().unwrap();
        let version = case["headers"]["anthropic-version"].as_str();
        let expect = &case["expect"];
        match messages_to_chat(&case["body"], version) {
            Ok(translation) => {
                let chat = &expect["chat"];
                assert!(chat.is_object(), "{name}: expected a refusal");
                let roles: Vec<&str> = translation.chat["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|message| message["role"].as_str().unwrap())
                    .collect();
                let expected_roles: Vec<&str> = chat["roles"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|role| role.as_str().unwrap())
                    .collect();
                assert_eq!(roles, expected_roles, "{name}");
                assert_eq!(translation.chat["stream"], chat["stream"], "{name}");
                assert_eq!(translation.chat["max_tokens"], chat["max_tokens"], "{name}");
                assert_eq!(
                    translation.chat["include_reasoning"], chat["include_reasoning"],
                    "{name}"
                );
                assert_eq!(
                    translation.chat["tools"].as_array().map_or(0, Vec::len),
                    chat["tool_count"].as_u64().unwrap() as usize,
                    "{name}"
                );
                assert_eq!(
                    translation.chat.get("stop").cloned().unwrap_or(Value::Null),
                    chat.get("stop").cloned().unwrap_or(Value::Null),
                    "{name}"
                );
                assert_eq!(
                    translation
                        .chat
                        .get("reasoning_effort")
                        .cloned()
                        .unwrap_or(Value::Null),
                    chat.get("reasoning_effort").cloned().unwrap_or(Value::Null),
                    "{name}"
                );
                assert!(
                    chat_completions_dispatch_inputs(&translation.chat).is_ok(),
                    "{name}: the chat route accepts the translation"
                );
            }
            Err(error) => {
                assert_eq!(
                    error.message,
                    expect["error"]
                        .as_str()
                        .unwrap_or_else(|| panic!("{name}: unexpected refusal {}", error.message)),
                    "{name}"
                );
            }
        }
    }
}

#[test]
fn a_structurally_invalid_tool_schema_is_refused() {
    let error = messages_to_chat(
        &json!({"model": "m", "max_tokens": 1, "tools": [{"name": "t", "input_schema": {"type": "objekt"}}], "messages": [{"role": "user", "content": "x"}]}),
        None,
    )
    .unwrap_err();
    assert_eq!(
        error.message,
        "tools.0.input_schema.type: 'type' \"objekt\" is not a JSON Schema type; expected one of array, boolean, integer, null, number, object, string"
    );
}

#[test]
fn tool_count_over_the_limit_is_refused() {
    let tools: Vec<Value> = (0..=MAX_TOOLS)
        .map(|index| json!({"name": format!("tool_{index}"), "input_schema": {"type": "object"}}))
        .collect();
    let error = messages_to_chat(
        &json!({"model": "m", "max_tokens": 1, "tools": tools, "messages": [{"role": "user", "content": "x"}]}),
        None,
    )
    .unwrap_err();
    assert_eq!(
        error.message,
        "tools: at most 64 tools are supported, got 65"
    );
}

#[test]
fn a_tool_schema_is_not_expanded_against_the_grammar_caps() {
    let schema = crate::handlers::test_support::schema_with_shared_definition(150, 40, 1);
    let translation = messages_to_chat(
        &json!({"model": "m", "max_tokens": 1, "tools": [{"name": "t", "input_schema": schema}], "messages": [{"role": "user", "content": "x"}]}),
        None,
    )
    .unwrap();
    assert_eq!(
        translation.chat["tools"][0]["function"]["parameters"],
        schema
    );
}

#[test]
fn response_vectors_translate_the_chat_completion() {
    let vectors = vectors("response_vectors.json");
    for case in vectors["translated"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let message = chat_completion_to_message(
            &case["chat"],
            case["model"].as_str().unwrap(),
            case["request_id"].as_str().unwrap(),
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(message, case["message"], "{name}");
    }
    for case in vectors["faults"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        assert!(
            chat_completion_to_message(&case["chat"], "m", "r").is_err(),
            "{name}"
        );
    }
}

fn stream_frames(case: &Value) -> Vec<String> {
    case["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|frame| match frame {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        })
        .collect()
}

#[test]
fn stream_vectors_drive_the_state_machine() {
    let vectors = vectors("stream_vectors.json");
    for case in vectors["streams"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut machine = StreamMachine::new(
            case["message_id"].as_str().unwrap().to_string(),
            case["model"].as_str().unwrap().to_string(),
        );
        let mut events = machine.start();
        for frame in stream_frames(case) {
            events.extend(machine.on_data(&frame));
        }
        events.extend(machine.on_end());
        let got: Vec<Value> = events
            .iter()
            .map(|event| json!({"event": event.name, "data": event.data}))
            .collect();
        assert_eq!(&Value::Array(got), &case["events"], "{name}");
    }
}

#[tokio::test]
async fn stream_vectors_survive_the_sse_body_split_at_any_byte() {
    let vectors = vectors("stream_vectors.json");
    for case in vectors["streams"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut sse = String::new();
        for frame in stream_frames(case) {
            sse.push_str(&format!("data: {frame}\n\n"));
            sse.push_str(":\n\n");
        }
        let bytes = sse.into_bytes();
        let pieces: Vec<Result<Bytes, std::io::Error>> = bytes
            .chunks(7)
            .map(|chunk| Ok(Bytes::copy_from_slice(chunk)))
            .collect();
        let inner = Body::from_stream(futures_util::stream::iter(pieces));
        let machine = StreamMachine::new(
            case["message_id"].as_str().unwrap().to_string(),
            case["model"].as_str().unwrap().to_string(),
        );
        let body = stream_body(inner, machine, Duration::from_secs(60));
        let collected = to_bytes(body, usize::MAX).await.unwrap();
        assert_eq!(
            &Value::Array(parse_events(&collected)),
            &case["events"],
            "{name}"
        );
    }
}

/// The Anthropic error type a mid-stream chat error turns into, for every
/// code the queue admits from a worker and every code the gateway writes on
/// the stream itself.
const STREAMED_ERROR_TYPES: &[(&str, &str)] = &[
    ("inference_error", "api_error"),
    ("grammar_compile_failed", "api_error"),
    ("INPUT_TOO_LONG", "invalid_request_error"),
    ("MODEL_LOADING", "overloaded_error"),
    ("MODEL_OUTPUT_PARSE_ERROR", "api_error"),
    ("RESOURCE_EXHAUSTED", "overloaded_error"),
    ("COLD_START_RATE_LIMITED", "rate_limit_error"),
    ("LORA_LOADING", "overloaded_error"),
    ("MODEL_LOAD_FAILED", "api_error"),
    ("PAYLOAD_TOO_LARGE", "request_too_large"),
    ("cancelled", "timeout_error"),
    ("context_exceeded", "invalid_request_error"),
    ("context_length_exceeded", "invalid_request_error"),
    ("empty_model_output", "api_error"),
    ("invalid_guard_verdict", "api_error"),
    ("grammar_invalid", "invalid_request_error"),
    ("invalid_request", "invalid_request_error"),
    ("parallel_tool_calls_violated", "api_error"),
    ("rate_limit_exceeded", "rate_limit_error"),
    ("tool_call_parse_error", "api_error"),
    ("transport_failure", "overloaded_error"),
    ("unsupported_field", "invalid_request_error"),
    ("QUEUE_FULL", "overloaded_error"),
    ("provisioning", "overloaded_error"),
    ("QUEUE_UNAVAILABLE", "overloaded_error"),
    ("first_chunk_timeout", "timeout_error"),
    ("inter_chunk_timeout", "timeout_error"),
    ("overall_timeout", "timeout_error"),
    ("GATEWAY_TIMEOUT", "timeout_error"),
    ("SOMETHING_NEW", "api_error"),
];

/// Codes whose Messages stream status differs from the buffered chat table
/// in a way the type comparison below cannot see or would reject.
/// `grammar_invalid` is 400 here and 500 on chat. `cancelled` is 504 here and
/// 408 on chat, which both render as `timeout_error`. `MODEL_LOAD_FAILED` is
/// 500 here and 502 on chat, which both render as `api_error`, so it stays in
/// the comparison. `context_length_exceeded` is the chat stream's own code for
/// `INPUT_TOO_LONG` and `context_exceeded`, which the worker table does not
/// list.
const MESSAGES_ONLY_ROWS: &[&str] = &["cancelled", "grammar_invalid", "context_length_exceeded"];

fn streamed_error_event(code: &str) -> Value {
    let mut machine = StreamMachine::new("msg_1".to_string(), "acme/coder".to_string());
    machine.start();
    let chunk = json!({"error": {"message": "the worker failed", "code": code}});
    let events = machine.on_data(&chunk.to_string());
    assert!(machine.is_done(), "{code}");
    let [event] = events.as_slice() else {
        panic!("{code}: one error event expected, got {}", events.len());
    };
    assert_eq!(event.name, "error", "{code}");
    event.data.clone()
}

#[test]
fn a_streamed_chat_error_keeps_its_anthropic_type_for_every_code() {
    for (code, error_type) in STREAMED_ERROR_TYPES {
        let data = streamed_error_event(code);
        assert_eq!(data["error"]["type"], *error_type, "{code}");
        let message = match *code {
            "INPUT_TOO_LONG" | "context_exceeded" | "context_length_exceeded" => {
                "prompt is too long"
            }
            _ => "the worker failed",
        };
        assert_eq!(data["error"]["message"], message, "{code}");
    }
}

/// Checks that the pinned Messages types are consistent with the buffered chat
/// status table. `status_for_code` is private to `stream.rs`, so this does not
/// call it. The guard for a change to `status_for_code` is
/// `a_streamed_chat_error_keeps_its_anthropic_type_for_every_code`.
#[test]
fn pinned_messages_types_are_consistent_with_the_buffered_chat_status() {
    for (code, error_type) in STREAMED_ERROR_TYPES {
        if MESSAGES_ONLY_ROWS.contains(code) {
            continue;
        }
        let buffered = crate::handlers::proxy::worker_error_http_status(code);
        let gateway_only = matches!(
            *code,
            "provisioning"
                | "QUEUE_UNAVAILABLE"
                | "first_chunk_timeout"
                | "inter_chunk_timeout"
                | "overall_timeout"
                | "GATEWAY_TIMEOUT"
        );
        if gateway_only {
            // The gateway writes these on the stream. The buffered table has
            // no row for them and answers 500.
            assert_eq!(buffered, StatusCode::INTERNAL_SERVER_ERROR, "{code}");
            continue;
        }
        let buffered_type = super::error::error_type_for_status(buffered);
        assert_eq!(buffered_type, *error_type, "{code}");
    }
    assert_eq!(
        crate::handlers::proxy::worker_error_http_status("grammar_invalid"),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    assert_eq!(
        crate::handlers::proxy::worker_error_http_status("cancelled"),
        StatusCode::REQUEST_TIMEOUT
    );
}

#[test]
fn frame_parser_joins_multi_line_data_and_skips_comments() {
    let mut parser = FrameParser::default();
    assert!(parser.push(b": keep-alive\r\n\r\ndata: {\"a\"").is_empty());
    assert_eq!(
        parser.push(b":1}\r\n\r\nevent: x\ndata: one\ndata: two\n\n"),
        vec!["{\"a\":1}".to_string(), "one\ntwo".to_string()]
    );
}

#[tokio::test]
async fn error_vectors_render_the_anthropic_envelope() {
    let vectors = vectors("error_vectors.json");
    for case in vectors["errors"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let body = match &case["body"] {
            Value::Null => Body::empty(),
            other => Body::from(other.to_string()),
        };
        let mut response = Response::new(body);
        *response.status_mut() =
            StatusCode::from_u16(case["status"].as_u64().unwrap() as u16).unwrap();
        for (header, value) in case
            .get("headers")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            response.headers_mut().insert(
                HeaderName::from_bytes(header.as_bytes()).unwrap(),
                HeaderValue::from_str(value.as_str().unwrap()).unwrap(),
            );
        }
        let context = ErrorContext {
            first_image: case
                .get("first_image")
                .and_then(Value::as_str)
                .map(str::to_string),
        };
        let translated = anthropic_error_response(response, &context).await;
        let expect = &case["expect"];
        assert_eq!(
            translated.status().as_u16() as u64,
            expect["status"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            translated.headers()["content-type"],
            "application/json",
            "{name}"
        );
        for (header, value) in expect
            .get("headers")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            assert_eq!(
                translated
                    .headers()
                    .get(header.as_str())
                    .map(|v| v.to_str().unwrap()),
                value.as_str(),
                "{name}: {header}"
            );
        }
        for header in expect
            .get("absent_headers")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            assert!(
                translated.headers().get(header.as_str().unwrap()).is_none(),
                "{name}: {header}"
            );
        }
        let body = json_body(translated).await;
        assert_eq!(body["type"], "error", "{name}");
        assert_eq!(body["error"]["type"], expect["type"], "{name}");
        assert_eq!(body["error"]["message"], expect["message"], "{name}");
        assert_eq!(
            body["request_id"],
            expect.get("request_id").cloned().unwrap_or(Value::Null),
            "{name}"
        );
    }
}

#[tokio::test]
async fn an_inner_error_keeps_its_response_extensions() {
    let mut response = Response::new(Body::from(
        json!({"error": {"message": "failed", "type": "server_error", "param": null, "code": "x"}})
            .to_string(),
    ));
    *response.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
    let response = crate::http_error::GatewayOwnedFault::new("stage").mark(response);
    let translated = anthropic_error_response(response, &ErrorContext::default()).await;
    assert_eq!(
        translated
            .extensions()
            .get::<crate::http_error::GatewayOwnedFault>()
            .map(|fault| fault.stage),
        Some("stage")
    );
}

#[tokio::test]
async fn an_outer_rate_limit_refusal_keeps_its_rate_limit_headers() {
    async fn rate_limited(_request: Request, _next: Next) -> Response {
        let mut response = (
            StatusCode::TOO_MANY_REQUESTS,
            axum::Json(json!({
                "error": {"message": "rate limit exceeded", "type": "rate_limit_error"}
            })),
        )
            .into_response();
        for (name, value) in [
            ("retry-after", "1"),
            ("x-sie-ratelimit-rps", "10"),
            ("x-sie-ratelimit-concurrency", "4"),
            ("x-sie-ratelimit-scope", "key"),
            ("x-sie-ratelimit-dimension", "rps"),
            ("x-unlisted", "dropped"),
        ] {
            response
                .headers_mut()
                .insert(name, HeaderValue::from_static(value));
        }
        response
    }
    let router = Router::new()
        .route("/v1/messages", post(|| async { StatusCode::OK }))
        .layer(from_fn(rate_limited))
        .layer(from_fn(super::anthropic_error_envelope));

    let response = router
        .oneshot(messages_request(
            json!({"model": "acme/chat", "max_tokens": 16, "messages": []}),
        ))
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    for (name, value) in [
        ("retry-after", "1"),
        ("x-should-retry", "true"),
        ("x-sie-ratelimit-rps", "10"),
        ("x-sie-ratelimit-concurrency", "4"),
        ("x-sie-ratelimit-scope", "key"),
        ("x-sie-ratelimit-dimension", "rps"),
    ] {
        assert_eq!(response.headers()[name], value, "{name}");
    }
    assert!(response.headers().get("x-unlisted").is_none());
    let body = json_body(response).await;
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "rate_limit_error");
    assert_eq!(body["error"]["message"], "rate limit exceeded");
}

#[derive(Clone, Copy)]
enum Step {
    Role,
    Text(&'static str),
    Reasoning,
    ToolStart(u64),
    ToolArgs(u64),
    Finish(&'static str),
    Usage,
    Error,
    Done,
}

fn step_frame(step: Step) -> String {
    let chunk = |delta: Value, finish: Value| {
        json!({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}).to_string()
    };
    match step {
        Step::Role => chunk(json!({"role": "assistant"}), Value::Null),
        Step::Text(text) => chunk(json!({"content": text}), Value::Null),
        Step::Reasoning => chunk(json!({"reasoning_content": "r"}), Value::Null),
        Step::ToolStart(index) => chunk(
            json!({"tool_calls": [{"index": index, "id": format!("c{index}"), "type": "function", "function": {"name": "f", "arguments": ""}}]}),
            Value::Null,
        ),
        Step::ToolArgs(index) => chunk(
            json!({"tool_calls": [{"index": index, "function": {"arguments": "{}"}}]}),
            Value::Null,
        ),
        Step::Finish(reason) => chunk(json!({}), json!(reason)),
        Step::Usage => json!({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}).to_string(),
        Step::Error => json!({"choices": [], "error": {"message": "m", "type": "server_error", "param": null, "code": "RESOURCE_EXHAUSTED"}}).to_string(),
        Step::Done => "[DONE]".to_string(),
    }
}

/// Every event sequence starts with `message_start`, opens one block at a
/// time with contiguous indices, sends deltas only to the open block with the
/// block's delta type, and ends with `message_delta` then `message_stop`, or
/// with one `error` event, and nothing after.
fn assert_event_grammar(events: &[Value], context: &str) {
    assert_eq!(events[0]["event"], "message_start", "{context}");
    let mut open: Option<(u64, String)> = None;
    let mut next_index = 0;
    let mut ended = false;
    for (position, event) in events.iter().enumerate().skip(1) {
        assert!(!ended, "{context}: event after the end at {position}");
        let data = &event["data"];
        match event["event"].as_str().unwrap() {
            "content_block_start" => {
                assert!(open.is_none(), "{context}: two open blocks");
                assert_eq!(data["index"], next_index, "{context}");
                next_index += 1;
                open = Some((
                    data["index"].as_u64().unwrap(),
                    data["content_block"]["type"].as_str().unwrap().to_string(),
                ));
            }
            "content_block_delta" => {
                let (index, kind) = open.clone().expect("delta without an open block");
                assert_eq!(data["index"], index, "{context}");
                let delta = data["delta"]["type"].as_str().unwrap();
                let allowed: &[&str] = match kind.as_str() {
                    "text" => &["text_delta"],
                    "thinking" => &["thinking_delta", "signature_delta"],
                    _ => &["input_json_delta"],
                };
                assert!(allowed.contains(&delta), "{context}: {delta} in {kind}");
            }
            "content_block_stop" => {
                let (index, _) = open.take().expect("stop without an open block");
                assert_eq!(data["index"], index, "{context}");
            }
            "message_delta" => {
                assert!(
                    open.is_none(),
                    "{context}: message_delta with an open block"
                );
                assert_eq!(events[position + 1]["event"], "message_stop", "{context}");
            }
            "message_stop" => ended = true,
            "error" => ended = true,
            "ping" => {}
            other => panic!("{context}: unexpected event {other}"),
        }
    }
    assert!(ended, "{context}: no terminal event");
}

#[test]
fn any_chat_chunk_sequence_yields_a_valid_event_grammar() {
    let alphabet = [
        Step::Role,
        Step::Text("a"),
        Step::Text(" "),
        Step::Text("\n"),
        Step::Reasoning,
        Step::ToolStart(0),
        Step::ToolStart(1),
        Step::ToolArgs(0),
        Step::ToolArgs(1),
        Step::Finish("stop"),
        Step::Finish("tool_calls"),
        Step::Finish("length"),
        Step::Usage,
        Step::Error,
        Step::Done,
    ];
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    for round in 0..4000 {
        let length = (round % 12) + 1;
        let mut steps = Vec::with_capacity(length);
        for _ in 0..length {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            steps.push(alphabet[(seed % alphabet.len() as u64) as usize]);
        }
        let mut machine = StreamMachine::new("msg_x".to_string(), "m".to_string());
        let mut events = machine.start();
        for step in &steps {
            events.extend(machine.on_data(&step_frame(*step)));
        }
        events.extend(machine.on_end());
        let events: Vec<Value> = events
            .iter()
            .map(|event| json!({"event": event.name, "data": event.data}))
            .collect();
        assert_event_grammar(&events, &format!("round {round}"));
    }
}

#[tokio::test]
async fn a_silent_stream_sends_pings_until_output_arrives() {
    let (sender, receiver) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(4);
    let inner = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(receiver));
    let body = stream_body(
        inner,
        StreamMachine::new("msg_p".to_string(), "m".to_string()),
        Duration::from_millis(20),
    );
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        for frame in [
            json!({"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]})
                .to_string(),
            json!({"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
                .to_string(),
            "[DONE]".to_string(),
        ] {
            sender
                .send(Ok(Bytes::from(format!("data: {frame}\n\n"))))
                .await
                .unwrap();
        }
    });
    let events = parse_events(&to_bytes(body, usize::MAX).await.unwrap());
    let names = event_names(&events);
    assert_eq!(names[0], "message_start");
    let pings = names.iter().filter(|name| *name == "ping").count();
    assert!(pings >= 2, "{names:?}");
    let first_block = names
        .iter()
        .position(|name| name == "content_block_start")
        .unwrap();
    assert!(names[..first_block]
        .iter()
        .skip(1)
        .all(|name| name == "ping"));
    assert_eq!(names.last().unwrap(), "message_stop");
}

struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn an_error_event_ends_the_body_and_drops_the_chat_body() {
    let dropped = Arc::new(AtomicBool::new(false));
    let flag = DropFlag(Arc::clone(&dropped));
    let malformed = futures_util::stream::iter([Ok::<Bytes, std::io::Error>(Bytes::from_static(
        b"data: {not json\n\n",
    ))]);
    let inner_stream = malformed
        .chain(futures_util::stream::pending())
        .map(move |item| {
            let _keep = &flag;
            item
        });
    let body = stream_body(
        Body::from_stream(inner_stream.boxed()),
        StreamMachine::new("msg_e".to_string(), "m".to_string()),
        Duration::from_secs(60),
    );
    let collected = tokio::time::timeout(Duration::from_secs(5), to_bytes(body, usize::MAX))
        .await
        .expect("the body ends after the error event")
        .unwrap();
    assert_eq!(
        event_names(&parse_events(&collected)),
        ["message_start", "error"]
    );
    assert!(dropped.load(Ordering::SeqCst));
}

#[tokio::test]
async fn dropping_the_messages_body_drops_the_chat_body() {
    let dropped = Arc::new(AtomicBool::new(false));
    let flag = DropFlag(Arc::clone(&dropped));
    let inner_stream =
        futures_util::stream::pending::<Result<Bytes, std::io::Error>>().map(move |item| {
            let _keep = &flag;
            item
        });
    let body = stream_body(
        Body::from_stream(inner_stream.boxed()),
        StreamMachine::new("msg_d".to_string(), "m".to_string()),
        Duration::from_secs(60),
    );
    let mut data = body.into_data_stream();
    let first = data.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).starts_with("event: message_start"));
    assert!(!dropped.load(Ordering::SeqCst));
    drop(data);
    assert!(dropped.load(Ordering::SeqCst));
}

async fn chat_gateway(models: &[&str], loaded: &[&str]) -> TestGateway {
    let gateway = TestGateway::new(models).await;
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, loaded)
        .await;
    gateway
}

#[tokio::test]
async fn a_buffered_message_is_served_by_the_chat_route() {
    let gateway = chat_gateway(&[HYBRID_GENERATE_MODEL], &["acme/chat"]).await;
    let response = proxy_messages(
        State(Arc::clone(&gateway.state)),
        messages_request(json!({
            "model": "acme/chat",
            "max_tokens": 16,
            "metadata": {"user_id": "opaque"},
            "system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}],
        })),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["request-id"], "request-1");
    assert_eq!(response.headers()["x-sie-request-id"], "request-1");
    let body = json_body(response).await;
    assert_eq!(
        body,
        json!({
            "id": "msg_request-1",
            "type": "message",
            "role": "assistant",
            "model": "acme/chat",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "stop_sequence": null,
            "usage": {"input_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 1},
        })
    );
    let dispatched = gateway.dispatcher.dispatched();
    assert_eq!(dispatched.len(), 1);
    assert_eq!(dispatched[0].endpoint, "generate");
    assert_eq!(dispatched[0].model, "acme/chat");
}

#[tokio::test]
async fn a_streamed_message_is_served_by_the_chat_route() {
    let gateway = chat_gateway(&[HYBRID_GENERATE_MODEL], &["acme/chat"]).await;
    let response = proxy_messages(
        State(Arc::clone(&gateway.state)),
        messages_request(json!({
            "model": "acme/chat",
            "max_tokens": 16,
            "stream": true,
            "thinking": {"type": "adaptive"},
            "messages": [{"role": "user", "content": "hi"}],
        })),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    assert_eq!(response.headers()["request-id"], "request-1");
    let events = events_of(response).await;
    assert_eq!(
        event_names(&events),
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    assert_eq!(events[0]["data"]["message"]["id"], "msg_request-1");
    assert_eq!(events[2]["data"]["delta"]["text"], "ok");
    assert_eq!(
        events[4]["data"]["usage"],
        json!({"input_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 1})
    );
    assert_eq!(events[4]["data"]["delta"]["stop_reason"], "end_turn");
}

/// The test dispatcher answers every request as `request-1`, so no generated
/// id differs between the two streams and their events are compared whole.
#[tokio::test]
async fn a_streamed_message_on_the_current_anthropic_version_is_the_same_stream() {
    let gateway = chat_gateway(&[HYBRID_GENERATE_MODEL], &["acme/chat"]).await;
    gateway.dispatcher.stream_reasoning("Answer briefly.");
    let body = json!({
        "model": "acme/chat",
        "max_tokens": 16,
        "stream": true,
        "thinking": {"type": "adaptive"},
        "messages": [{"role": "user", "content": "hi"}],
    });
    let mut streams = Vec::new();
    for version in ["2023-06-01", "2026-10-21"] {
        let response = proxy_messages(
            State(Arc::clone(&gateway.state)),
            versioned_request(body.clone(), version),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK, "{version}");
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        assert_eq!(response.headers()["request-id"], "request-1", "{version}");
        streams.push(events_of(response).await);
    }
    let dispatched = gateway.dispatcher.dispatched();
    let params = gateway.dispatcher.generate_params();
    assert_eq!(dispatched.len(), 2);
    assert_eq!(dispatched[1], dispatched[0]);
    assert_eq!(params.len(), 2);
    assert_eq!(params[1], params[0]);
    let (pinned, current) = (&streams[0], &streams[1]);
    assert_eq!(current, pinned);
    assert_eq!(
        event_names(current),
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    assert_eq!(
        current[0]["data"]["message"],
        json!({
            "id": "msg_request-1", "type": "message", "role": "assistant", "model": "acme/chat",
            "content": [], "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0},
        })
    );
    assert_eq!(
        current[1]["data"]["content_block"],
        json!({"type": "thinking", "thinking": "", "signature": ""})
    );
    assert_eq!(
        current[2]["data"]["delta"],
        json!({"type": "thinking_delta", "thinking": "Answer briefly."})
    );
    assert_eq!(
        current[5]["data"]["content_block"],
        json!({"type": "text", "text": ""})
    );
    assert_eq!(
        current[6]["data"]["delta"],
        json!({"type": "text_delta", "text": "ok"})
    );
    assert_eq!(
        current[8]["data"]["delta"],
        json!({"stop_reason": "end_turn", "stop_sequence": null})
    );
}

#[tokio::test]
async fn a_worker_failure_after_output_is_an_error_event() {
    let gateway = chat_gateway(&[HYBRID_GENERATE_MODEL], &["acme/chat"]).await;
    gateway.dispatcher.fail_stream(true);
    let response = proxy_messages(
        State(Arc::clone(&gateway.state)),
        messages_request(json!({
            "model": "acme/chat",
            "max_tokens": 16,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
        })),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let events = events_of(response).await;
    assert_eq!(
        event_names(&events),
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "error"
        ]
    );
    assert_eq!(events[3]["data"]["error"]["type"], "api_error");
}

#[tokio::test]
async fn chat_refusals_come_back_in_the_anthropic_envelope() {
    let gateway = chat_gateway(
        &[HYBRID_GENERATE_MODEL, CODER_MODEL],
        &["acme/chat", "acme/coder"],
    )
    .await;
    let cases = [
        (
            json!({"model": "acme/missing", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}),
            StatusCode::NOT_FOUND,
            "not_found_error",
            None,
        ),
        (
            json!({"model": "acme/chat", "max_tokens": 16, "tools": [{"name": "t", "input_schema": {"type": "object"}}], "messages": [{"role": "user", "content": "hi"}]}),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("tools: Model 'acme/chat' does not support tool calling"),
        ),
        (
            json!({"model": "acme/coder", "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]}),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("max_tokens: 100 > 64, which is the maximum allowed number of output tokens for this model"),
        ),
        (
            json!({"model": "acme/chat", "max_tokens": 16, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}}]}]}),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("messages.0.content.0.image: Model 'acme/chat' does not support image input"),
        ),
    ];
    for (body, status, error_type, message) in cases {
        let response = proxy_messages(
            State(Arc::clone(&gateway.state)),
            messages_request(body.clone()),
        )
        .await;
        assert_eq!(response.status(), status, "{body}");
        let answer = json_body(response).await;
        assert_eq!(answer["type"], "error", "{body}");
        assert_eq!(answer["error"]["type"], error_type, "{body}");
        if let Some(message) = message {
            assert_eq!(answer["error"]["message"], message, "{body}");
        }
    }
    assert!(gateway.dispatcher.dispatched().is_empty());
}

#[tokio::test]
async fn a_tool_request_on_a_tool_model_is_dispatched() {
    let gateway = chat_gateway(&[CODER_MODEL], &["acme/coder"]).await;
    let response = proxy_messages(
        State(Arc::clone(&gateway.state)),
        messages_request(json!({
            "model": "acme/coder",
            "max_tokens": 64,
            "tools": [{"name": "Read", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}}}],
            "tool_choice": {"type": "auto"},
            "messages": [{"role": "user", "content": "read it"}],
        })),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(gateway.dispatcher.dispatched().len(), 1);
}

fn capability_model(model: &str, capabilities: &Value) -> String {
    let tools = capabilities["tools"].as_bool().unwrap();
    let image = capabilities["image"].as_bool().unwrap();
    format!(
        "sie_id: {model}\nhf_id: {model}\ninputs:\n  text: true\n  image: {image}\ntasks:\n  generate:\n    max_output_tokens: 64\n    capabilities:\n      tools: {tools}\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sglang:SGLangAdapter\n    max_batch_tokens: 8192\n"
    )
}

#[tokio::test]
async fn capability_vectors_are_refused_by_both_routes_before_dispatch() {
    let vectors = vectors("capability_vectors.json");
    for case in vectors["refusals"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let model = case["request"]["model"].as_str().unwrap();
        let yaml = capability_model(model, &case["capabilities"]);
        let gateway = chat_gateway(&[yaml.as_str()], &[model]).await;

        let translation = messages_to_chat(&case["request"], None).unwrap();
        let chat_request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(translation.chat.to_string()))
            .unwrap();
        let chat = proxy_chat(State(Arc::clone(&gateway.state)), chat_request).await;
        assert_eq!(
            chat.status().as_u16() as u64,
            case["chat"]["status"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(json_body(chat).await, case["chat"]["body"], "{name}");

        let response = proxy_messages(
            State(Arc::clone(&gateway.state)),
            messages_request(case["request"].clone()),
        )
        .await;
        let expect = &case["expect"];
        assert_eq!(
            response.status().as_u16() as u64,
            expect["status"].as_u64().unwrap(),
            "{name}"
        );
        for (header, value) in expect["headers"].as_object().unwrap() {
            assert_eq!(
                response
                    .headers()
                    .get(header.as_str())
                    .map(|v| v.to_str().unwrap()),
                value.as_str(),
                "{name}: {header}"
            );
        }
        let body = json_body(response).await;
        assert_eq!(body["type"], "error", "{name}");
        assert_eq!(body["error"]["type"], expect["type"], "{name}");
        assert_eq!(body["error"]["message"], expect["message"], "{name}");
        assert!(gateway.dispatcher.dispatched().is_empty(), "{name}");
    }
}

/// A chat model that reads images, an encode-only model that also takes image
/// input, and a text-only chat model.
fn image_input_gateway_models() -> [String; 3] {
    let text = json!({"tools": false, "image": false});
    let vision = json!({"tools": false, "image": true});
    [
        capability_model("acme/text", &text),
        capability_model("acme/vision", &vision),
        "sie_id: acme/clip\nhf_id: acme/clip\ninputs:\n  text: true\n  image: true\ntasks:\n  encode:\n    dense:\n      dim: 2\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter\n    max_batch_tokens: 4096\n".to_string(),
    ]
}

const ONE_PIXEL_PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

/// What `/v1/chat/completions` and `/v1/messages` answer for one image sent
/// to `model`: status, `X-SIE-Error-Code` and body, chat first.
async fn image_refusals(
    gateway: &TestGateway,
    model: &str,
) -> [(StatusCode, Option<String>, Value); 2] {
    let chat_body = json!({
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{ONE_PIXEL_PNG}")}},
        ]}],
    });
    let chat_request = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(chat_body.to_string()))
        .unwrap();
    let chat = proxy_chat(State(Arc::clone(&gateway.state)), chat_request).await;
    let messages = proxy_messages(
        State(Arc::clone(&gateway.state)),
        messages_request(json!({
            "model": model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ONE_PIXEL_PNG}},
            ]}],
        })),
    )
    .await;
    let mut answers = Vec::new();
    for response in [chat, messages] {
        let status = response.status();
        let code = response
            .headers()
            .get("x-sie-error-code")
            .map(|value| value.to_str().unwrap().to_string());
        answers.push((status, code, json_body(response).await));
    }
    assert!(gateway.dispatcher.dispatched().is_empty());
    answers.try_into().unwrap()
}

#[tokio::test]
async fn an_image_for_a_text_only_chat_model_names_a_model_that_reads_images() {
    let models = image_input_gateway_models();
    let models: Vec<&str> = models.iter().map(String::as_str).collect();
    let gateway = chat_gateway(&models, &["acme/text", "acme/vision"]).await;
    let [chat, messages] = image_refusals(&gateway, "acme/text").await;
    // The chat handler leaves `X-SIE-Error-Code` to the caller's stack, and
    // the Messages envelope carries the code only in that header.
    assert_eq!(
        chat,
        (
            StatusCode::BAD_REQUEST,
            None,
            json!({"error": {
                "message": "Model 'acme/text' does not support image input. A model that does: 'acme/vision'.",
                "type": "invalid_request_error",
                "param": "messages",
                "code": "unsupported_field",
            }}),
        )
    );
    assert_eq!(
        messages,
        (
            StatusCode::BAD_REQUEST,
            Some("unsupported_field".to_string()),
            json!({
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "messages.0.content.1.image: Model 'acme/text' does not support image input. A model that does: 'acme/vision'.",
                },
                "request_id": null,
            }),
        )
    );
}

#[tokio::test]
async fn a_translation_refusal_publishes_nothing() {
    let gateway = chat_gateway(&[HYBRID_GENERATE_MODEL], &["acme/chat"]).await;
    let response = proxy_messages(
        State(Arc::clone(&gateway.state)),
        messages_request(json!({
            "model": "acme/chat",
            "max_tokens": 16,
            "output_config": {"format": {"type": "json_schema"}},
            "messages": [{"role": "user", "content": "hi"}],
        })),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(response.headers()["x-sie-error-code"], "INVALID_REQUEST");
    let body = json_body(response).await;
    assert_eq!(
        body,
        json!({
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "output_config.format: Extra inputs are not permitted"},
            "request_id": null,
        })
    );
    assert!(gateway.dispatcher.dispatched().is_empty());
}

#[tokio::test]
async fn the_header_the_current_anthropic_clients_send_is_served() {
    let gateway = chat_gateway(&[HYBRID_GENERATE_MODEL], &["acme/chat"]).await;
    let body = json!({"model": "acme/chat", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]});
    let response = proxy_messages(
        State(Arc::clone(&gateway.state)),
        versioned_request(body.clone(), "2026-10-21"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json_body(response).await["content"][0]["text"], "ok");
    assert_eq!(gateway.dispatcher.dispatched().len(), 1);

    for version in ["2027-01-01", ""] {
        let response = proxy_messages(
            State(Arc::clone(&gateway.state)),
            versioned_request(body.clone(), version),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{version}");
        let answer = json_body(response).await;
        assert_eq!(
            answer["error"]["message"],
            "anthropic-version: only 2023-06-01 and 2026-10-21 are supported",
            "{version}"
        );
    }
    let mut sampled = body;
    sampled["temperature"] = json!(0.2);
    let response = proxy_messages(
        State(Arc::clone(&gateway.state)),
        versioned_request(sampled, "2026-10-21"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(gateway.dispatcher.dispatched().len(), 1);
}

#[tokio::test]
async fn a_publish_failure_is_an_overloaded_error() {
    let gateway = chat_gateway(&[HYBRID_GENERATE_MODEL], &["acme/chat"]).await;
    gateway.dispatcher.refuse_generation();
    for stream in [false, true] {
        let response = proxy_messages(
            State(Arc::clone(&gateway.state)),
            messages_request(json!({
                "model": "acme/chat",
                "max_tokens": 16,
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}],
            })),
        )
        .await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "stream={stream}"
        );
        let body = json_body(response).await;
        assert_eq!(body["error"]["type"], "overloaded_error", "stream={stream}");
    }
}

#[tokio::test]
async fn the_router_serves_messages_and_renders_its_refusals() {
    let gateway = chat_gateway(&[HYBRID_GENERATE_MODEL], &["acme/chat"]).await;
    let mut config = (*gateway.state.config).clone();
    config.auth_mode = "token".to_string();
    config.auth_tokens = vec!["secret".to_string()];
    let router = crate::server::create_router(Arc::clone(&gateway.state), Arc::new(config));
    let body = json!({"model": "acme/chat", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]});

    let unauthenticated = router
        .clone()
        .oneshot(messages_request(body.clone()))
        .await
        .unwrap();
    assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        json_body(unauthenticated).await["error"]["type"],
        "authentication_error"
    );

    let authorized = |method: Method, uri: &str, body: Value| {
        Request::builder()
            .method(method)
            .uri(uri)
            .header("authorization", "Bearer secret")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    };
    let served = router
        .clone()
        .oneshot(authorized(
            Method::POST,
            "/v1/messages?beta=true",
            body.clone(),
        ))
        .await
        .unwrap();
    assert_eq!(served.status(), StatusCode::OK);
    assert_eq!(json_body(served).await["content"][0]["text"], "ok");

    let count = router
        .clone()
        .oneshot(authorized(
            Method::POST,
            "/v1/messages/count_tokens",
            body.clone(),
        ))
        .await
        .unwrap();
    assert_eq!(count.status(), StatusCode::NOT_FOUND);
    assert_eq!(json_body(count).await["error"]["type"], "not_found_error");

    let wrong_method = router
        .clone()
        .oneshot(authorized(Method::GET, "/v1/messages", Value::Null))
        .await
        .unwrap();
    assert_eq!(wrong_method.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(
        json_body(wrong_method).await["error"]["type"],
        "invalid_request_error"
    );

    let other = router
        .oneshot(authorized(Method::POST, "/v1/unknown", body))
        .await
        .unwrap();
    assert_eq!(other.status(), StatusCode::NOT_FOUND);
    let other_body = to_bytes(other.into_body(), usize::MAX).await.unwrap();
    assert!(
        serde_json::from_slice::<Value>(&other_body)
            .map_or(true, |value| value.get("type") != Some(&json!("error"))),
        "only the Messages paths take the Anthropic envelope"
    );
}

#[test]
fn dispatch_inputs_compose_the_translation_with_the_chat_seam() {
    let (model, params) = messages_dispatch_inputs(&json!({
        "model": "acme/chat",
        "max_tokens": 48,
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .unwrap();
    assert_eq!(model, "acme/chat");
    assert_eq!(params.generate.as_ref().unwrap().max_new_tokens, 48);
    let refused = messages_dispatch_inputs(&json!({"model": "acme/chat"})).unwrap_err();
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn an_oversized_body_is_request_too_large() {
    let gateway = chat_gateway(&[HYBRID_GENERATE_MODEL], &["acme/chat"]).await;
    let padding = "x".repeat(super::MAX_MESSAGES_BODY + 1);
    let response = proxy_messages(
        State(Arc::clone(&gateway.state)),
        Request::builder()
            .method(Method::POST)
            .uri("/v1/messages")
            .body(Body::from(padding))
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        json_body(response).await["error"]["type"],
        "request_too_large"
    );
}

fn short_message() -> Request {
    messages_request(json!({
        "model": "acme/chat",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    }))
}

#[tokio::test]
async fn the_inner_request_carries_only_allowlisted_headers() {
    let gateway = chat_gateway(&[HYBRID_GENERATE_MODEL], &["acme/chat"]).await;
    let mut request = short_message();
    add_reentry_headers(request.headers_mut());
    let (response, inner) =
        with_inner_requests(proxy_messages(State(Arc::clone(&gateway.state)), request)).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_inner_request_headers(&inner);
}

#[tokio::test]
async fn the_callers_extensions_reach_the_model_policy_of_the_inner_request() {
    let mut gateway = chat_gateway(&[HYBRID_GENERATE_MODEL], &["acme/chat"]).await;
    gateway.install_policy(Arc::new(CallerOnly));
    let hidden = proxy_messages(State(Arc::clone(&gateway.state)), short_message()).await;
    assert_eq!(hidden.status(), StatusCode::NOT_FOUND);
    assert!(gateway.dispatcher.dispatched().is_empty());
    let mut request = short_message();
    request.extensions_mut().insert(Caller);
    let response = proxy_messages(State(Arc::clone(&gateway.state)), request).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(gateway.dispatcher.dispatched().len(), 1);
}

#[tokio::test]
async fn a_translation_fault_is_gateway_owned() {
    let answer = Response::new(Body::from("not json"));
    let fault = super::buffered_message(answer, "acme/chat", "request-9").await;
    assert_eq!(fault.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        fault
            .extensions()
            .get::<crate::http_error::GatewayOwnedFault>()
            .map(|fault| fault.stage),
        Some("translate_chat_response")
    );
}

/// Hides every model whose id starts with its prefix.
struct HidesPrefix(&'static str);

impl crate::server::ModelAccessPolicy for HidesPrefix {
    fn visible(&self, resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        !resolved_model.starts_with(self.0)
    }
}

#[tokio::test]
async fn the_image_refusal_names_the_first_three_image_models_the_caller_may_list() {
    let vision = json!({"tools": false, "image": true});
    let mut models = vec![capability_model(
        "acme/text",
        &json!({"tools": false, "image": false}),
    )];
    for id in [
        "acme/v-d",
        "acme/v-b",
        "acme/a-hidden",
        "acme/v-c",
        "acme/v-a",
    ] {
        models.push(capability_model(id, &vision));
    }
    let models: Vec<&str> = models.iter().map(String::as_str).collect();
    let mut gateway = TestGateway::new(&models).await;
    gateway.install_policy(Arc::new(HidesPrefix("acme/a-")));
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &["acme/text"])
        .await;
    let [chat, messages] = image_refusals(&gateway, "acme/text").await;
    let named = "Model 'acme/text' does not support image input. \
                 Models that do: 'acme/v-a', 'acme/v-b', 'acme/v-c'.";
    assert_eq!(chat.0, StatusCode::BAD_REQUEST);
    assert_eq!(chat.2["error"]["message"], named);
    assert_eq!(chat.2["error"]["code"], "unsupported_field");
    assert_eq!(messages.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        messages.2["error"]["message"],
        format!("messages.0.content.1.image: {named}")
    );
}

#[tokio::test]
async fn the_image_refusal_names_no_model_when_none_reads_images() {
    let models = image_input_gateway_models();
    // The text-only chat model and the encode-only image model, without the
    // chat model that reads images.
    let models = [models[0].as_str(), models[2].as_str()];
    let gateway = chat_gateway(&models, &["acme/text"]).await;
    let [chat, messages] = image_refusals(&gateway, "acme/text").await;
    assert_eq!(chat.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        chat.2["error"]["message"],
        "Model 'acme/text' does not support image input"
    );
    assert_eq!(
        messages.2["error"]["message"],
        "messages.0.content.1.image: Model 'acme/text' does not support image input"
    );
}

/// Refuses to serve every model whose id starts with its prefix.
struct RefusesPrefix(&'static str);

impl crate::server::ModelAccessPolicy for RefusesPrefix {
    fn visible(&self, _resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        true
    }

    fn serving_refusal(
        &self,
        resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<Response> {
        resolved_model
            .starts_with(self.0)
            .then(|| StatusCode::FORBIDDEN.into_response())
    }
}

#[tokio::test]
async fn the_image_refusal_names_no_model_the_deployment_does_not_serve() {
    let vision = json!({"tools": false, "image": true});
    let models = [
        capability_model("acme/text", &json!({"tools": false, "image": false})),
        capability_model("acme/v-a", &vision),
        capability_model("acme/v-b", &vision),
    ];
    let models: Vec<&str> = models.iter().map(String::as_str).collect();
    let mut gateway = TestGateway::new(&models).await;
    gateway.install_policy(Arc::new(RefusesPrefix("acme/v-a")));
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &["acme/text"])
        .await;
    let [chat, _] = image_refusals(&gateway, "acme/text").await;
    assert_eq!(
        chat.2["error"]["message"],
        "Model 'acme/text' does not support image input. A model that does: 'acme/v-b'."
    );
}

#[tokio::test]
async fn the_native_generate_image_refusal_names_a_model_that_reads_images() {
    let models = image_input_gateway_models();
    let models: Vec<&str> = models.iter().map(String::as_str).collect();
    let gateway = chat_gateway(&models, &["acme/text", "acme/vision"]).await;
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/generate/acme__text")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "prompt": "what is this?",
                "max_new_tokens": 8,
                "images": [{"data": ONE_PIXEL_PNG, "format": "png"}],
            })
            .to_string(),
        ))
        .unwrap();
    let response =
        crate::handlers::proxy::proxy_generate(State(Arc::clone(&gateway.state)), request)
            .await
            .into_response();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        json_body(response).await,
        json!({"error": {
            "message": "Model 'acme/text' does not support image input. A model that does: 'acme/vision'.",
            "type": "invalid_request_error",
            "param": "images",
            "code": "unsupported_field",
        }})
    );
    assert!(gateway.dispatcher.dispatched().is_empty());
}
