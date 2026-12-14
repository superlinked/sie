//! Pins what a buffered client sees for each worker error code: the HTTP
//! status, the OpenAI `error.type`, and the `Retry-After` hint. The rows are
//! today's values, so a refactor of the mapping that changes one fails here.
//! The rows hold the OpenAI-compatible routes' type. The native generate
//! route differs only for an input over the context window.

use super::*;
use axum::body::to_bytes;
use std::collections::BTreeSet;

/// One worker error code and what the buffered surface answers for it.
struct Row {
    code: &'static str,
    status: u16,
    openai_type: &'static str,
    /// `Retry-After` and canonical code without a worker hint.
    retry: Option<(&'static str, &'static str)>,
    /// `Retry-After` when the worker sends a valid 12 second hint.
    hinted_retry: Option<&'static str>,
}

const fn row(code: &'static str, status: u16, openai_type: &'static str) -> Row {
    Row {
        code,
        status,
        openai_type,
        retry: None,
        hinted_retry: None,
    }
}

const fn retryable(
    code: &'static str,
    status: u16,
    openai_type: &'static str,
    retry: (&'static str, &'static str),
) -> Row {
    Row {
        code,
        status,
        openai_type,
        retry: Some(retry),
        hinted_retry: Some("12"),
    }
}

/// Every code the queue admits from a worker, plus `QUEUE_FULL`, which the
/// tables map although the streamed allowlist does not admit it.
const ROWS: &[Row] = &[
    row("inference_error", 500, "server_error"),
    row("grammar_compile_failed", 500, "server_error"),
    row("INPUT_TOO_LONG", 400, "invalid_request_error"),
    retryable("MODEL_LOADING", 503, "server_error", ("5", "MODEL_LOADING")),
    row("MODEL_OUTPUT_PARSE_ERROR", 500, "server_error"),
    retryable(
        "RESOURCE_EXHAUSTED",
        503,
        "server_error",
        ("5", "RESOURCE_EXHAUSTED"),
    ),
    row("COLD_START_RATE_LIMITED", 429, "rate_limit_error"),
    retryable("LORA_LOADING", 503, "server_error", ("5", "LORA_LOADING")),
    row("MODEL_LOAD_FAILED", 502, "server_error"),
    row("PAYLOAD_TOO_LARGE", 413, "invalid_request_error"),
    row("cancelled", 408, "server_error"),
    row("context_exceeded", 400, "invalid_request_error"),
    row("empty_model_output", 500, "server_error"),
    row("invalid_guard_verdict", 500, "server_error"),
    row("grammar_invalid", 500, "server_error"),
    row("invalid_request", 400, "invalid_request_error"),
    row("parallel_tool_calls_violated", 500, "server_error"),
    retryable(
        "rate_limit_exceeded",
        429,
        "rate_limit_error",
        ("1", "RATE_LIMIT"),
    ),
    row("tool_call_parse_error", 500, "server_error"),
    row("transport_failure", 503, "server_error"),
    row("unsupported_field", 400, "invalid_request_error"),
    retryable("QUEUE_FULL", 503, "server_error", ("5", "QUEUE_FULL")),
];

const NOT_ADMITTED: &[&str] = &["QUEUE_FULL"];

/// Mirrors the arms of `client_safe_worker_error_code` in
/// `queue/streaming.rs`, the codes the queue admits from a worker.
const ADMITTED: &[&str] = &[
    "inference_error",
    "grammar_compile_failed",
    "INPUT_TOO_LONG",
    "MODEL_LOADING",
    "MODEL_OUTPUT_PARSE_ERROR",
    "RESOURCE_EXHAUSTED",
    "COLD_START_RATE_LIMITED",
    "LORA_LOADING",
    "MODEL_LOAD_FAILED",
    "PAYLOAD_TOO_LARGE",
    "cancelled",
    "context_exceeded",
    "empty_model_output",
    "invalid_guard_verdict",
    "grammar_invalid",
    "invalid_request",
    "parallel_tool_calls_violated",
    "rate_limit_exceeded",
    "tool_call_parse_error",
    "transport_failure",
    "unsupported_field",
];

#[test]
fn pinned_rows_are_exactly_the_admitted_worker_codes() {
    // The allowlist is a `match`, so count its arms in the source: an arm
    // added there without a line in `ADMITTED` fails here.
    let source = include_str!("../../queue/streaming.rs");
    let start = source
        .find("pub(crate) fn client_safe_worker_error_code(")
        .expect("allowlist function");
    let end = start
        + source[start..]
            .find("_ => \"inference_error\"")
            .expect("allowlist fallback arm");
    let arms = source[start..end].matches("=>").count();
    let admitted: BTreeSet<&str> = ADMITTED.iter().copied().collect();
    assert_eq!(admitted.len(), ADMITTED.len(), "ADMITTED has a duplicate");
    assert_eq!(arms, admitted.len(), "allowlist arms and ADMITTED differ");
    for code in ADMITTED {
        assert_eq!(client_safe_worker_error_code(code), *code, "{code}");
    }
    assert_eq!(
        client_safe_worker_error_code("SOMETHING_NEW"),
        "inference_error"
    );

    let pinned: BTreeSet<&str> = ROWS
        .iter()
        .map(|row| row.code)
        .filter(|code| !NOT_ADMITTED.contains(code))
        .collect();
    assert_eq!(pinned, admitted);
    for code in NOT_ADMITTED {
        assert_ne!(client_safe_worker_error_code(code), *code, "{code}");
    }
}

#[test]
fn buffered_tables_answer_each_worker_code_as_today() {
    for row in ROWS {
        assert_eq!(
            worker_error_http_status(row.code).as_u16(),
            row.status,
            "status of {}",
            row.code
        );
        assert_eq!(
            worker_error_openai_type(row.code),
            row.openai_type,
            "type of {}",
            row.code
        );
        assert_eq!(
            worker_error_retry_after(row.code, None),
            row.retry
                .map(|(after, canonical)| (after.to_string(), canonical)),
            "retry of {}",
            row.code
        );
        assert_eq!(
            worker_error_retry_after(row.code, Some(12)).map(|(after, _)| after),
            row.hinted_retry.map(str::to_string),
            "hinted retry of {}",
            row.code
        );
    }
}

#[test]
fn a_code_outside_the_tables_is_a_server_error_without_a_retry_hint() {
    assert_eq!(
        worker_error_http_status("SOMETHING_NEW"),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    assert_eq!(worker_error_openai_type("SOMETHING_NEW"), "server_error");
    assert_eq!(worker_error_retry_after("SOMETHING_NEW", Some(12)), None);
}

/// The buffered answers that are not the row's own type and code, and the
/// `X-SIE-Error-Code` each sends: (route, worker code, `error.type`,
/// `error.code`, header). Every other admitted row answers with its own type
/// and code, and a header only for a retryable code.
const RENAMED: &[(RouteKind, &str, &str, &str, Option<&str>)] = &[
    (
        RouteKind::Compatibility,
        "INPUT_TOO_LONG",
        "invalid_request_error",
        "context_length_exceeded",
        Some("INPUT_TOO_LONG"),
    ),
    (
        RouteKind::Compatibility,
        "context_exceeded",
        "invalid_request_error",
        "context_length_exceeded",
        Some("context_exceeded"),
    ),
    (
        RouteKind::Compatibility,
        "PAYLOAD_TOO_LARGE",
        "invalid_request_error",
        "invalid_request",
        Some("PAYLOAD_TOO_LARGE"),
    ),
    (
        RouteKind::Native,
        "INPUT_TOO_LONG",
        "context_length_exceeded",
        "INPUT_TOO_LONG",
        None,
    ),
    (
        RouteKind::Native,
        "context_exceeded",
        "context_length_exceeded",
        "context_exceeded",
        None,
    ),
    (
        RouteKind::Native,
        "PAYLOAD_TOO_LARGE",
        "invalid_request_error",
        "invalid_request",
        Some("PAYLOAD_TOO_LARGE"),
    ),
];

#[tokio::test]
async fn buffered_worker_error_response_carries_the_pinned_row() {
    let routes = [RouteKind::Compatibility, RouteKind::Native];
    for (route, row) in routes.into_iter().flat_map(|route| {
        ROWS.iter()
            .filter(|row| !NOT_ADMITTED.contains(&row.code))
            .map(move |row| (route, row))
    }) {
        let response = build_streaming_error_response(
            &StreamingDriverErr::WorkerError {
                code: row.code.to_string(),
                message: "the worker failed".to_string(),
                param: None,
                retry_after_s: None,
                reason: None,
                request_id: "req-1".to_string(),
                attempt_id: "attempt-1".to_string(),
            },
            route,
        );
        assert_eq!(response.status().as_u16(), row.status, "{}", row.code);
        let header = |name: &str| {
            response
                .headers()
                .get(name)
                .map(|value| value.to_str().unwrap().to_string())
        };
        let retry_after = row.retry.map(|(after, _)| after.to_string());
        assert_eq!(header("retry-after"), retry_after, "{}", row.code);
        let renamed = RENAMED
            .iter()
            .find(|(on, code, ..)| *on == route && *code == row.code);
        let (wire_type, wire_code, sie_code) = match (row.code, renamed) {
            // The permanent load failure keeps its own SIE-native envelope.
            ("MODEL_LOAD_FAILED", _) => (None, "MODEL_LOAD_FAILED", Some("MODEL_LOAD_FAILED")),
            (_, Some(&(_, _, wire_type, wire_code, sie_code))) => {
                (Some(wire_type), wire_code, sie_code)
            }
            (code, None) => (
                Some(row.openai_type),
                code,
                row.retry.map(|(_, canonical)| canonical),
            ),
        };
        assert_eq!(
            header("x-sie-error-code").as_deref(),
            sie_code,
            "{}",
            row.code
        );

        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(
            body["error"].get("type").and_then(|t| t.as_str()),
            wire_type,
            "{}",
            row.code
        );
        assert_eq!(body["error"]["code"], wire_code, "{}", row.code);
    }
}

/// A worker's output-cap refusal is `context_exceeded` with the parameter
/// `max_new_tokens`. The OpenAI-compatible routes answer it as an invalid
/// request on `max_tokens`, so clients that trim the prompt on
/// `context_length_exceeded` do not. The native route keeps its body and now
/// names the parameter.
#[tokio::test]
async fn buffered_output_cap_is_an_invalid_request_on_max_tokens() {
    for (route, header, error) in [
        (
            RouteKind::Compatibility,
            Some("context_exceeded"),
            serde_json::json!({
                "type": "invalid_request_error",
                "code": "invalid_request",
                "param": "max_tokens",
            }),
        ),
        (
            RouteKind::Native,
            None,
            serde_json::json!({
                "type": "context_length_exceeded",
                "code": "context_exceeded",
                "param": "max_new_tokens",
            }),
        ),
    ] {
        let response = build_streaming_error_response(
            &StreamingDriverErr::WorkerError {
                code: "context_exceeded".to_string(),
                message: "max_new_tokens (9) exceeds model cap (8)".to_string(),
                param: Some("max_new_tokens".to_string()),
                retry_after_s: None,
                reason: None,
                request_id: "req-1".to_string(),
                attempt_id: "attempt-1".to_string(),
            },
            route,
        );
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{route:?}");
        assert_eq!(
            response
                .headers()
                .get("x-sie-error-code")
                .map(|value| value.to_str().unwrap()),
            header,
            "{route:?}"
        );
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        for (field, value) in error.as_object().unwrap() {
            assert_eq!(&body["error"][field.as_str()], value, "{route:?} {field}");
        }
    }
}

#[test]
fn buffered_finish_reasons_use_the_openai_vocabulary() {
    for (sie, openai) in [
        ("stop", "stop"),
        ("length", "length"),
        ("tool_calls", "tool_calls"),
        ("content_filter", "content_filter"),
        ("function_call", "function_call"),
        ("cancelled", "stop"),
        ("error", "stop"),
        ("something_new", "stop"),
    ] {
        assert_eq!(map_chat_finish_reason(sie), openai, "{sie}");
    }
}

/// The answers in `conformance/openai_generation/context_length_vectors.json`,
/// which the SIE SDKs classify from the same file.
#[tokio::test]
async fn context_length_vectors_are_what_the_compatible_routes_answer() {
    let vectors: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../conformance/openai_generation/context_length_vectors.json"
    ))
    .unwrap();
    let cases = vectors["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let code = case["code"].as_str().unwrap();
        let message = case["message"].as_str().unwrap();
        let response = match case["source"].as_str().unwrap() {
            "worker" => build_streaming_error_response(
                &StreamingDriverErr::WorkerError {
                    code: code.to_string(),
                    message: message.to_string(),
                    param: case["param"].as_str().map(str::to_string),
                    retry_after_s: None,
                    reason: None,
                    request_id: "req-1".to_string(),
                    attempt_id: "attempt-1".to_string(),
                },
                RouteKind::Compatibility,
            ),
            "item" => {
                let error = serde_json::json!({"code": code, "message": message});
                failed_input_response(case["param"].as_str().unwrap(), error.as_object().unwrap())
            }
            other => panic!("{name}: unknown source {other}"),
        };
        assert_eq!(
            u64::from(response.status().as_u16()),
            case["status"].as_u64().unwrap(),
            "{name}"
        );
        for (header, value) in case["headers"].as_object().unwrap() {
            assert_eq!(
                response.headers()[header.as_str()].to_str().unwrap(),
                value.as_str().unwrap(),
                "{name}: {header}"
            );
        }
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        for (field, value) in case["body"]["error"].as_object().unwrap() {
            assert_eq!(&body["error"][field.as_str()], value, "{name}: {field}");
        }
    }
}
