//! Pins how the unary routes (encode, score, extract) classify a batch whose
//! failed items all carry one worker error code: the caller-fixable `400`, the
//! retryable `503` with its `Retry-After`, and the terminal client errors with
//! their status. Each row is today's answer, so a refactor of the classifiers
//! that changes one fails here. A batch whose items carry different codes is
//! classified by none of them.

use super::*;
use crate::handlers::test_support::{TestGateway, LOCAL_ENCODE_MODEL, LOCAL_LANE};
use axum::body::to_bytes;

/// Every worker error code the queue admits on the streamed path,
/// `QUEUE_FULL`, the two codes `worker_error_http_status` has no row for
/// (`INVALID_INPUT` and `INFERENCE_ERROR`), and one code no table knows.
const CODES: &[&str] = &[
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
    "QUEUE_FULL",
    "INVALID_INPUT",
    "INFERENCE_ERROR",
    "SOMETHING_NEW",
];

fn failed(code: Option<&str>, message: &str) -> publisher::WorkResult {
    publisher::WorkResult {
        work_item_id: "req.0".to_string(),
        request_id: "req".to_string(),
        item_index: 0,
        success: false,
        result_msgpack: Vec::new(),
        error: Some(message.to_string()),
        error_code: code.map(str::to_string),
        inference_ms: None,
        queue_ms: None,
        processing_ms: None,
        worker_id: None,
        tokenization_ms: None,
        postprocessing_ms: None,
        payload_fetch_ms: None,
        units: None,
        worker_direct: false,
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        retry_after_s: None,
    }
}

/// One code and the unary classifiers' answers for a batch whose failed
/// items all carry it.
struct Row {
    code: &'static str,
    /// `unanimous_client_error_code`: a caller-fixable `400`.
    client: Option<&'static str>,
    /// `unanimous_retryable_error_code`.
    retryable: Option<&'static str>,
    /// `unanimous_terminal_client_error`: status and code.
    terminal: Option<(u16, &'static str)>,
}

const fn none(code: &'static str) -> Row {
    Row {
        code,
        client: None,
        retryable: None,
        terminal: None,
    }
}

const fn client(code: &'static str) -> Row {
    Row {
        client: Some(code),
        ..none(code)
    }
}

const fn retryable(code: &'static str) -> Row {
    Row {
        retryable: Some(code),
        ..none(code)
    }
}

const fn terminal(code: &'static str, status: u16) -> Row {
    Row {
        terminal: Some((status, code)),
        ..none(code)
    }
}

/// Today's answers, one row per code in [`CODES`].
const ROWS: &[Row] = &[
    none("inference_error"),
    none("grammar_compile_failed"),
    terminal("INPUT_TOO_LONG", 400),
    retryable("MODEL_LOADING"),
    none("MODEL_OUTPUT_PARSE_ERROR"),
    retryable("RESOURCE_EXHAUSTED"),
    terminal("COLD_START_RATE_LIMITED", 429),
    retryable("LORA_LOADING"),
    none("MODEL_LOAD_FAILED"),
    terminal("PAYLOAD_TOO_LARGE", 413),
    none("cancelled"),
    none("context_exceeded"),
    none("empty_model_output"),
    none("invalid_guard_verdict"),
    none("grammar_invalid"),
    client("invalid_request"),
    none("parallel_tool_calls_violated"),
    none("rate_limit_exceeded"),
    none("tool_call_parse_error"),
    none("transport_failure"),
    client("unsupported_field"),
    retryable("QUEUE_FULL"),
    terminal("INVALID_INPUT", 400),
    none("INFERENCE_ERROR"),
    none("SOMETHING_NEW"),
];

#[test]
fn the_rows_are_exactly_the_codes() {
    let rows: Vec<&str> = ROWS.iter().map(|row| row.code).collect();
    assert_eq!(rows, CODES);
}

#[test]
fn a_unanimous_batch_is_classified_by_its_row() {
    for row in ROWS {
        let (a, b) = (failed(Some(row.code), "one"), failed(Some(row.code), "two"));
        let errors = vec![&a, &b];
        assert_eq!(
            unanimous_retryable_error_code(&errors),
            row.retryable,
            "{}",
            row.code
        );
        assert_eq!(
            unanimous_terminal_client_error(&errors).map(|(status, code)| (status.as_u16(), code)),
            row.terminal,
            "{}",
            row.code
        );
        assert_eq!(
            unanimous_client_error_code(&errors),
            row.client,
            "{}",
            row.code
        );
    }
}

#[test]
fn a_mixed_batch_is_classified_by_none() {
    for row in ROWS {
        let first = failed(Some(row.code), "one");
        for other in [failed(Some("SOMETHING_NEW"), "two"), failed(None, "two")] {
            for errors in [vec![&first, &other], vec![&other, &first]] {
                assert_eq!(
                    unanimous_retryable_error_code(&errors),
                    None,
                    "{}",
                    row.code
                );
                assert_eq!(
                    unanimous_terminal_client_error(&errors),
                    None,
                    "{}",
                    row.code
                );
                assert_eq!(unanimous_client_error_code(&errors), None, "{}", row.code);
            }
        }
    }
}

#[test]
fn a_retryable_code_answers_503_with_its_retry_hint() {
    // (code, `Retry-After` without a worker hint). A hint from 1 to 60
    // seconds replaces it. `X-SIE-Error-Code` is the code.
    for (code, retry_after) in [
        ("RESOURCE_EXHAUSTED", "5"),
        ("MODEL_LOADING", "5"),
        ("LORA_LOADING", "5"),
        ("QUEUE_FULL", "5"),
    ] {
        for (hint, expected) in [
            (None, retry_after),
            (Some(12), "12"),
            (Some(61), retry_after),
        ] {
            let response = build_retryable_error_response(code, "busy", hint);
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE, "{code}");
            assert_eq!(
                response.headers()["retry-after"],
                expected,
                "{code} {hint:?}"
            );
            assert_eq!(response.headers()["x-sie-error-code"], code, "{code}");
        }
    }
}

/// What native encode answers when its only item fails with the code.
#[derive(Debug, PartialEq, Eq)]
struct Answer {
    status: u16,
    retry_after: Option<&'static str>,
    sie_code: Option<&'static str>,
    body: String,
}

fn all_items_failed(code: &str) -> Answer {
    Answer {
        status: 500,
        retry_after: None,
        sie_code: None,
        body: json!({"error": "all_items_failed", "details": [
            {"item_index": 0, "error": "the worker refused", "code": code},
        ]})
        .to_string(),
    }
}

fn retry(code: &'static str) -> Answer {
    Answer {
        status: 503,
        retry_after: Some("5"),
        sie_code: Some(code),
        body: json!({"error": {"code": code, "message": "the worker refused"}}).to_string(),
    }
}

fn detail(status: u16, code: &'static str, header: bool) -> Answer {
    Answer {
        status,
        retry_after: None,
        sie_code: header.then_some(code),
        body: json!({"detail": {"code": code, "message": "the worker refused"}}).to_string(),
    }
}

fn expected_answer(code: &'static str) -> Answer {
    match code {
        "MODEL_LOADING" | "RESOURCE_EXHAUSTED" | "LORA_LOADING" | "QUEUE_FULL" => retry(code),
        "INPUT_TOO_LONG" | "INVALID_INPUT" => detail(400, code, true),
        "COLD_START_RATE_LIMITED" => detail(429, code, true),
        // The oversized-result check answers before the classifiers.
        "PAYLOAD_TOO_LARGE" => detail(413, code, true),
        "invalid_request" | "unsupported_field" => Answer {
            sie_code: None,
            ..detail(400, "INVALID_REQUEST", false)
        },
        // The transport check answers before the classifiers.
        "transport_failure" => Answer {
            status: 503,
            retry_after: None,
            sie_code: Some("transport_failure"),
            body: json!({"detail": {
                "code": "transport_failure",
                "message": "Worker result transport validation failed",
            }})
            .to_string(),
        },
        "MODEL_LOAD_FAILED" => Answer {
            status: 502,
            retry_after: None,
            sie_code: Some("MODEL_LOAD_FAILED"),
            body: json!({"error": {
                "code": "MODEL_LOAD_FAILED",
                "message": "The requested model failed to load.",
                "error_class": "MODEL_LOAD_FAILED",
                "attempts": 1,
                "permanent": true,
            }})
            .to_string(),
        },
        code => all_items_failed(code),
    }
}

#[tokio::test]
async fn native_encode_answers_each_code_with_its_row() {
    for code in CODES {
        let gateway = TestGateway::new(&[LOCAL_ENCODE_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/local"])
            .await;
        gateway
            .dispatcher
            .fail_encode_item(0, code, "the worker refused");
        let request = Request::post("/v1/encode/acme/local")
            .header("content-type", "application/json")
            .body(Body::from(json!({"items": [{"text": "a"}]}).to_string()))
            .expect("request");
        let response = proxy_request(State(Arc::clone(&gateway.state)), request, "encode")
            .await
            .into_response();
        let header = |name: &str| {
            response
                .headers()
                .get(name)
                .map(|value| value.to_str().expect("ascii").to_string())
        };
        let (retry_after, sie_code) = (header("retry-after"), header("x-sie-error-code"));
        let status = response.status().as_u16();
        let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
        let expected = expected_answer(code);
        assert_eq!(status, expected.status, "{code}");
        assert_eq!(retry_after.as_deref(), expected.retry_after, "{code}");
        assert_eq!(sie_code.as_deref(), expected.sie_code, "{code}");
        assert_eq!(String::from_utf8_lossy(&bytes), expected.body, "{code}");
    }
}
