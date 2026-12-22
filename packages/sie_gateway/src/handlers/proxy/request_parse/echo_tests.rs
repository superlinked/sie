//! The native generate parsers repeat a field name or value the caller chose,
//! in the message and in `param`. A value over 64 characters is cut to its
//! first 64, counted in characters, so a multibyte value is cut whole.

use super::*;
use axum::body::to_bytes;

/// Which value a case repeats: a JSON key or the `options.profile` value.
type Body = fn(&str) -> serde_json::Value;

const CASES: &[(&str, Body)] = &[
    (
        "a generate field",
        |v| json!({"prompt": "hi", "max_new_tokens": 4, v: 1}),
    ),
    (
        "an options field",
        |v| json!({"prompt": "hi", "max_new_tokens": 4, "options": { v: 1 }}),
    ),
    (
        "a default_sampling field",
        |v| json!({"prompt": "hi", "max_new_tokens": 4, "options": {"default_sampling": { v: 1 }}}),
    ),
    (
        "an options.profile",
        |v| json!({"prompt": "hi", "max_new_tokens": 4, "options": {"profile": v}}),
    ),
    (
        "an image field",
        |v| json!({"prompt": "hi", "max_new_tokens": 4, "images": [{"data": "aGk=", "format": "png", v: 1}]}),
    ),
];

async fn refusal(response: Response) -> (String, String) {
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = to_bytes(response.into_body(), 1 << 22).await.expect("body");
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("JSON body");
    (
        body["error"]["message"]
            .as_str()
            .expect("message")
            .to_string(),
        body["error"]["param"].as_str().expect("param").to_string(),
    )
}

/// The refusal for `value` in a JSON body and, for a top-level field, in a
/// MessagePack body.
async fn refusals(case: &str, body: Body, value: &str) -> Vec<(String, String)> {
    let mut answers = Vec::new();
    match generate_params_from_json(&body(value)) {
        Ok(_) => panic!("{case}: accepted"),
        Err(response) => answers.push(refusal(response).await),
    }
    if case == "a generate field" {
        let map = [
            (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
            (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(4)),
            (rmpv::Value::from(value), rmpv::Value::from(1)),
        ];
        match generate_params_from_rmpv(&map) {
            Ok(_) => panic!("{case}: accepted as MessagePack"),
            Err(response) => answers.push(refusal(response).await),
        }
    }
    answers
}

#[tokio::test]
async fn a_short_value_is_repeated_whole() {
    for &(case, body) in CASES {
        for (message, param) in refusals(case, body, "short_value").await {
            assert!(message.contains("short_value"), "{case}: {message}");
            if case != "an options.profile" {
                assert!(param.contains("short_value"), "{case}: {param}");
            }
        }
    }
}

#[tokio::test]
async fn a_long_value_is_cut_at_64_characters() {
    for unit in ["k", "é"] {
        let (long, cut) = (unit.repeat(200), unit.repeat(64));
        let over = unit.repeat(65);
        for &(case, body) in CASES {
            for (message, param) in refusals(case, body, &long).await {
                assert!(message.contains(&cut), "{case} {unit}: {message}");
                assert!(!message.contains(&over), "{case} {unit}: {message}");
                assert!(!param.contains(&over), "{case} {unit}: {param}");
            }
        }
    }
}
