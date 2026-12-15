//! A System One question id is chosen by the caller, and a refusal or an
//! undelivered answer repeats it. An id over 64 characters is cut to its
//! first 64, counted in characters, so a multibyte id is cut whole.

use super::*;
use serde_json::json;

/// Each refusal of a request that asks question `id`, as (case, loc, msg).
fn refusals(id: &str) -> Vec<(&'static str, Vec<String>, String)> {
    let request =
        |question: Value| json!({"model": "m", "state": "s", "questions": { id: question }});
    let score = |criteria: Vec<Value>| request(json!({"type": "score", "criteria": criteria}));
    let cases = [
        ("a question that is not an object", request(json!(1))),
        ("a score question without levels", score(vec![])),
        (
            "a score question with too many levels",
            score(vec![json!("level"); MAX_SCORE_LEVELS + 1]),
        ),
        (
            "a score question with a null level",
            score(vec![Value::Null]),
        ),
    ];
    cases
        .into_iter()
        .map(|(case, body)| match normalize_request(&body) {
            Ok(_) => panic!("{case}: accepted"),
            Err(invalid) => (case, invalid.loc, invalid.msg),
        })
        .collect()
}

/// Each undelivered answer to question `id`, as (case, message).
fn undelivered(id: &str) -> Vec<(&'static str, String)> {
    let questions: Map<String, Value> = [(id.to_string(), json!({}))].into_iter().collect();
    let cases = [
        ("no answer", json!({"items": [{"data": {}}]})),
        (
            "an unreadable answer",
            json!({"items": [{"data": { id: {"type": "choice", "probabilities": {"a": "x"}} }}]}),
        ),
    ];
    cases
        .into_iter()
        .map(
            |(case, native)| match response_from_extract(&native, "m", &questions) {
                Ok(_) => panic!("{case}: delivered"),
                Err(message) => (case, message),
            },
        )
        .collect()
}

#[test]
fn a_short_id_is_repeated_whole() {
    for (case, loc, msg) in refusals("short_id") {
        assert_eq!(loc[1], "short_id", "{case}");
        assert!(msg.contains("short_id"), "{case}: {msg}");
    }
    for (case, message) in undelivered("short_id") {
        assert!(message.contains("short_id"), "{case}: {message}");
    }
}

#[test]
fn a_long_id_is_cut_at_64_characters() {
    for unit in ["k", "é"] {
        let (long, cut, over) = (unit.repeat(10_000), unit.repeat(64), unit.repeat(65));
        for (case, loc, msg) in refusals(&long) {
            assert_eq!(loc[1], cut, "{case} {unit}");
            assert!(msg.contains(&cut), "{case} {unit}: {msg}");
            assert!(!msg.contains(&over), "{case} {unit}: {} bytes", msg.len());
        }
        for (case, message) in undelivered(&long) {
            assert!(message.contains(&cut), "{case} {unit}: {message}");
            assert!(
                !message.contains(&over),
                "{case} {unit}: {} bytes",
                message.len()
            );
        }
    }
}
