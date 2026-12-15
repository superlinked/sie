//! A JSON Schema refusal names the path of the node it refuses, which joins
//! the caller's property names, and some repeat a value the caller chose. A
//! name or value over 64 characters is cut to its first 64, counted in
//! characters, so a multibyte name is cut whole.

use super::*;
use axum::body::to_bytes;
use serde_json::json;

/// Schemas whose refusal repeats `name`.
fn cases(name: &str) -> Vec<(&'static str, Value)> {
    let defs_ref = format!("#/$defs/{name}");
    vec![
        (
            "a property path at the schema walk",
            json!({"type": "object", "properties": { name: {"type": "nope"} }}),
        ),
        (
            "a property path at the reference walk",
            json!({"type": "object", "properties": { name: {"$ref": "#/nope"} }}),
        ),
        (
            "a sibling path of a reference",
            json!({"$defs": {"a": {}}, "$ref": "#/$defs/a", name: vec![0; MAX_SCHEMA_NODES]}),
        ),
        (
            "a property holding an array",
            json!({"type": "object", "properties": { name: [] }}),
        ),
        ("a type name", json!({ "type": name })),
        ("an unresolved reference", json!({ "$ref": defs_ref })),
        (
            "a reference cycle",
            json!({"$defs": { name: {"$ref": defs_ref} }, "$ref": defs_ref}),
        ),
        (
            "a non-integer length",
            json!({"type": "string", "minLength": name}),
        ),
    ]
}

async fn refusal(case: &str, schema: Value) -> (String, String) {
    let response = match parse_grammar(&json!({ "json_schema": schema })) {
        GrammarParseResult::Ok(_) => panic!("{case}: accepted"),
        GrammarParseResult::Err(response) => response,
    };
    assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{case}");
    let bytes = to_bytes(response.into_body(), 1 << 22).await.expect("body");
    let body: Value = serde_json::from_slice(&bytes).expect("JSON body");
    (
        body["error"]["message"]
            .as_str()
            .expect("message")
            .to_string(),
        body["error"]["param"].as_str().expect("param").to_string(),
    )
}

#[tokio::test]
async fn a_short_name_is_repeated_whole() {
    for (case, schema) in cases("short_name") {
        let (message, param) = refusal(case, schema).await;
        assert!(
            message.contains("short_name") || param.contains("short_name"),
            "{case}: {message} at {param}"
        );
    }
}

#[tokio::test]
async fn a_long_name_is_cut_at_64_characters() {
    for unit in ["k", "é"] {
        let (long, over) = (unit.repeat(10_000), unit.repeat(65));
        let short = cases("short_name");
        for ((case, schema), (_, pinned)) in cases(&long).into_iter().zip(short) {
            let (message, param) = refusal(case, schema).await;
            let (short_message, short_param) = refusal(case, pinned).await;
            // The long name appears where the short one does, cut.
            for (answer, short_answer) in [(&message, short_message), (&param, short_param)] {
                assert!(!answer.contains(&over), "{case}: {} bytes", answer.len());
                if short_answer.contains("short_name") {
                    assert!(answer.contains(unit), "{case}: {answer}");
                }
            }
        }
    }
}

#[tokio::test]
async fn a_long_property_name_is_cut_where_the_path_joins_it() {
    let (long, cut) = ("k".repeat(10_000), "k".repeat(64));
    let schema = json!({"type": "object", "properties": { long: {"type": "nope"} }});
    let (_, param) = refusal("a property path", schema).await;
    assert_eq!(
        param,
        format!("grammar.json_schema.properties.{cut}.type"),
        "the path keeps its shape"
    );
}

#[tokio::test]
async fn a_path_over_256_characters_keeps_its_leaf_end() {
    let name = "k".repeat(64);
    let schema = (0..4).fold(
        json!({"type": "nope"}),
        |inner, _| json!({"type": "object", "properties": { name.clone(): inner }}),
    );
    let path = format!(
        "grammar.json_schema{}.type",
        format!(".properties.{name}").repeat(4)
    );
    let count = path.chars().count();
    assert!(count > 256);
    let tail: String = path.chars().skip(count - 256).collect();
    let (_, param) = refusal("a deep property path", schema).await;
    assert_eq!(param, format!("…{tail}"));
}
