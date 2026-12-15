//! The MessagePack key checks of native generate and score run before the
//! unknown-field checks, and repeat the field name they refuse in the message
//! and, for generate, in `param`. A name over 64 characters is cut to its
//! first 64, counted in characters, so a multibyte name is cut whole.

use super::*;
use axum::body::to_bytes;

type Map = Vec<(rmpv::Value, rmpv::Value)>;

fn text(value: &str) -> rmpv::Value {
    rmpv::Value::from(value)
}

/// A MessagePack string whose bytes are not UTF-8.
fn invalid_utf8() -> rmpv::Value {
    rmpv::decode::read_value(&mut &[0xa1, 0xff][..]).expect("one-byte string")
}

fn generate(extra: Map) -> Map {
    let mut map = vec![
        (text("prompt"), text("hi")),
        (text("max_new_tokens"), rmpv::Value::from(4)),
    ];
    map.extend(extra);
    map
}

/// A field `name` holding a map whose one key is `key`.
fn holding(name: &str, key: rmpv::Value) -> (rmpv::Value, rmpv::Value) {
    (
        text(name),
        rmpv::Value::Map(vec![(key, rmpv::Value::from(0))]),
    )
}

/// Generate bodies whose refusal repeats `name`, with the `param` each names.
fn generate_cases(name: &str) -> Vec<(&'static str, Map, String)> {
    let doubled = || vec![(text(name), rmpv::Value::from(1)); 2];
    vec![
        ("a doubled field", generate(doubled()), name.to_string()),
        (
            "a doubled options field",
            generate(vec![(text("options"), rmpv::Value::Map(doubled()))]),
            format!("options.{name}"),
        ),
        (
            "a field with a non-string key",
            generate(vec![holding(name, rmpv::Value::from(1))]),
            name.to_string(),
        ),
        (
            "a field with a non-UTF-8 key",
            generate(vec![holding(name, invalid_utf8())]),
            name.to_string(),
        ),
        (
            "an options field with a non-string key",
            generate(vec![(
                text("options"),
                rmpv::Value::Map(vec![holding(name, rmpv::Value::from(1))]),
            )]),
            format!("options.{name}"),
        ),
    ]
}

/// Score bodies whose refusal repeats `name`.
fn score_cases(name: &str) -> Vec<(&'static str, Map)> {
    let doubled = || vec![(text(name), rmpv::Value::from(1)); 2];
    vec![
        ("a doubled score field", doubled()),
        (
            "a doubled score options field",
            vec![(text("options"), rmpv::Value::Map(doubled()))],
        ),
    ]
}

async fn generate_refusal(case: &str, map: &Map) -> (String, String) {
    let response = match generate_params_from_rmpv(map) {
        Ok(_) => panic!("{case}: accepted"),
        Err(response) => response,
    };
    assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{case}");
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

fn score_refusal(case: &str, map: &Map) -> String {
    match validate_score_grammar_rmpv(map) {
        Ok(()) => panic!("{case}: accepted"),
        Err(message) => message,
    }
}

#[tokio::test]
async fn a_short_name_is_repeated_whole() {
    for (case, map, param) in generate_cases("short_name") {
        let (message, answered) = generate_refusal(case, &map).await;
        assert!(message.contains("short_name"), "{case}: {message}");
        assert_eq!(answered, param, "{case}");
    }
    for (case, map) in score_cases("short_name") {
        let message = score_refusal(case, &map);
        assert!(message.contains("short_name"), "{case}: {message}");
    }
}

#[tokio::test]
async fn a_long_name_is_cut_at_64_characters() {
    for unit in ["k", "é"] {
        let (long, cut, over) = (unit.repeat(10_000), unit.repeat(64), unit.repeat(65));
        let expected = generate_cases(&cut);
        for ((case, map, _), (_, _, param)) in generate_cases(&long).into_iter().zip(expected) {
            let (message, answered) = generate_refusal(case, &map).await;
            assert!(message.contains(&cut), "{case}: {message}");
            assert!(!message.contains(&over), "{case}: {} bytes", message.len());
            assert_eq!(answered, param, "{case}");
        }
        for (case, map) in score_cases(&long) {
            let message = score_refusal(case, &map);
            assert!(message.contains(&cut), "{case}: {message}");
            assert!(!message.contains(&over), "{case}: {} bytes", message.len());
        }
    }
}

/// Native generate refuses a `logit_bias` key that is not a token id, and
/// repeats it.
#[tokio::test]
async fn a_long_logit_bias_key_is_cut_at_64_characters() {
    let refusal = |key: &str| match generate_params_from_json(
        &json!({"prompt": "hi", "max_new_tokens": 4, "logit_bias": { key: 1 }}),
    ) {
        Ok(_) => panic!("accepted"),
        Err(response) => response,
    };
    let short = generate_refusal_message(refusal("short_key")).await;
    assert!(short.contains("short_key"), "{short}");
    for unit in ["k", "é"] {
        let (long, cut, over) = (unit.repeat(10_000), unit.repeat(64), unit.repeat(65));
        let message = generate_refusal_message(refusal(&long)).await;
        assert!(message.contains(&cut), "{unit}: {message}");
        assert!(!message.contains(&over), "{unit}: {} bytes", message.len());
    }
}

async fn generate_refusal_message(response: Response) -> String {
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = to_bytes(response.into_body(), 1 << 22).await.expect("body");
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("JSON body");
    body["error"]["message"]
        .as_str()
        .expect("message")
        .to_string()
}

/// A generate body whose `options` nests a map under key `a` `depth` times,
/// the innermost with a key that is not a string, and the path its refusal
/// names in full.
fn deep(depth: usize) -> (Map, String) {
    let innermost = rmpv::Value::Map(vec![(rmpv::Value::from(1), rmpv::Value::from(0))]);
    let options = (0..depth).fold(innermost, |inner, _| {
        rmpv::Value::Map(vec![(text("a"), inner)])
    });
    (
        generate(vec![(text("options"), options)]),
        format!("options{}", ".a".repeat(depth)),
    )
}

#[tokio::test]
async fn a_path_of_at_most_256_characters_is_named_whole() {
    let (map, path) = deep(100);
    assert!(path.chars().count() <= 256);
    let (message, param) = generate_refusal("a path under the bound", &map).await;
    assert_eq!(param, path);
    assert!(message.contains(&path), "{message}");
}

#[tokio::test]
async fn a_deeper_path_stops_at_256_characters() {
    let (map, path) = deep(1_000);
    let head: String = path.chars().take(256).collect();
    let (message, param) = generate_refusal("a path over the bound", &map).await;
    assert_eq!(param, format!("{head}…"));
    assert_eq!(
        message,
        format!("'{head}…' field names must be MessagePack strings")
    );
}

#[tokio::test]
async fn a_deeper_array_path_stops_at_256_characters() {
    let innermost = rmpv::Value::Map(vec![(rmpv::Value::from(1), rmpv::Value::from(0))]);
    let options = (0..1_000).fold(innermost, |inner, _| rmpv::Value::Array(vec![inner]));
    let map = generate(vec![(text("options"), options)]);
    let head: String = format!("options{}", "[0]".repeat(1_000))
        .chars()
        .take(256)
        .collect();
    let (_, param) = generate_refusal("an array path over the bound", &map).await;
    assert_eq!(param, format!("{head}…"));
}

#[tokio::test]
async fn a_doubled_key_under_a_capped_path_stops_at_256_characters() {
    let doubled = rmpv::Value::Map(vec![(text(&"k".repeat(100)), rmpv::Value::from(1)); 2]);
    let options = (0..1_000).fold(doubled, |inner, _| {
        rmpv::Value::Map(vec![(text("a"), inner)])
    });
    let map = generate(vec![(text("options"), options)]);
    let head: String = format!("options{}", ".a".repeat(1_000))
        .chars()
        .take(256)
        .collect();
    let (message, param) = generate_refusal("a doubled key under a capped path", &map).await;
    assert_eq!(param, format!("{head}…"));
    assert_eq!(
        message,
        format!("duplicate generate request field '{head}…'")
    );
}
