use super::*;
use axum::body::{to_bytes, Body};
use axum::http::{header, StatusCode};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Static,
}

#[derive(Debug, Deserialize)]
struct Probe {
    #[allow(dead_code)]
    kind: Kind,
}

async fn refusal(body: String) -> (StatusCode, String) {
    let request = Request::post("/")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .expect("request");
    let Err(response) = CappedJson::<Probe>::from_request(request, &()).await else {
        panic!("the body parsed");
    };
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (
        status,
        String::from_utf8(bytes.to_vec()).expect("UTF-8 body"),
    )
}

#[tokio::test]
async fn an_unknown_variant_of_a_long_value_is_cut() {
    let body = serde_json::json!({"kind": "V".repeat(10 * 1024)}).to_string();
    let (status, text) = refusal(body).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(text.chars().count(), MAX_PARSE_ERROR_CHARS + 1, "{text}");
    assert!(
        text.starts_with(
            "Failed to deserialize the JSON body into the target type: kind: unknown variant `VVVV"
        ),
        "{text}"
    );
    assert!(text.ends_with('…'), "{text}");
}

#[tokio::test]
async fn a_short_unknown_variant_is_repeated_whole() {
    let (status, text) = refusal(r#"{"kind": "dynamic"}"#.to_string()).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        text,
        "Failed to deserialize the JSON body into the target type: kind: unknown variant \
         `dynamic`, expected `static` at line 1 column 18"
    );
}

#[tokio::test]
async fn a_parsed_body_is_returned() {
    let request = Request::post("/")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(r#"{"kind": "static"}"#))
        .expect("request");
    let CappedJson(probe) = CappedJson::<Probe>::from_request(request, &())
        .await
        .unwrap_or_else(|_| panic!("the body did not parse"));
    assert!(matches!(probe.kind, Kind::Static));
}

#[test]
fn the_cut_keeps_whole_characters_and_the_bound() {
    let at_bound = "é".repeat(MAX_PARSE_ERROR_CHARS);
    assert_eq!(shown_parse_error(&at_bound), at_bound);

    let past_bound = format!("{at_bound}é");
    let shown = shown_parse_error(&past_bound);
    assert_eq!(shown, format!("{at_bound}…"));
}
