//! The router's fallback answers name the method and path the caller sent. A
//! method or path over 64 characters is cut to its first 64, counted in
//! characters, so a multibyte path is cut whole.

use super::*;

async fn message(response: Response) -> String {
    let bytes = to_bytes(response.into_body(), 1 << 22).await.expect("body");
    let body: Value = serde_json::from_slice(&bytes).expect("JSON body");
    body["detail"]["message"]
        .as_str()
        .expect("message")
        .to_string()
}

/// Each fallback answer to `method` on `path`, as (case, message).
async fn answers(method: &Method, path: &str) -> Vec<(&'static str, String)> {
    let allow = HeaderValue::from_static("GET,HEAD");
    vec![
        ("no route", message(route_not_found(method, path)).await),
        (
            "a method not allowed",
            message(method_not_allowed(method, path, Some(&allow))).await,
        ),
        (
            "a method not allowed, no Allow",
            message(method_not_allowed(method, path, None)).await,
        ),
    ]
}

fn method(name: &str) -> Method {
    Method::from_bytes(name.as_bytes()).expect("a token method")
}

#[tokio::test]
async fn a_short_method_and_path_are_repeated_whole() {
    for (case, message) in answers(&method("SHORTMETHOD"), "/short/path").await {
        assert!(
            message.contains("SHORTMETHOD /short/path")
                || message.contains("SHORTMETHOD is not allowed on /short/path"),
            "{case}: {message}"
        );
    }
}

#[tokio::test]
async fn a_long_path_is_cut_at_64_characters() {
    for unit in ["k", "é"] {
        let (long, cut, over) = (unit.repeat(10_000), unit.repeat(63), unit.repeat(64));
        for (case, message) in answers(&Method::GET, &format!("/{long}")).await {
            assert!(
                message.contains(&format!("/{cut}")),
                "{case} {unit}: {message}"
            );
            assert!(
                !message.contains(&over),
                "{case} {unit}: {} bytes",
                message.len()
            );
        }
    }
}

#[tokio::test]
async fn a_long_method_is_cut_at_64_characters() {
    let (long, cut, over) = ("K".repeat(10_000), "K".repeat(64), "K".repeat(65));
    for (case, message) in answers(&method(&long), "/v1/models").await {
        assert!(message.contains(&cut), "{case}: {message}");
        assert!(!message.contains(&over), "{case}: {} bytes", message.len());
    }
}
