//! Under a generation route policy, a bundle override that names another
//! bundle than the governed route's is refused, and the refusal repeats the
//! override the caller wrote in its `bundle:/model` spec. It repeats at most
//! its first 64 characters, counted in characters, so a multibyte override
//! is cut whole.

use super::governed_bundle_tests::{chat_text, gateway, generate_text};
use super::*;

/// The `error.message` of a conflicting-override refusal.
fn message_of((status, body): (StatusCode, String)) -> String {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let body: Value = serde_json::from_str(&body).expect("JSON body");
    body["error"]["message"]
        .as_str()
        .expect("message")
        .to_string()
}

fn conflict(shown: &str) -> String {
    format!("Bundle override '{shown}' conflicts with the deployment route for this model")
}

#[tokio::test]
async fn a_short_override_is_repeated_whole() {
    let gateway = gateway("remote").await;
    let native = message_of(generate_text(&gateway, "default:/acme/chat").await);
    let compatible = message_of(chat_text(&gateway, "default:/acme/chat").await);
    assert_eq!(
        (native, compatible),
        (conflict("default"), conflict("default"))
    );
}

/// Native generate checks the override against the governed route first.
/// On the chat path the registry refuses a bundle the model has not got
/// before that, in a refusal the first commit cuts.
#[tokio::test]
async fn a_long_override_is_cut_at_64_characters() {
    let gateway = gateway("remote").await;
    for (unit, encoded) in [("k", "k"), ("é", "%C3%A9")] {
        let spec = format!("{}:/acme/chat", encoded.repeat(10_000));
        let native = message_of(generate_text(&gateway, &spec).await);
        assert_eq!(native, conflict(&unit.repeat(64)), "{unit}");
    }
    assert!(gateway.dispatcher.dispatched().is_empty());
}
