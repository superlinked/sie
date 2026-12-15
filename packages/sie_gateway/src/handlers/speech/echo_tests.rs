//! The speech parser repeats an unsupported field name, in the message and as
//! `param`. The caller chose its length, so a name over 64 characters is cut
//! to its first 64, counted in characters.

use super::*;

fn unsupported(name: &str) -> SpeechError {
    let body = json!({"model": "acme/voice", "input": "hi", name: 1}).to_string();
    match parse_speech_request(body.as_bytes()) {
        Ok(_) => panic!("{name} was accepted"),
        Err(error) => error,
    }
}

#[test]
fn a_short_unsupported_field_is_repeated_whole() {
    let error = unsupported("chunking");
    assert_eq!(error.param.as_deref(), Some("chunking"));
    assert!(
        error.message.starts_with("unsupported field 'chunking';"),
        "{}",
        error.message
    );
}

#[test]
fn a_long_unsupported_field_is_cut_at_64_characters() {
    for unit in ["f", "é"] {
        let error = unsupported(&unit.repeat(200));
        let cut = unit.repeat(64);
        assert_eq!(error.param.as_deref(), Some(cut.as_str()));
        assert!(
            error
                .message
                .starts_with(&format!("unsupported field '{cut}';")),
            "{}",
            error.message
        );
    }
}
