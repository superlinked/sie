//! The transcription form repeats an unsupported field name, in the message
//! and as `param`. The caller chose its length, so a name over 64 characters
//! is cut to its first 64.

use super::*;
use axum::body::Body;

/// The form parse error for a body whose one extra field is `name`.
async fn unsupported(name: &str) -> FormError {
    let boundary = "sie-audio-echo";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper\r\n\
         --{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\nx\r\n\
         --{boundary}--\r\n"
    );
    let request = Request::builder()
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .expect("request");
    let multipart = Multipart::from_request(request, &())
        .await
        .expect("multipart");
    match parse_transcription_form(multipart).await {
        Ok(_) => panic!("{name} was accepted"),
        Err(error) => error,
    }
}

#[tokio::test]
async fn a_short_unsupported_field_is_repeated_whole() {
    let error = unsupported("chunking_strategy").await;
    assert_eq!(error.code, oai_code::UNSUPPORTED_FIELD);
    assert_eq!(error.param.as_deref(), Some("chunking_strategy"));
    assert_eq!(error.message, "unsupported field 'chunking_strategy'");
}

#[tokio::test]
async fn a_long_unsupported_field_is_cut_at_64_characters() {
    for unit in ["f", "é"] {
        let error = unsupported(&unit.repeat(200)).await;
        let shown = unit.repeat(64);
        assert_eq!(error.code, oai_code::UNSUPPORTED_FIELD);
        assert_eq!(error.param.as_deref(), Some(shown.as_str()));
        assert_eq!(error.message, format!("unsupported field '{shown}'"));
    }
}
