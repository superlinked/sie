//! OpenAI text-to-speech compatibility over native `extract`.
//!
//! `POST /v1/audio/speech` sends one `input` text as one extract item to a
//! text-to-speech model such as `hexgrad/Kokoro-82M`, with `voice` and `speed`
//! as the item's runtime options. The model answers with a base64 WAV in the
//! item's `data`; this handler returns it as the binary body, unchanged for
//! `response_format=wav` or as its raw 16-bit little-endian samples for
//! `response_format=pcm`. Other formats, `instructions` and streaming are
//! refused with a 400 that names what is supported.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use serde_json::{json, Map, Value};

use crate::http_error::{
    code as err_code, embeddings_error, json_openai_error, openai_code as oai_code,
    openai_type as oai_type, GatewayOwnedFault,
};
use crate::server::AppState;

use super::proxy::{
    invalid_remote_header_response, is_openai_compat_forwarded_header,
    is_openai_compat_inner_request_header, is_valid_compat_model_id, proxy_request,
    translate_inner_compat_error_with_param, CompatibilityRoute,
};
use super::serving_disclosure::{DeferredFallbackFinish, FallbackAttempt};

/// Ingress bound for the JSON speech request.
pub const MAX_SPEECH_REQUEST_BYTES: usize = 64 * 1024;
/// Bound for the native extract answer: four minutes of 24 kHz 16-bit audio is
/// about 11.5 MB of WAV, about 15.4 MB once base64-encoded.
const MAX_NATIVE_RESPONSE_BYTES: usize = 32 * 1024 * 1024;
const MIN_SPEED: f64 = 0.5;
const MAX_SPEED: f64 = 2.0;
const SUPPORTED_FIELDS: [&str; 6] = [
    "model",
    "input",
    "voice",
    "response_format",
    "speed",
    "stream_format",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SpeechFormat {
    Wav,
    Pcm,
}

impl SpeechFormat {
    fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
        }
    }
}

#[derive(Debug)]
struct SpeechRequest {
    model: String,
    input: String,
    voice: Option<String>,
    response_format: SpeechFormat,
    speed: Option<f64>,
}

#[derive(Debug)]
struct SpeechError {
    status: StatusCode,
    message: String,
    param: Option<String>,
    code: &'static str,
    /// The SIE code for `X-SIE-Error-Code`, when the body carries an OpenAI
    /// code instead.
    sie_code: Option<&'static str>,
}

impl SpeechError {
    fn invalid(param: Option<&str>, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            param: param.map(str::to_string),
            code: oai_code::INVALID_REQUEST,
            sie_code: None,
        }
    }

    fn unsupported(param: &str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            param: Some(param.to_string()),
            code: oai_code::UNSUPPORTED_FIELD,
            sie_code: None,
        }
    }

    fn payload_too_large() -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: format!("request body exceeds {MAX_SPEECH_REQUEST_BYTES} bytes"),
            param: None,
            code: oai_code::PAYLOAD_TOO_LARGE,
            sie_code: None,
        }
    }

    /// The model refused the text as longer than its limit. The body has
    /// OpenAI's code, and `X-SIE-Error-Code` the SIE one.
    fn too_long(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            param: Some("input".to_string()),
            code: oai_code::CONTEXT_LENGTH_EXCEEDED,
            sie_code: Some("INPUT_TOO_LONG"),
        }
    }

    fn into_response(self) -> Response {
        let mut response = (
            self.status,
            Json(json_openai_error(
                self.message,
                oai_type::INVALID_REQUEST,
                self.param.as_deref(),
                self.code,
            )),
        )
            .into_response();
        if let Some(code) = self.sie_code {
            response.headers_mut().insert(
                axum::http::HeaderName::from_static("x-sie-error-code"),
                HeaderValue::from_static(code),
            );
        }
        response
    }
}

fn parse_speech_request(body: &[u8]) -> Result<SpeechRequest, SpeechError> {
    let parsed: Value = serde_json::from_slice(body)
        .map_err(|_| SpeechError::invalid(None, "request body must be a JSON object"))?;
    let Value::Object(fields) = parsed else {
        return Err(SpeechError::invalid(
            None,
            "request body must be a JSON object",
        ));
    };
    if fields.contains_key("instructions") {
        return Err(SpeechError::unsupported(
            "instructions",
            "field 'instructions' is not supported; control the speech with 'voice' and 'speed'",
        ));
    }
    // Sorted so the refused field does not depend on the map's order.
    let mut names: Vec<&String> = fields.keys().collect();
    names.sort();
    if let Some(name) = names
        .into_iter()
        .find(|name| !SUPPORTED_FIELDS.contains(&name.as_str()))
    {
        return Err(SpeechError::unsupported(
            name,
            format!(
                "unsupported field '{name}'; supported fields are model, input, voice, response_format and speed"
            ),
        ));
    }

    let model = fields
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default();
    if model.is_empty() {
        return Err(SpeechError::invalid(
            Some("model"),
            "field 'model' is required",
        ));
    }
    if !is_valid_compat_model_id(model) {
        return Err(SpeechError::invalid(
            Some("model"),
            "invalid model id for path",
        ));
    }

    let input = match fields.get("input") {
        Some(Value::String(input)) if !input.trim().is_empty() => input.clone(),
        _ => {
            return Err(SpeechError::invalid(
                Some("input"),
                "field 'input' must be a non-empty string",
            ))
        }
    };

    let voice = match fields.get("voice") {
        None | Some(Value::Null) => None,
        Some(Value::String(voice)) if !voice.trim().is_empty() => Some(voice.trim().to_string()),
        Some(_) => {
            return Err(SpeechError::invalid(
                Some("voice"),
                "field 'voice' must be a non-empty string voice id",
            ))
        }
    };

    let response_format = match fields.get("response_format") {
        None | Some(Value::Null) => SpeechFormat::Wav,
        Some(Value::String(format)) if format == "wav" => SpeechFormat::Wav,
        Some(Value::String(format)) if format == "pcm" => SpeechFormat::Pcm,
        Some(value) => {
            let message = "response_format must be wav or pcm (24 kHz 16-bit little-endian mono)";
            return Err(
                if matches!(value.as_str(), Some("mp3" | "opus" | "aac" | "flac")) {
                    SpeechError::unsupported("response_format", message)
                } else {
                    SpeechError::invalid(Some("response_format"), message)
                },
            );
        }
    };

    let speed = match fields.get("speed") {
        None | Some(Value::Null) => None,
        Some(Value::Number(number)) => {
            let speed = number
                .as_f64()
                .filter(|speed| speed.is_finite() && (MIN_SPEED..=MAX_SPEED).contains(speed));
            if speed.is_none() {
                return Err(SpeechError::invalid(
                    Some("speed"),
                    format!("speed must be a number from {MIN_SPEED:.1} to {MAX_SPEED:.1}"),
                ));
            }
            speed
        }
        Some(_) => {
            return Err(SpeechError::invalid(
                Some("speed"),
                format!("speed must be a number from {MIN_SPEED:.1} to {MAX_SPEED:.1}"),
            ))
        }
    };

    match fields.get("stream_format") {
        None | Some(Value::Null) => {}
        Some(Value::String(format)) if format == "audio" => {}
        Some(_) => {
            return Err(SpeechError::unsupported(
                "stream_format",
                "streaming speech is not supported; omit stream_format or set it to 'audio'",
            ));
        }
    }

    Ok(SpeechRequest {
        model: model.to_string(),
        input,
        voice,
        response_format,
        speed,
    })
}

/// The option of `request` that a model's refusal `message` names, if any.
///
/// A worker reports a refused request as a code and a message, with no field,
/// so the option is found by name: `voice` or `speed` as a whole word of the
/// message, and only when the request sent that option. The server route
/// applies the same rule.
fn refused_option(message: &str, request: &SpeechRequest) -> Option<&'static str> {
    let named = |name: &str| {
        message
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .any(|word| word.eq_ignore_ascii_case(name))
    };
    [
        ("voice", request.voice.is_some()),
        ("speed", request.speed.is_some()),
    ]
    .into_iter()
    .find(|(name, sent)| *sent && named(name))
    .map(|(name, _)| name)
}

/// The `param` of an inner native refusal: the option it names, or `input`
/// for a text over the model's length limit.
fn inner_refusal_param(
    status: StatusCode,
    code: &str,
    message: &str,
    request: &SpeechRequest,
) -> Option<&'static str> {
    if status != StatusCode::BAD_REQUEST {
        return None;
    }
    match code {
        "INVALID_INPUT" => refused_option(message, request),
        "INPUT_TOO_LONG" => Some("input"),
        _ => None,
    }
}

fn native_extract_body(request: &SpeechRequest) -> Value {
    let mut options = Map::new();
    if let Some(voice) = &request.voice {
        options.insert("voice".to_string(), json!(voice));
    }
    if let Some(speed) = request.speed {
        options.insert("speed".to_string(), json!(speed));
    }
    json!({
        "items": [{"text": request.input}],
        "params": {"options": options},
    })
}

fn copy_inner_headers(inbound: &HeaderMap) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in inbound {
        if is_openai_compat_inner_request_header(name.as_str()) {
            headers.append(name.clone(), value.clone());
        }
    }
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(header::ACCEPT, HeaderValue::from_static("application/json"));
    headers
}

fn copy_native_response_headers(from: &HeaderMap, to: &mut HeaderMap) {
    for (name, value) in from {
        if is_openai_compat_forwarded_header(name.as_str()) {
            to.insert(name.clone(), value.clone());
        }
    }
}

/// The sample bytes of a 16-bit PCM WAV file.
fn pcm16_samples(wav: &[u8]) -> Result<&[u8], &'static str> {
    const INVALID: &str = "extract response audio is not a valid WAV file";
    if wav.len() < 12 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(INVALID);
    }
    let mut offset = 12usize;
    let mut pcm16 = false;
    while offset + 8 <= wav.len() {
        let id = &wav[offset..offset + 4];
        let size =
            u32::from_le_bytes(wav[offset + 4..offset + 8].try_into().expect("4 bytes")) as usize;
        let start = offset + 8;
        let end = start.checked_add(size).ok_or(INVALID)?;
        if id == b"fmt " {
            let chunk = wav.get(start..end).ok_or(INVALID)?;
            if chunk.len() < 16 {
                return Err(INVALID);
            }
            let audio_format = u16::from_le_bytes([chunk[0], chunk[1]]);
            let bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
            if audio_format != 1 || bits_per_sample != 16 {
                return Err("extract response audio is not 16-bit PCM");
            }
            pcm16 = true;
        } else if id == b"data" {
            if !pcm16 {
                return Err(INVALID);
            }
            return wav.get(start..end).ok_or(INVALID);
        }
        // Chunks are padded to an even length.
        offset = end.checked_add(size % 2).ok_or(INVALID)?;
    }
    Err(INVALID)
}

/// The response for one native extract result, or `Err` for a result this
/// handler cannot turn into audio.
fn format_speech_response(
    item: &Map<String, Value>,
    request: &SpeechRequest,
) -> Result<Response, SpeechOutcome> {
    if let Some(error) = item.get("error").and_then(Value::as_object) {
        // The model refused this text, for example as longer than its limit.
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("the model could not synthesize this input");
        // A length refusal is about the input even when its message names an option.
        if error.get("code").and_then(Value::as_str) == Some("INPUT_TOO_LONG") {
            return Err(SpeechOutcome::Refused(SpeechError::too_long(message)));
        }
        let param = refused_option(message, request).unwrap_or("input");
        return Err(SpeechOutcome::Refused(SpeechError::invalid(
            Some(param),
            message,
        )));
    }
    let Some(data) = item.get("data").and_then(Value::as_object) else {
        return Err(SpeechOutcome::Fault(
            "native_response_shape",
            "native extract response is missing one speech result",
        ));
    };
    let Some(audio) = data.get("audio") else {
        return Err(SpeechOutcome::Refused(SpeechError::invalid(
            Some("model"),
            format!("Model '{}' did not return speech audio", request.model),
        )));
    };
    let (Some(audio), Some("wav")) = (audio.as_str(), data.get("format").and_then(Value::as_str))
    else {
        return Err(SpeechOutcome::Fault(
            "decode_speech_audio",
            "extract response is missing WAV audio",
        ));
    };
    let wav = base64::engine::general_purpose::STANDARD
        .decode(audio)
        .map_err(|_| {
            SpeechOutcome::Fault(
                "decode_speech_audio",
                "extract response audio is not valid base64",
            )
        })?;
    let samples = pcm16_samples(&wav)
        .map_err(|message| SpeechOutcome::Fault("decode_speech_audio", message))?;
    let body = match request.response_format {
        SpeechFormat::Wav => wav.clone(),
        SpeechFormat::Pcm => samples.to_vec(),
    };
    Ok((
        [(header::CONTENT_TYPE, request.response_format.content_type())],
        body,
    )
        .into_response())
}

/// Marks a 400 this handler built from a worker result, already in the OpenAI
/// envelope.
#[derive(Clone, Copy, Debug)]
struct OwnRefusal;

#[derive(Debug)]
enum SpeechOutcome {
    /// The request cannot be served as speech: a 400 for the client.
    Refused(SpeechError),
    /// A successful result this handler could not render: a gateway-owned 500.
    Fault(&'static str, &'static str),
}

#[utoipa::path(
    post,
    path = "/v1/audio/speech",
    tag = "inference",
    description = "OpenAI-compatible text-to-speech backed by SIE native extract. Sends `input` as one extract item to a text-to-speech model such as hexgrad/Kokoro-82M, with `voice` (a voice id of the model) and `speed` (0.5 to 2.0) as runtime options, and returns the audio as the binary body: a WAV file for response_format=wav (the default) or raw 24 kHz 16-bit little-endian mono samples for pcm. Other formats, `instructions` and streaming are rejected explicitly. The request body is bounded at 64 KiB; the model bounds the input length.",
    request_body(content = crate::openapi::OpenAISpeechRequest, content_type = "application/json"),
    params(
        ("X-SIE-MACHINE-PROFILE" = Option<String>, Header, description = "Preferred GPU or machine profile"),
        ("X-SIE-Pool" = Option<String>, Header, description = "Explicit pool routing override"),
        ("X-SIE-SDK-Version" = Option<String>, Header, description = "Client SDK version for skew warnings")
    ),
    responses(
        (status = 200, description = "The speech audio", content(
            (crate::openapi::OpenAISpeechAudio = "audio/wav"),
            (crate::openapi::OpenAISpeechAudio = "audio/pcm")
        )),
        (status = 400, description = "Invalid or unsupported field, a voice or input the model refuses, or a model that does not return speech", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 401, description = "Missing or invalid bearer token", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 404, description = "Model not found", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 413, description = "Request body too large", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 500, description = "Malformed worker response or gateway internal error", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 502, description = "Model load failed", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 503, description = "Provisioning, queue, loading, or capacity unavailable", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 504, description = "Result channel closed", body = crate::openapi::OpenAIErrorEnvelope)
    )
)]
pub async fn proxy_openai_speech(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if let Some(response) = invalid_remote_header_response("generate", req.headers()) {
        return response;
    }
    if req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<usize>().ok())
        .is_some_and(|value| value > MAX_SPEECH_REQUEST_BYTES)
    {
        return SpeechError::payload_too_large().into_response();
    }

    let (parts, body) = req.into_parts();
    let body = match to_bytes(body, MAX_SPEECH_REQUEST_BYTES).await {
        Ok(body) => body,
        Err(_) => return SpeechError::payload_too_large().into_response(),
    };
    let request = match parse_speech_request(&body) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };

    let body = match serde_json::to_vec(&native_extract_body(&request)) {
        Ok(body) => body,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(embeddings_error(
                    err_code::INTERNAL_ERROR,
                    None,
                    "failed to serialize native extract request",
                )),
            )
                .into_response();
        }
    };
    let uri = match format!("/v1/extract/{}", request.model).parse::<axum::http::Uri>() {
        Ok(uri) => uri,
        Err(_) => {
            return SpeechError::invalid(Some("model"), "invalid model id for path").into_response()
        }
    };
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .version(parts.version);
    for (name, value) in copy_inner_headers(&parts.headers).iter() {
        builder = builder.header(name, value);
    }
    let mut inner_request = match builder.body(Body::from(body)) {
        Ok(request) => request,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(embeddings_error(
                    err_code::INTERNAL_ERROR,
                    None,
                    "failed to build native extract request",
                )),
            )
                .into_response();
        }
    };
    *inner_request.extensions_mut() = parts.extensions;

    let fallback = FallbackAttempt::install(&mut inner_request);
    inner_request
        .extensions_mut()
        .insert(DeferredFallbackFinish);
    inner_request.extensions_mut().insert(CompatibilityRoute);
    let native_response = proxy_request(State(state), inner_request, "extract").await;
    let native_headers = native_response.headers().clone();
    let mut response = async {
        if native_response.status() != StatusCode::OK {
            return native_response;
        }
        // From here the worker has already run. A result this handler cannot
        // render is marked as gateway-owned (see [`GatewayOwnedFault`]).
        let bytes = match to_bytes(native_response.into_body(), MAX_NATIVE_RESPONSE_BYTES).await {
            Ok(bytes) => bytes,
            Err(_) => {
                return speech_fault(
                    "read_native_response",
                    "failed to read native extract response",
                );
            }
        };
        let parsed: Value = match serde_json::from_slice(&bytes) {
            Ok(value) => value,
            Err(_) => {
                return speech_fault(
                    "decode_native_response",
                    "native extract response is not valid JSON",
                );
            }
        };
        let item = parsed
            .get("items")
            .and_then(Value::as_array)
            .filter(|items| items.len() == 1)
            .and_then(|items| items[0].as_object());
        let Some(item) = item else {
            return speech_fault(
                "native_response_shape",
                "native extract response is missing one speech result",
            );
        };
        match format_speech_response(item, &request) {
            Ok(response) => response,
            Err(SpeechOutcome::Refused(error)) => {
                let mut response = error.into_response();
                response.extensions_mut().insert(OwnRefusal);
                response
            }
            Err(SpeechOutcome::Fault(stage, message)) => speech_fault(stage, message),
        }
    }
    .await;
    copy_native_response_headers(&native_headers, response.headers_mut());
    let response = fallback.finish(response);
    // This handler's own refusals are already in the OpenAI envelope with their
    // `param`; only inner native errors need translating.
    if response.extensions().get::<OwnRefusal>().is_none()
        && (response.status().is_client_error() || response.status().is_server_error())
    {
        translate_inner_compat_error_with_param(response, |status, code, message| {
            inner_refusal_param(status, code, message, &request)
        })
        .await
    } else {
        response
    }
}

/// A 500 for a successful worker result this handler could not render, marked
/// as gateway-owned so a metered composition does not charge for it.
fn speech_fault(stage: &'static str, message: &str) -> Response {
    GatewayOwnedFault::new(stage).mark(
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(embeddings_error(err_code::INTERNAL_ERROR, None, message)),
        )
            .into_response(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handlers::test_support::{
        add_reentry_headers, assert_inner_request_headers, with_inner_requests, Caller, CallerOnly,
        TestGateway, LOCAL_LANE,
    };

    /// A local text-to-speech model on the native extract primitive.
    const SPEECH_MODEL: &str = "\
sie_id: acme/speech
hf_id: acme/speech
inputs:
  text: true
tasks:
  extract: {}
profiles:
  default:
    adapter_path: sie_server.adapters.kokoro.adapter:KokoroAdapter
    max_batch_tokens: 6000
";

    /// A mono 24 kHz 16-bit WAV with the given sample bytes and `bits` per sample.
    fn wav(samples: &[u8], bits: u16) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + samples.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&24_000u32.to_le_bytes());
        out.extend_from_slice(&(24_000u32 * u32::from(bits / 8)).to_le_bytes());
        out.extend_from_slice(&(bits / 8).to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(samples.len() as u32).to_le_bytes());
        out.extend_from_slice(samples);
        out
    }

    fn samples() -> Vec<u8> {
        (0..=255u8).cycle().take(4096).collect()
    }

    fn speech_data(audio: &[u8]) -> Value {
        json!({
            "audio": base64::engine::general_purpose::STANDARD.encode(audio),
            "format": "wav",
            "sample_rate": 24000,
            "duration_ms": 85,
            "voice": "af_heart",
        })
    }

    fn parse(body: Value) -> Result<SpeechRequest, SpeechError> {
        parse_speech_request(&serde_json::to_vec(&body).unwrap())
    }

    async fn post(gateway: &TestGateway, body: Value) -> Response {
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        proxy_openai_speech(State(Arc::clone(&gateway.state)), request).await
    }

    async fn served_gateway(data: Value) -> TestGateway {
        let gateway = TestGateway::new(&[SPEECH_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/speech"])
            .await;
        gateway.dispatcher.return_extract_data(data);
        gateway
    }

    #[test]
    fn parser_maps_openai_fields_onto_one_extract_item() {
        let request = parse(json!({
            "model": "hexgrad/Kokoro-82M",
            "input": "Hello there.",
            "voice": "bf_emma",
            "response_format": "pcm",
            "speed": 1.25,
            "stream_format": "audio",
        }))
        .unwrap();
        assert_eq!(request.response_format, SpeechFormat::Pcm);
        assert_eq!(
            native_extract_body(&request),
            json!({
                "items": [{"text": "Hello there."}],
                "params": {"options": {"voice": "bf_emma", "speed": 1.25}},
            })
        );

        let defaults = parse(json!({"model": "hexgrad/Kokoro-82M", "input": "Hi."})).unwrap();
        assert_eq!(defaults.response_format, SpeechFormat::Wav);
        assert_eq!(
            native_extract_body(&defaults),
            json!({"items": [{"text": "Hi."}], "params": {"options": {}}})
        );
    }

    #[test]
    fn parser_refuses_unsupported_and_invalid_fields() {
        for (fields, param, code) in [
            (
                json!({"response_format": "mp3"}),
                "response_format",
                oai_code::UNSUPPORTED_FIELD,
            ),
            (
                json!({"response_format": "opus"}),
                "response_format",
                oai_code::UNSUPPORTED_FIELD,
            ),
            (
                json!({"response_format": "aac"}),
                "response_format",
                oai_code::UNSUPPORTED_FIELD,
            ),
            (
                json!({"response_format": "flac"}),
                "response_format",
                oai_code::UNSUPPORTED_FIELD,
            ),
            (
                json!({"response_format": "ogg"}),
                "response_format",
                oai_code::INVALID_REQUEST,
            ),
            (
                json!({"instructions": "Calm."}),
                "instructions",
                oai_code::UNSUPPORTED_FIELD,
            ),
            (
                json!({"stream_format": "sse"}),
                "stream_format",
                oai_code::UNSUPPORTED_FIELD,
            ),
            (
                json!({"stream": true}),
                "stream",
                oai_code::UNSUPPORTED_FIELD,
            ),
            (json!({"speed": 0.25}), "speed", oai_code::INVALID_REQUEST),
            (json!({"speed": 4.0}), "speed", oai_code::INVALID_REQUEST),
            (json!({"speed": true}), "speed", oai_code::INVALID_REQUEST),
            (json!({"speed": "1.0"}), "speed", oai_code::INVALID_REQUEST),
            (json!({"voice": ""}), "voice", oai_code::INVALID_REQUEST),
            (json!({"voice": 3}), "voice", oai_code::INVALID_REQUEST),
            (json!({"input": ""}), "input", oai_code::INVALID_REQUEST),
            (json!({"input": "   "}), "input", oai_code::INVALID_REQUEST),
            (json!({"input": ["a"]}), "input", oai_code::INVALID_REQUEST),
            (json!({"model": ""}), "model", oai_code::INVALID_REQUEST),
            (
                json!({"model": "/leading"}),
                "model",
                oai_code::INVALID_REQUEST,
            ),
            (
                json!({"model": "two..dots"}),
                "model",
                oai_code::INVALID_REQUEST,
            ),
            (
                json!({"model": "back\\slash"}),
                "model",
                oai_code::INVALID_REQUEST,
            ),
            (
                json!({"model": "query?x=1"}),
                "model",
                oai_code::INVALID_REQUEST,
            ),
            (
                json!({"model": "unicode-model-模型"}),
                "model",
                oai_code::INVALID_REQUEST,
            ),
        ] {
            let mut body = json!({"model": "hexgrad/Kokoro-82M", "input": "Hello."});
            for (key, value) in fields.as_object().unwrap() {
                body[key] = value.clone();
            }
            let error = parse(body).unwrap_err();
            assert_eq!(error.status, StatusCode::BAD_REQUEST, "{fields}");
            assert_eq!(error.param.as_deref(), Some(param), "{fields}");
            assert_eq!(error.code, code, "{fields}");
        }
        let mp3 = parse(json!({"model": "m", "input": "x", "response_format": "mp3"})).unwrap_err();
        assert!(mp3.message.contains("wav") && mp3.message.contains("pcm"));
        for body in [&b"not json"[..], b"[1]", b"\"text\""] {
            let error = parse_speech_request(body).unwrap_err();
            assert_eq!(error.code, oai_code::INVALID_REQUEST);
            assert_eq!(error.param, None);
        }
    }

    #[test]
    fn pcm_is_the_data_chunk_of_a_16_bit_wav() {
        let samples = samples();
        assert_eq!(
            pcm16_samples(&wav(&samples, 16)).unwrap(),
            samples.as_slice()
        );
        assert_eq!(
            pcm16_samples(&wav(&samples, 8)),
            Err("extract response audio is not 16-bit PCM")
        );
        for invalid in [&b"RIFF-not-a-wav"[..], b"", &wav(&samples, 16)[..60]] {
            assert!(pcm16_samples(invalid).is_err());
        }
        // An odd-sized chunk before `fmt ` is skipped with its pad byte.
        let mut padded = wav(&samples, 16);
        let extra = [b'L', b'I', b'S', b'T', 3, 0, 0, 0, 1, 2, 3, 0];
        padded.splice(12..12, extra);
        assert_eq!(pcm16_samples(&padded).unwrap(), samples.as_slice());
    }

    #[tokio::test]
    async fn returns_wav_and_pcm_bodies_from_native_extract_audio() {
        let samples = samples();
        let audio = wav(&samples, 16);
        for (format, content_type, expected) in [
            (None, "audio/wav", audio.clone()),
            (Some("wav"), "audio/wav", audio.clone()),
            (Some("pcm"), "audio/pcm", samples.clone()),
        ] {
            let gateway = served_gateway(speech_data(&audio)).await;
            let mut body = json!({"model": "acme/speech", "input": "Hello.", "voice": "af_heart"});
            if let Some(format) = format {
                body["response_format"] = json!(format);
            }
            let response = post(&gateway, body).await;
            assert_eq!(response.status(), StatusCode::OK, "{format:?}");
            assert_eq!(response.headers()[header::CONTENT_TYPE], content_type);
            assert_eq!(response.headers()["x-sie-served-by"], "local");
            let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(bytes.as_ref(), expected.as_slice(), "{format:?}");
            let work = gateway.dispatcher.dispatched();
            assert_eq!(work.len(), 1);
            assert_eq!(work[0].endpoint, "extract");
        }
    }

    #[tokio::test]
    async fn a_model_without_speech_audio_is_a_400_on_model() {
        let gateway = served_gateway(json!({"text": "not audio"})).await;
        let response = post(&gateway, json!({"model": "acme/speech", "input": "Hello."})).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(response.extensions().get::<GatewayOwnedFault>().is_none());
        let body = to_bytes(response.into_body(), 8192).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["param"], "model");
        assert_eq!(body["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn malformed_native_audio_is_a_gateway_owned_500() {
        let samples = samples();
        for data in [
            json!({"audio": "not base64!", "format": "wav"}),
            json!({"audio": base64::engine::general_purpose::STANDARD.encode(wav(&samples, 16)), "format": "mp3"}),
            speech_data(b"RIFF-not-a-wav"),
            speech_data(&wav(&samples, 8)),
        ] {
            let gateway = served_gateway(data).await;
            let response = post(&gateway, json!({"model": "acme/speech", "input": "Hello."})).await;
            assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
            assert!(response.extensions().get::<GatewayOwnedFault>().is_some());
            let body = to_bytes(response.into_body(), 8192).await.unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["error"]["type"], "server_error");
        }
    }

    #[test]
    fn an_item_refusal_is_a_400_on_input() {
        // The length refusal names the speed it was measured at; it is still
        // about the input, whichever options the request sent.
        let item = json!({
            "data": {},
            "error": {"code": "INPUT_TOO_LONG", "message": "text has 3001 characters; the limit at speed 1 is 3000"},
        });
        for body in [
            json!({"model": "m", "input": "x"}),
            json!({"model": "m", "input": "x", "speed": 1.0}),
            json!({"model": "m", "input": "x", "voice": "af_heart", "speed": 1.0}),
        ] {
            let request = parse(body.clone()).unwrap();
            let Err(SpeechOutcome::Refused(error)) =
                format_speech_response(item.as_object().unwrap(), &request)
            else {
                panic!("an item error must be refused");
            };
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            assert_eq!(error.param.as_deref(), Some("input"), "{body}");
            assert_eq!(error.code, "context_length_exceeded", "{body}");
            assert_eq!(error.sie_code, Some("INPUT_TOO_LONG"), "{body}");
            assert!(error.message.contains("3000"));
            let response = error.into_response();
            assert_eq!(response.headers()["x-sie-error-code"], "INPUT_TOO_LONG");
        }
    }

    #[test]
    fn a_british_voice_leaves_the_language_to_the_model() {
        let request = parse(json!({"model": "m", "input": "Hi.", "voice": "bf_emma"})).unwrap();
        assert_eq!(
            native_extract_body(&request),
            json!({"items": [{"text": "Hi."}], "params": {"options": {"voice": "bf_emma"}}})
        );
    }

    #[test]
    fn a_refusal_names_the_option_it_is_about_only_when_sent() {
        let both =
            parse(json!({"model": "m", "input": "x", "voice": "alloy", "speed": 1.5})).unwrap();
        let none = parse(json!({"model": "m", "input": "x"})).unwrap();
        for (message, request, param) in [
            (
                "unknown Kokoro voice 'alloy'; available voices: af_heart",
                &both,
                Some("voice"),
            ),
            (
                "speed must be a number from 0.8 to 1.2",
                &both,
                Some("speed"),
            ),
            ("Speed must be a number", &both, Some("speed")),
            ("unknown Kokoro voice 'alloy'", &none, None),
            ("speed must be a number", &none, None),
            ("available voices: af_heart; speedy", &both, None),
            ("Kokoro text-to-speech does not accept labels", &both, None),
        ] {
            assert_eq!(refused_option(message, request), param, "{message}");
        }
    }

    #[test]
    fn an_item_refusal_of_an_option_names_it() {
        let request = parse(json!({"model": "m", "input": "x", "voice": "alloy"})).unwrap();
        let item = json!({
            "data": {},
            "error": {"code": "INVALID_INPUT", "message": "unknown Kokoro voice 'alloy'"},
        });
        let Err(SpeechOutcome::Refused(error)) =
            format_speech_response(item.as_object().unwrap(), &request)
        else {
            panic!("an item error must be refused");
        };
        assert_eq!(error.param.as_deref(), Some("voice"));
    }

    #[tokio::test]
    async fn worker_refusals_through_the_queue_name_the_field() {
        for (code, message, fields, param) in [
            (
                "INVALID_INPUT",
                "unknown Kokoro voice 'alloy'; available voices: af_heart, bf_emma",
                json!({"voice": "alloy"}),
                Some("voice"),
            ),
            (
                "INVALID_INPUT",
                "speed must be a number from 0.8 to 1.2",
                json!({"speed": 1.5}),
                Some("speed"),
            ),
            (
                "INPUT_TOO_LONG",
                "text has 3001 characters; the limit at speed 1 is 3000",
                json!({}),
                Some("input"),
            ),
            (
                "INPUT_TOO_LONG",
                "text has 3001 characters; the limit at speed 1 is 3000",
                json!({"speed": 1.0}),
                Some("input"),
            ),
            (
                "INVALID_INPUT",
                "unknown Kokoro voice 'af_heart'",
                json!({}),
                None,
            ),
        ] {
            let gateway = TestGateway::new(&[SPEECH_MODEL]).await;
            gateway
                .add_verified_worker("local-1", LOCAL_LANE, &["acme/speech"])
                .await;
            gateway.dispatcher.fail_extract_items(code, message);
            let mut body = json!({"model": "acme/speech", "input": "Hello."});
            body.as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let response = post(&gateway, body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{message}");
            // A length refusal has OpenAI's code in the body. The SIE code is
            // in the header.
            let openai_code = match code {
                "INPUT_TOO_LONG" => "context_length_exceeded",
                _ => "invalid_request",
            };
            assert_eq!(response.headers()["x-sie-error-code"], code, "{message}");
            let body = to_bytes(response.into_body(), 8192).await.unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["error"]["type"], "invalid_request_error", "{message}");
            assert_eq!(body["error"]["code"], openai_code, "{message}");
            assert_eq!(body["error"]["message"], message);
            assert_eq!(body["error"]["param"].as_str(), param, "{message}");
            assert_eq!(gateway.dispatcher.dispatched().len(), 1);
        }
    }

    #[tokio::test]
    async fn body_limits_and_remote_header_are_checked_before_dispatch() {
        let gateway = TestGateway::new(&[SPEECH_MODEL]).await;
        let declared = Request::builder()
            .method(Method::POST)
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_LENGTH, MAX_SPEECH_REQUEST_BYTES + 1)
            .body(Body::empty())
            .unwrap();
        let response = proxy_openai_speech(State(Arc::clone(&gateway.state)), declared).await;
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let streamed = post(
            &gateway,
            json!({"model": "acme/speech", "input": "x".repeat(MAX_SPEECH_REQUEST_BYTES)}),
        )
        .await;
        assert_eq!(streamed.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body = to_bytes(streamed.into_body(), 8192).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["code"], oai_code::PAYLOAD_TOO_LARGE);

        let remote = Request::builder()
            .method(Method::POST)
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-sie-remote", "allow")
            .body(Body::from(r#"{"model":"acme/speech","input":"x"}"#))
            .unwrap();
        let response = proxy_openai_speech(State(Arc::clone(&gateway.state)), remote).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn speech_caps_the_provisioning_estimate() {
        for (local, retry_after) in [
            (std::time::Duration::from_secs(680), "60"),
            (std::time::Duration::from_secs(45), "45"),
        ] {
            let gateway = TestGateway::new(&[SPEECH_MODEL]).await;
            gateway.dispatcher.estimate_provisioning(LOCAL_LANE, local);
            let response = post(&gateway, json!({"model": "acme/speech", "input": "Hello."})).await;
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{local:?}"
            );
            assert_eq!(response.headers()["retry-after"], retry_after, "{local:?}");
            assert_eq!(response.headers()["x-sie-error-code"], "PROVISIONING");
        }
    }

    #[test]
    fn inner_request_is_json_with_bounded_headers() {
        let mut inbound = HeaderMap::new();
        inbound.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer test"),
        );
        inbound.insert(header::COOKIE, HeaderValue::from_static("secret=drop"));
        let inner = copy_inner_headers(&inbound);
        assert_eq!(inner[header::CONTENT_TYPE], "application/json");
        assert_eq!(inner[header::ACCEPT], "application/json");
        assert_eq!(inner[header::AUTHORIZATION], "Bearer test");
        assert!(!inner.contains_key(header::COOKIE));
    }

    fn speech_request() -> Request {
        let body = json!({"model": "acme/speech", "input": "Hello.", "voice": "af_heart"});
        Request::builder()
            .method(Method::POST)
            .uri("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap()
    }

    #[tokio::test]
    async fn the_inner_request_carries_only_allowlisted_headers() {
        let gateway = served_gateway(speech_data(&wav(&samples(), 16))).await;
        let mut request = speech_request();
        add_reentry_headers(request.headers_mut());
        let (response, inner) = with_inner_requests(proxy_openai_speech(
            State(Arc::clone(&gateway.state)),
            request,
        ))
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_inner_request_headers(&inner);
    }

    #[tokio::test]
    async fn the_callers_extensions_reach_the_model_policy_of_the_inner_request() {
        let mut gateway = served_gateway(speech_data(&wav(&samples(), 16))).await;
        gateway.install_policy(Arc::new(CallerOnly));
        let hidden = proxy_openai_speech(State(Arc::clone(&gateway.state)), speech_request()).await;
        assert_eq!(hidden.status(), StatusCode::NOT_FOUND);
        assert!(gateway.dispatcher.dispatched().is_empty());
        let mut request = speech_request();
        request.extensions_mut().insert(Caller);
        let response = proxy_openai_speech(State(Arc::clone(&gateway.state)), request).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(gateway.dispatcher.dispatched().len(), 1);
    }
}
