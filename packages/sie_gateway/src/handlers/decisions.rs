//! OpenAI-compatible text decisions over the existing System One dispatch path.
//!
//! The public questions and answers are ordered arrays. Synthetic native ids
//! preserve unnamed/repeated question names and distinguish boolean choices
//! from strings, without exposing backend options to the caller. The shared
//! `wire-fixtures/decisions.json` pins parity with the single-server route.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::extract::{Request, State};
use axum::http::{header, response::Parts, HeaderMap, HeaderName, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};

use crate::http_error::GatewayOwnedFault;
use crate::server::AppState;

use super::model_suggestions::shown_model;
use super::proxy::{is_valid_compat_model_id, request_body_error, worker_error_http_status};
use super::reentry::{
    is_openai_compat_forwarded_header, read_inner_answer, InnerRequest, InnerRoute, UnreadAnswer,
};
use super::systemone::{self, MAX_SCORE_LEVELS};
use super::worker_outcome::LORA_LOADING_ERROR_CODE;

const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_ERROR_BYTES: usize = 1024 * 1024;
const MAX_QUESTIONS: usize = 200;
const MAX_CHOICES: usize = 255;
const MAX_MESSAGES: usize = 4096;
const MAX_FIELD_CHARS: usize = 1_048_576;
const MAX_INPUTS: usize = 512;
/// Answers one fixed-question request may ask for (inputs times questions);
/// this keeps the native reply well inside `dispatch_extract`'s 16 MiB read.
const MAX_ANSWERS: usize = 16_384;
/// Label-name bytes the answers of one request may repeat (inputs times the
/// JSON-encoded bytes of the question names, as the response writes them); a
/// model's labels are not bounded in length.
const MAX_ANSWER_NAME_BYTES: usize = 4 * 1024 * 1024;
/// Labels an unknown-name error lists; a model's labels are not bounded in
/// number or length.
const LISTED_LABELS: usize = 8;
const MAX_SEGMENT_CHARS: usize = 128;
/// Item error codes that mean the input itself could not be read; any other is
/// a worker failure and keeps its server status.
const INPUT_ERROR_CODES: [&str; 2] = ["INPUT_TOO_LONG", "INVALID_INPUT"];
/// Answers from two checkpoint versions in one request: a rollout in progress,
/// answered 503 so the caller retries.
const VERSION_CONFLICT: &str = "MODEL_VERSION_CONFLICT";
/// The code the gateway writes in a slot whose worker result it could not decode.
const RESULT_DECODE_FAILED: &str = "RESULT_DECODE_FAILED";
/// The code a worker error without one is reported under: a server fault, not
/// a refusal of the input.
const MALFORMED_ERROR_CODE: &str = "inference_error";
const ITEM_FAILED_MESSAGE: &str = "the model failed to answer an input";
const PROBABILITY_TOLERANCE: f64 = 1e-4;

#[derive(Debug)]
struct Invalid {
    message: String,
    param: Option<String>,
    code: &'static str,
}

fn invalid(message: impl Into<String>, param: &str) -> Invalid {
    Invalid {
        message: message.into(),
        param: (!param.is_empty()).then(|| param.to_string()),
        code: "invalid_request",
    }
}

fn text<'a>(value: Option<&'a Value>, param: &str) -> Result<&'a str, Invalid> {
    let value = value
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("must be a string", param))?;
    if value.chars().count() > MAX_FIELD_CHARS {
        return Err(invalid(
            format!("must contain at most {MAX_FIELD_CHARS} characters"),
            param,
        ));
    }
    Ok(value)
}

fn fields(value: &Map<String, Value>, allowed: &[&str], param: &str) -> Result<(), Invalid> {
    for key in value.keys() {
        if !allowed.contains(&key.as_str()) {
            let key = shown_model(key);
            let param = if param.is_empty() {
                key
            } else {
                format!("{param}.{key}")
            };
            return Err(Invalid {
                code: "unsupported_field",
                ..invalid("unsupported field", &param)
            });
        }
    }
    Ok(())
}

fn common(body: &Map<String, Value>) -> Result<&str, Invalid> {
    let model = text(body.get("model"), "model")?;
    if !is_valid_compat_model_id(model) {
        return Err(invalid("invalid model id", "model"));
    }
    if let Some(identifier) = body
        .get("safety_identifier")
        .filter(|value| !value.is_null())
    {
        if text(Some(identifier), "safety_identifier")?.chars().count() > 128 {
            return Err(invalid(
                "must contain at most 128 characters",
                "safety_identifier",
            ));
        }
    }
    Ok(model)
}

fn validate_input(value: Option<&Value>, base: &str) -> Result<(), Invalid> {
    if value.is_some_and(Value::is_string) {
        return Ok(());
    }
    let messages = value
        .and_then(Value::as_array)
        .filter(|messages| (1..=MAX_MESSAGES).contains(&messages.len()))
        .ok_or_else(|| {
            invalid(
                format!("must be text or 1 to {MAX_MESSAGES} text messages"),
                base,
            )
        })?;
    for (index, message) in messages.iter().enumerate() {
        let param = format!("{base}[{index}]");
        let message = message
            .as_object()
            .ok_or_else(|| invalid("must be a message object", &param))?;
        fields(message, &["type", "role", "content", "phase"], &param)?;
        if message.get("type").is_some_and(|kind| kind != "message") {
            return Err(invalid(
                "SIE decision models support text messages, not tool calls or media",
                &format!("{param}.type"),
            ));
        }
        let role = message.get("role").and_then(Value::as_str);
        if !matches!(role, Some("user" | "developer" | "system" | "assistant")) {
            return Err(invalid(
                "unsupported message role",
                &format!("{param}.role"),
            ));
        }
        if message.get("phase").is_some_and(|phase| {
            !phase.is_null() && phase != "commentary" && phase != "final_answer"
        }) {
            return Err(invalid(
                "unsupported message phase",
                &format!("{param}.phase"),
            ));
        }
        let content = message.get("content");
        if content.is_some_and(Value::is_string) {
            continue;
        }
        let parts = content
            .and_then(Value::as_array)
            .filter(|parts| !parts.is_empty())
            .ok_or_else(|| {
                invalid(
                    "must be text or a non-empty list of text parts",
                    &format!("{param}.content"),
                )
            })?;
        for (index, part) in parts.iter().enumerate() {
            let param = format!("{param}.content[{index}]");
            let part = part
                .as_object()
                .ok_or_else(|| invalid("must be a text part", &param))?;
            let kind = part.get("type").and_then(Value::as_str);
            let supported = if role == Some("assistant") {
                matches!(kind, Some("output_text" | "refusal"))
            } else {
                kind == Some("input_text")
            };
            if !supported {
                return Err(invalid(
                    "SIE decision models read text only; unsupported content part",
                    &format!("{param}.type"),
                ));
            }
            let field = if kind == Some("refusal") {
                "refusal"
            } else {
                "text"
            };
            fields(part, &["type", field], &param)?;
            if !part.get(field).is_some_and(Value::is_string) {
                return Err(invalid("must be a string", &format!("{param}.{field}")));
            }
        }
    }
    Ok(())
}

/// The native request and the original question array needed to render answers.
fn normalize_request(parsed: &Value) -> Result<(Value, Vec<Value>), Invalid> {
    let body = parsed
        .as_object()
        .ok_or_else(|| invalid("request body must be a JSON object", ""))?;
    fields(
        body,
        &[
            "model",
            "input",
            "questions",
            "safety_identifier",
            "lora_adapter",
            "lora",
            "lora_id",
        ],
        "",
    )?;
    let model = common(body)?;
    validate_input(body.get("input"), "input")?;
    let questions = body
        .get("questions")
        .and_then(Value::as_array)
        .filter(|questions| (1..=MAX_QUESTIONS).contains(&questions.len()))
        .ok_or_else(|| {
            invalid(
                format!("must contain 1 to {MAX_QUESTIONS} questions"),
                "questions",
            )
        })?;
    let mut native = Map::new();
    for (index, question) in questions.iter().enumerate() {
        let param = format!("questions[{index}]");
        let question = question
            .as_object()
            .ok_or_else(|| invalid("must be a question object", &param))?;
        let kind = question.get("type").and_then(Value::as_str);
        if !matches!(kind, Some("predicate" | "choice" | "score")) {
            return Err(invalid(
                "must be predicate, choice, or score",
                &format!("{param}.type"),
            ));
        }
        let kind = kind.unwrap();
        let mut allowed = vec!["type", "name", "instructions"];
        if kind == "choice" {
            allowed.push("choices");
        } else if kind == "score" {
            allowed.push("levels");
        }
        fields(question, &allowed, &param)?;
        let instructions = text(
            question.get("instructions"),
            &format!("{param}.instructions"),
        )?;
        if let Some(name) = question.get("name") {
            text(Some(name), &format!("{param}.name"))?;
        }
        let mut normalized = json!({
            "type": if kind == "predicate" { "noul" } else { kind },
            "instructions": instructions,
        });
        if kind != "predicate" {
            let (field, minimum, maximum) = if kind == "choice" {
                ("choices", 2, MAX_CHOICES)
            } else {
                ("levels", 1, MAX_SCORE_LEVELS)
            };
            let options = question
                .get(field)
                .and_then(Value::as_array)
                .filter(|options| (minimum..=maximum).contains(&options.len()))
                .ok_or_else(|| {
                    invalid(
                        format!("must contain {minimum} to {maximum} entries"),
                        &format!("{param}.{field}"),
                    )
                })?;
            let mut descriptions = Vec::new();
            let mut seen = Vec::new();
            for (index, option) in options.iter().enumerate() {
                let param = format!("{param}.{field}[{index}]");
                let option = option
                    .as_object()
                    .ok_or_else(|| invalid("must be an object", &param))?;
                let value_field = if kind == "choice" { "value" } else { "label" };
                fields(option, &[value_field, "description"], &param)?;
                let value = option.get(value_field).unwrap_or(&Value::Null);
                if kind == "choice" && !matches!(value, Value::String(_) | Value::Bool(_)) {
                    return Err(invalid(
                        "must be a string or boolean",
                        &format!("{param}.value"),
                    ));
                }
                if kind == "score" || value.is_string() {
                    text(Some(value), &format!("{param}.{value_field}"))?;
                }
                if kind == "choice" {
                    if seen.contains(&value) {
                        return Err(invalid(
                            "choice values must be unique",
                            &format!("{param}.value"),
                        ));
                    }
                    seen.push(value);
                }
                let description = option
                    .get("description")
                    .map(|value| text(Some(value), &format!("{param}.description")))
                    .transpose()?;
                let label = if kind == "choice" {
                    value.to_string()
                } else {
                    value.as_str().unwrap().to_string()
                };
                descriptions.push(match description.filter(|value| !value.is_empty()) {
                    Some(description) => format!("{label}: {description}"),
                    None => label,
                });
            }
            normalized["criteria"] = if kind == "choice" {
                Value::Object(
                    descriptions
                        .into_iter()
                        .enumerate()
                        .map(|(index, description)| (format!("option_{index}"), json!(description)))
                        .collect(),
                )
            } else {
                json!(descriptions)
            };
        }
        native.insert(format!("question_{index}"), normalized);
    }
    let selectors =
        super::lora::selectors(body).map_err(|error| invalid(error.message, error.field))?;
    let mut request = json!({"model": model, "state": body["input"], "questions": native});
    request.as_object_mut().unwrap().extend(selectors);
    Ok((request, questions.clone()))
}

/// A validated request to a model whose questions are fixed by its weights.
#[derive(Debug)]
struct FixedRequest {
    model: String,
    items: Vec<Value>,
    output_schema: Map<String, Value>,
    names: Vec<String>,
    omitted: bool,
    batch: bool,
    selectors: Map<String, Value>,
}

fn segment(value: &Value, param: &str) -> Result<String, Invalid> {
    value
        .as_str()
        .filter(|segment| (1..=MAX_SEGMENT_CHARS).contains(&segment.chars().count()))
        .map(str::to_string)
        .ok_or_else(|| {
            invalid(
                format!("must be a string of 1 to {MAX_SEGMENT_CHARS} characters"),
                param,
            )
        })
}

fn native_item(text: &Value, segment: Option<String>) -> Value {
    match segment {
        Some(segment) => json!({"text": text, "metadata": {"segment": segment}}),
        None => json!({"text": text}),
    }
}

/// Validate a request to a model whose questions are fixed by its weights.
///
/// Such a model reads one text per input and answers predicate questions
/// selected by `name`, one of its `labels`; `instructions` are optional and
/// not read. `questions` may be
/// omitted, meaning every question that applies. `inputs` scores several texts
/// in one request, each with its own `segment`; `segment` goes with `input`
/// for one text.
fn normalize_fixed_request(parsed: &Value, labels: &[String]) -> Result<FixedRequest, Invalid> {
    let body = parsed
        .as_object()
        .ok_or_else(|| invalid("request body must be a JSON object", ""))?;
    fields(
        body,
        &[
            "model",
            "input",
            "inputs",
            "segment",
            "questions",
            "safety_identifier",
            "lora_adapter",
            "lora",
            "lora_id",
        ],
        "",
    )?;
    let selectors =
        super::lora::selectors(body).map_err(|error| invalid(error.message, error.field))?;
    let model = common(body)?;
    if body.contains_key("input") == body.contains_key("inputs") {
        return Err(invalid("supply either input or inputs", "input"));
    }
    let mut items = Vec::new();
    if let Some(entries) = body.get("inputs") {
        if body.contains_key("segment") {
            return Err(invalid("set segment on each entry of inputs", "segment"));
        }
        let entries = entries
            .as_array()
            .filter(|entries| (1..=MAX_INPUTS).contains(&entries.len()))
            .ok_or_else(|| invalid(format!("must contain 1 to {MAX_INPUTS} inputs"), "inputs"))?;
        for (index, entry) in entries.iter().enumerate() {
            let param = format!("inputs[{index}]");
            let entry = entry.as_object().ok_or_else(|| {
                invalid(
                    "must be an object with input and an optional segment",
                    &param,
                )
            })?;
            fields(entry, &["input", "segment"], &param)?;
            // Its size is the input's own error after this check (the per-item byte limit).
            entry
                .get("input")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("must be a string", &format!("{param}.input")))?;
            let segment = entry
                .get("segment")
                .map(|value| segment(value, &format!("{param}.segment")))
                .transpose()?;
            items.push(native_item(&entry["input"], segment));
        }
    } else {
        body.get("input")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("must be a string", "input"))?;
        let segment = body
            .get("segment")
            .map(|value| segment(value, "segment"))
            .transpose()?;
        items.push(native_item(&body["input"], segment));
    }
    let mut names = Vec::new();
    match body.get("questions") {
        None => {
            if labels.is_empty() {
                return Err(invalid(
                    format!("must contain 1 to {MAX_QUESTIONS} questions"),
                    "questions",
                ));
            }
            names = labels.to_vec();
        }
        Some(questions) => {
            let questions = questions
                .as_array()
                .filter(|questions| (1..=MAX_QUESTIONS).contains(&questions.len()))
                .ok_or_else(|| {
                    invalid(
                        format!("must contain 1 to {MAX_QUESTIONS} questions"),
                        "questions",
                    )
                })?;
            for (index, question) in questions.iter().enumerate() {
                let param = format!("questions[{index}]");
                let question = question
                    .as_object()
                    .ok_or_else(|| invalid("must be a question object", &param))?;
                if question.get("type").and_then(Value::as_str) != Some("predicate") {
                    return Err(invalid(
                        "this model answers predicate questions only",
                        &format!("{param}.type"),
                    ));
                }
                fields(question, &["type", "name", "instructions"], &param)?;
                if let Some(instructions) = question.get("instructions") {
                    text(Some(instructions), &format!("{param}.instructions"))?;
                }
                let name = text(question.get("name"), &format!("{param}.name"))?;
                if !labels.iter().any(|label| label == name) {
                    return Err(invalid(
                        format!(
                            "unknown question name; this model answers [{}]{}",
                            labels
                                .iter()
                                .take(LISTED_LABELS)
                                .map(|label| serde_json::to_string(label).unwrap_or_default())
                                .collect::<Vec<_>>()
                                .join(", "),
                            if labels.len() > LISTED_LABELS {
                                format!(" and {} more", labels.len() - LISTED_LABELS)
                            } else {
                                String::new()
                            }
                        ),
                        &format!("{param}.name"),
                    ));
                }
                names.push(name.to_string());
            }
        }
    }
    if items.len() * names.len() > MAX_ANSWERS {
        let param = if body.contains_key("inputs") {
            "inputs"
        } else {
            "questions"
        };
        return Err(invalid(
            format!("inputs times questions must be at most {MAX_ANSWERS}"),
            param,
        ));
    }
    let name_bytes: usize = names
        .iter()
        .map(|name| serde_json::to_string(name).map_or(usize::MAX, |encoded| encoded.len()))
        .sum();
    if items.len().saturating_mul(name_bytes) > MAX_ANSWER_NAME_BYTES {
        let param = if body.contains_key("inputs") {
            "inputs"
        } else {
            "questions"
        };
        return Err(invalid(
            format!(
                "inputs times the JSON-encoded bytes of the question names must be at most {MAX_ANSWER_NAME_BYTES}"
            ),
            param,
        ));
    }
    let output_schema = names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            (
                format!("question_{index}"),
                json!({"type": "noul", "name": name}),
            )
        })
        .collect();
    Ok(FixedRequest {
        model: model.to_string(),
        items,
        output_schema,
        names,
        omitted: !body.contains_key("questions"),
        batch: body.contains_key("inputs"),
        selectors,
    })
}

/// The status of a fixed-question request failed by `code`.
fn fixed_failure_status(code: &str) -> StatusCode {
    if code == VERSION_CONFLICT {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        worker_error_http_status(code)
    }
}

/// The `INPUT_TOO_LONG` result of an `inputs` entry whose text and metadata
/// exceed the per-item byte limit, as the worker counts them.
fn oversize_error(item: &Value, limit: usize) -> Option<Value> {
    let text = item["text"].as_str().map_or(0, str::len);
    let metadata = item
        .get("metadata")
        .filter(|metadata| metadata.as_object().is_some_and(|map| !map.is_empty()));
    let size = match metadata {
        Some(metadata) => rmpv::ext::to_value(metadata)
            .ok()
            .and_then(|value| super::proxy::worker_metadata_encoded_size(&value))
            .map_or(usize::MAX, |size| text.saturating_add(size)),
        None => text,
    };
    (size > limit).then(|| {
        let what = if metadata.is_some() {
            "text and metadata"
        } else {
            "text"
        };
        json!({"data": {}, "error": {
            "code": "INPUT_TOO_LONG",
            "message": format!("Field 'input' must hold at most {limit} bytes of UTF-8 {what}"),
        }})
    })
}

/// How a fixed-question extract result renders, or why it cannot.
#[derive(Debug)]
enum FixedRendering {
    Body(Value),
    /// The model refused the only input of a single-input request: code,
    /// message and the request field it refused (`input` or `segment`).
    Refused(String, String, &'static str),
    /// The worker failed an input for a reason other than the input.
    Failed(String, String),
    /// The worker answered an input with a malformed refusal: a server fault
    /// whose answers the gateway discards.
    Malformed(String),
}

/// Render per-input extract results in request and question order. An input
/// the model could not read is answered `input_error`; it becomes that input's
/// error, or the request's when it is the only input; any other failed input
/// fails the request. A `not_applicable`
/// answer is dropped when `questions` were omitted. Every
/// answer of a versioned model carries the version of the weights, which must
/// agree.
fn response_from_fixed_extract(
    results: &[Value],
    request: &FixedRequest,
    input_tokens: u64,
) -> Result<FixedRendering, &'static str> {
    if results.len() != request.items.len() {
        return Err("decision result count does not match the inputs");
    }
    // A worker failure decides the response whatever order the items came back
    // in, before any answers are compared; a terminal failure outranks a
    // retryable one, except LORA_LOADING: one worker can refuse a LoRA that
    // another is still loading.
    let lora_loading = results
        .iter()
        .any(|result| result["error"]["code"] == LORA_LOADING_ERROR_CODE);
    let mut retryable: Option<(String, String)> = None;
    for result in results {
        let item_error = result.get("error").filter(|error| !error.is_null());
        let answer = systemone::refusal_answer(result);
        let input_code = |error: &Value| {
            error["code"]
                .as_str()
                .is_some_and(|code| INPUT_ERROR_CODES.contains(&code))
        };
        // A refusal answer without an input code is malformed model output,
        // whatever code it names and whatever error the item carries; otherwise
        // an item error with another code is a worker failure.
        if let Some(answer) = answer.filter(|answer| !input_code(answer)) {
            let message = answer
                .get("message")
                .and_then(Value::as_str)
                .filter(|message| !message.is_empty())
                .unwrap_or(ITEM_FAILED_MESSAGE);
            return Ok(FixedRendering::Malformed(message.into()));
        }
        let failure = match item_error {
            Some(error) if !input_code(error) => Some((
                error,
                error
                    .get("code")
                    .and_then(Value::as_str)
                    .filter(|code| !code.is_empty())
                    .unwrap_or(MALFORMED_ERROR_CODE),
            )),
            _ => None,
        };
        if let Some((error, code)) = failure {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .filter(|message| !message.is_empty())
                .unwrap_or(ITEM_FAILED_MESSAGE);
            // A worker's own load-failure text can name internal paths.
            let message = if code == "MODEL_LOAD_FAILED" {
                crate::queue::streaming::MODEL_LOAD_FAILED_PUBLIC_MESSAGE
            } else {
                message
            };
            // A rate-limited input is retried later too, so it does not outrank a
            // terminal failure; a cold-start refusal is final.
            if fixed_failure_status(code) != StatusCode::SERVICE_UNAVAILABLE
                && code != "rate_limit_exceeded"
            {
                if lora_loading {
                    continue;
                }
                return Ok(FixedRendering::Failed(code.into(), message.into()));
            }
            retryable.get_or_insert((code.into(), message.into()));
        }
    }
    if let Some((code, message)) = retryable {
        return Ok(FixedRendering::Failed(code, message));
    }
    // During a checkpoint rollout the items of one request can be answered by
    // different workers; one response version must cover every answer. Checked
    // over all answers before any renders.
    let mut versions: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    let mut unversioned = false;
    for answer in results.iter().flat_map(|result| {
        result["data"]
            .as_object()
            .into_iter()
            .flat_map(|answers| answers.values())
    }) {
        match answer.get("version") {
            Some(answered) => {
                versions.insert(
                    answered
                        .as_str()
                        .ok_or("decision version must be a string")?,
                );
            }
            None => unversioned = true,
        }
    }
    if versions.len() > 1 {
        return Ok(FixedRendering::Failed(
            VERSION_CONFLICT.into(),
            "decision answers disagree on the model version".into(),
        ));
    }
    if !versions.is_empty() && unversioned {
        return Ok(FixedRendering::Failed(
            VERSION_CONFLICT.into(),
            "decision answers mix versioned and unversioned results".into(),
        ));
    }
    let version = versions.into_iter().next();
    let mut rendered = Vec::with_capacity(results.len());
    for result in results {
        let refusal = systemone::refusal_answer(result);
        let item_error = result.get("error").filter(|error| !error.is_null());
        // The adapter's refusal answer, when it sent one beside the item error,
        // names the segment.
        let input_item_error = item_error.is_some_and(|error| {
            error["code"]
                .as_str()
                .is_some_and(|code| INPUT_ERROR_CODES.contains(&code))
        });
        let chosen = if input_item_error {
            refusal.or(item_error)
        } else {
            item_error.or(refusal)
        };
        if let Some(failure) = chosen {
            let code = failure
                .get("code")
                .and_then(Value::as_str)
                .filter(|code| !code.is_empty())
                .unwrap_or(MALFORMED_ERROR_CODE);
            let message = failure
                .get("message")
                .and_then(Value::as_str)
                .filter(|message| !message.is_empty());
            if !INPUT_ERROR_CODES.contains(&code) {
                let message = message.unwrap_or(ITEM_FAILED_MESSAGE);
                return Ok(FixedRendering::Failed(code.into(), message.into()));
            }
            let message = message.unwrap_or("invalid input");
            if !request.batch {
                let param = if failure.get("param").and_then(Value::as_str) == Some("segment") {
                    "segment"
                } else {
                    "input"
                };
                return Ok(FixedRendering::Refused(code.into(), message.into(), param));
            }
            rendered.push(json!({"error": {"message": message, "code": code}}));
            continue;
        }
        let mut answers = Vec::with_capacity(request.names.len());
        for (index, name) in request.names.iter().enumerate() {
            let answer = result["data"]
                .get(format!("question_{index}"))
                .and_then(Value::as_object)
                .ok_or("missing decision answer")?;
            match answer.get("type").and_then(Value::as_str) {
                Some("not_applicable") => {
                    if !request.omitted {
                        answers.push(json!({"type": "not_applicable", "name": name}));
                    }
                }
                Some("refusal") => answers.push(json!({"type": "refusal", "name": name})),
                Some("noul") => answers.push(json!({
                    "type": "predicate", "name": name,
                    "probability": probability(answer.get("noul").unwrap_or(&Value::Null))?,
                })),
                _ => return Err("unexpected decision answer type"),
            }
        }
        rendered.push(json!({"answers": answers}));
    }
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    if let Some(version) = version {
        body.insert("version".into(), json!(version));
    }
    if request.batch {
        body.insert("results".into(), Value::Array(rendered));
    } else {
        body.insert("answers".into(), rendered.swap_remove(0)["answers"].take());
    }
    body.insert(
        "usage".into(),
        json!({
            "input_tokens": input_tokens, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": input_tokens,
        }),
    );
    Ok(FixedRendering::Body(Value::Object(body)))
}

fn probability(value: &Value) -> Result<f64, &'static str> {
    value
        .as_f64()
        .filter(|p| p.is_finite() && (0.0..=1.0).contains(p))
        .ok_or("invalid decision probability")
}

fn response_from_systemone(body: &Value, questions: &[Value]) -> Result<Value, &'static str> {
    let mut answers = Vec::with_capacity(questions.len());
    let mut version: Option<Option<&Value>> = None;
    for (index, question) in questions.iter().enumerate() {
        let answer = body["answers"]
            .get(format!("question_{index}"))
            .and_then(Value::as_object)
            .ok_or("missing decision answer")?;
        let answered = answer.get("version").filter(|value| !value.is_null());
        if *version.get_or_insert(answered) != answered {
            return Err("decision answers disagree on the model version");
        }
        let kind = question["type"].as_str().ok_or("missing question type")?;
        let mut output = json!({"type": kind, "name": question.get("name")});
        if answer.get("type").and_then(Value::as_str) == Some("refusal") {
            output["type"] = json!("refusal");
        } else if kind == "predicate" {
            if answer.get("type").and_then(Value::as_str) != Some("noul") {
                return Err("unexpected predicate answer type");
            }
            output["probability"] = json!(probability(answer.get("noul").unwrap_or(&Value::Null))?);
        } else {
            if answer.get("type").and_then(Value::as_str) != Some(kind) {
                return Err("unexpected decision answer type");
            }
            let options = question[if kind == "choice" {
                "choices"
            } else {
                "levels"
            }]
            .as_array()
            .ok_or("missing decision options")?;
            let keys: Vec<String> = (0..options.len())
                .map(|index| {
                    if kind == "choice" {
                        format!("option_{index}")
                    } else {
                        index.to_string()
                    }
                })
                .collect();
            let probabilities = answer
                .get("probabilities")
                .and_then(Value::as_object)
                .filter(|values| {
                    values.len() == keys.len() && keys.iter().all(|key| values.contains_key(key))
                })
                .ok_or("decision probability keys do not match the options")?;
            let values: Vec<f64> = keys
                .iter()
                .map(|key| probability(&probabilities[key]))
                .collect::<Result<_, _>>()?;
            if (values.iter().sum::<f64>() - 1.0).abs() > PROBABILITY_TOLERANCE {
                return Err("decision probabilities must sum to one");
            }
            if kind == "choice" {
                let choice = answer
                    .get("choice")
                    .and_then(Value::as_str)
                    .and_then(|choice| keys.iter().position(|key| key == choice))
                    .ok_or("decision choice is not an allowed option")?;
                output["choice"] = options[choice]["value"].clone();
                output["probabilities"] = Value::Array(
                    options
                        .iter()
                        .zip(&values)
                        .map(|(option, p)| json!({"value": option["value"], "probability": p}))
                        .collect(),
                );
                output["confidence"] = json!(systemone::choice_confidence(&values));
            } else {
                output["score"] = json!(values
                    .iter()
                    .enumerate()
                    .map(|(index, p)| index as f64 * p)
                    .sum::<f64>());
                output["probabilities"] = Value::Array(options.iter().zip(&values).enumerate().map(|(index, (option, p))| {
                    json!({"value": index, "label": option["label"], "probability": p})
                }).collect());
                output["confidence"] = json!(systemone::score_confidence(&values));
            }
        }
        answers.push(output);
    }
    let tokens = body["usage"]["input_tokens"]
        .as_u64()
        .ok_or("invalid input token count")?;
    let model = body["model"].as_str().ok_or("invalid decision model")?;
    let mut response = json!({
        "model": model, "answers": answers,
        "usage": {
            "input_tokens": tokens, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": tokens,
        }
    });
    if let Some(version) = version.flatten() {
        response["version"] = json!(version
            .as_str()
            .ok_or("decision version must be a string")?);
    }
    Ok(response)
}

fn api_error(status: StatusCode, message: &str, param: Option<&str>, code: &str) -> Response {
    (status, Json(json!({"error": {
        "message": message, "type": if status.is_server_error() { "server_error" } else { "invalid_request_error" },
        "param": param, "code": code,
    }}))).into_response()
}

fn copy_response_parts(parts: Parts, mut output: Response) -> Response {
    *output.extensions_mut() = parts.extensions;
    for (name, value) in &parts.headers {
        if name == header::RETRY_AFTER {
            if let Some((seconds, millis)) =
                value.to_str().ok().and_then(systemone::capped_retry_after)
            {
                if let (Ok(seconds), Ok(millis)) = (
                    HeaderValue::from_str(&seconds),
                    HeaderValue::from_str(&millis),
                ) {
                    output.headers_mut().insert(header::RETRY_AFTER, seconds);
                    output
                        .headers_mut()
                        .insert(HeaderName::from_static("retry-after-ms"), millis);
                }
            }
        } else if is_openai_compat_forwarded_header(name.as_str()) || name == "x-sie-error-code" {
            output.headers_mut().insert(name.clone(), value.clone());
        }
    }
    output
}

fn translation_fault(parts: Parts, stage: &'static str) -> Response {
    let output = copy_response_parts(
        parts,
        api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "model returned an invalid decision result",
            None,
            "INTERNAL_ERROR",
        ),
    );
    GatewayOwnedFault::new(stage).mark(output)
}

async fn translate_response(response: Response, questions: &[Value]) -> Response {
    let (parts, body) = response.into_parts();
    if parts.status != StatusCode::OK {
        let parsed: Value = match to_bytes(body, MAX_ERROR_BYTES).await {
            Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or(Value::Null),
            Err(_) => Value::Null,
        };
        let (code, message) = systemone::error_parts(&parsed);
        let location = parsed["detail"]
            .as_array()
            .and_then(|errors| errors.first())
            .and_then(|error| error["loc"].as_array())
            .map(|loc| {
                loc.iter()
                    .skip(1)
                    .map(|part| match part.as_str() {
                        Some("state") => "input".to_string(),
                        Some(part) => part.to_string(),
                        None => part.to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(".")
            })
            .filter(|param| !param.is_empty());
        let status = if parts.status == StatusCode::UNPROCESSABLE_ENTITY {
            StatusCode::BAD_REQUEST
        } else {
            parts.status
        };
        let output = api_error(
            status,
            message.unwrap_or("request failed"),
            location.as_deref(),
            code.unwrap_or("invalid_request"),
        );
        return copy_response_parts(parts, output);
    }
    let parsed = match read_inner_answer(body).await {
        Ok(value) => value,
        Err(UnreadAnswer::NotJson(_)) => {
            return translation_fault(parts, "decode_decisions_response")
        }
        Err(UnreadAnswer::TooLarge { .. } | UnreadAnswer::Unreadable) => {
            return translation_fault(parts, "read_decisions_response")
        }
    };
    match response_from_systemone(&parsed, questions) {
        Ok(body) => copy_response_parts(parts, Json(body).into_response()),
        Err(_) => translation_fault(parts, "format_decisions"),
    }
}

/// `/v1/decisions` for a model whose questions are fixed by its weights: one
/// native `extract` of every input.
async fn fixed_decisions(
    state: Arc<AppState>,
    parts: axum::http::request::Parts,
    parsed: &Value,
    resolved: &str,
    labels: &[String],
    alias: &super::proxy::ResolvedModelSpec,
) -> Response {
    let request = match normalize_fixed_request(parsed, labels) {
        Ok(request) => request,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                &error.message,
                error.param.as_deref(),
                error.code,
            )
        }
    };
    super::proxy::check_sdk_version(&parts.headers);
    let mut options = request.selectors.clone();
    if let Err(refusal) = super::proxy::select_alias_lora_option(&state, alias, &mut options) {
        let param = systemone::alias_lora_param(refusal);
        return api_error(
            StatusCode::BAD_REQUEST,
            &refusal.message(&request.model, param),
            Some(param),
            "invalid_request",
        );
    }
    options.insert("overflow_policy".into(), json!("error"));
    // An input of a batch over the per-item text limit is that input's own error;
    // its neighbors still run. A single input keeps the request-level refusal.
    let oversized: Vec<Option<Value>> = request
        .items
        .iter()
        .map(|item| oversize_error(item, state.config.max_item_text_bytes))
        .collect();
    let sent: Vec<&Value> = request
        .items
        .iter()
        .zip(&oversized)
        .filter(|(_, error)| error.is_none())
        .map(|(item, _)| item)
        .collect();
    let (headers, native) = if sent.is_empty() {
        // Nothing reaches the native proxy, which is what refuses bad routing headers.
        let model = resolved
            .rsplit_once(":/")
            .map_or(resolved, |(_, model)| model);
        let display_model = parsed["model"].as_str().unwrap_or(model);
        let options = Value::Object(options.clone());
        // The native path's refusals, in its order.
        let mut ext = parts.extensions.clone();
        ext.insert(super::proxy::CompatibilityRoute);
        let refusal = super::proxy::invalid_remote_header_response("extract", &parts.headers)
            .or(
                super::proxy::routing_refusal(&state, &parts.headers, &ext, resolved, "extract")
                    .await,
            )
            .or_else(|| {
                // The LoRA an alias selects was checked when it was selected.
                if alias.lora.is_some() {
                    return None;
                }
                super::proxy::undeclared_lora_refusal(
                    &state,
                    "extract",
                    model,
                    display_model,
                    Some(&options),
                )
            });
        if let Some(refusal) = refusal {
            return translate_response(systemone::translate_error(refusal).await, &[]).await;
        }
        // A single input refuses the request, as sie-server does.
        if !request.batch {
            let message = oversized[0].as_ref().map_or("", |error| {
                error["error"]["message"].as_str().unwrap_or_default()
            });
            return api_error(
                StatusCode::BAD_REQUEST,
                message,
                Some("input"),
                "INPUT_TOO_LONG",
            );
        }
        (HeaderMap::new(), json!({"items": []}))
    } else {
        let extract = json!({
            "items": sent,
            "params": {"output_schema": request.output_schema, "options": options},
        });
        // Every input answers in its slot, so this renderer decides the request.
        let mut extensions = parts.extensions;
        extensions.insert(super::proxy::WholeBatch);
        if alias.lora.is_some() {
            if let Some(source) =
                super::proxy::selected_lora_source(Some(&extract["params"]["options"]))
            {
                extensions.insert(source);
            }
        }
        let dispatched = systemone::dispatch_extract(
            state,
            &parts.headers,
            parts.version,
            extensions,
            resolved,
            &extract,
        )
        .await;
        match dispatched {
            Ok(result) => result,
            Err(response) => {
                // A retryable failure keeps a retry hint, as sie-server sends.
                let mut response = translate_response(response, &[]).await;
                if response.status() == StatusCode::SERVICE_UNAVAILABLE {
                    response
                        .headers_mut()
                        .entry(header::RETRY_AFTER)
                        .or_insert(HeaderValue::from_static("1"));
                }
                return response;
            }
        }
    };
    let mut carrier = Response::new(Body::empty());
    *carrier.headers_mut() = headers;
    let (response_parts, _) = carrier.into_parts();
    let native_items = native
        .get("items")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    if native_items.len() != sent.len() {
        tracing::warn!(
            reason = "decision result count does not match the dispatched inputs",
            "fixed-question decision result could not be rendered"
        );
        return translation_fault(response_parts, "format_decisions");
    }
    let mut answered = native_items.iter();
    let results: Vec<Value> = oversized
        .into_iter()
        .map(|error| error.unwrap_or_else(|| answered.next().cloned().unwrap_or(Value::Null)))
        .collect();
    let results = results.as_slice();
    // The queued extract reply carries no `usage`; metered deployments report
    // units in `X-SIE-Units-*` headers instead.
    let input_tokens = native["usage"]["input_tokens"].as_u64().unwrap_or(0);
    match response_from_fixed_extract(results, &request, input_tokens) {
        Ok(FixedRendering::Body(body)) => {
            copy_response_parts(response_parts, Json(body).into_response())
        }
        Ok(FixedRendering::Refused(code, message, param)) => copy_response_parts(
            response_parts,
            api_error(StatusCode::BAD_REQUEST, &message, Some(param), &code),
        ),
        Ok(FixedRendering::Malformed(message)) => {
            let response = (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {
                    "message": message, "type": "server_error", "param": null,
                    "code": MALFORMED_ERROR_CODE,
                }})),
            )
                .into_response();
            // The worker answered; the gateway discards a malformed answer.
            GatewayOwnedFault::new("malformed_result")
                .mark(copy_response_parts(response_parts, response))
        }
        Ok(FixedRendering::Failed(code, message)) => {
            let status = fixed_failure_status(&code);
            // A worker failure is the server's, whatever its status, except a
            // request the worker refused as a whole.
            let kind = if code == "invalid_request" {
                "invalid_request_error"
            } else {
                "server_error"
            };
            let mut response = (
                status,
                Json(json!({"error": {
                    "message": message, "type": kind, "param": null, "code": code,
                }})),
            )
                .into_response();
            // A worker rate limit is retried later too; a cold-start refusal is final.
            if status == StatusCode::SERVICE_UNAVAILABLE || code == "rate_limit_exceeded" {
                // The longest retry delay a failed item's worker asked for, bounded
                // as the native path bounds it.
                let hint = native_items
                    .iter()
                    .filter_map(|item| item["error"]["retry_after_s"].as_u64())
                    .filter_map(|seconds| u16::try_from(seconds).ok())
                    .filter(|seconds| (1..=60).contains(seconds))
                    .max();
                // A code without a mapping (transport_failure) keeps the items' hint.
                let retry_after = super::proxy::worker_error_retry_after(&code, hint)
                    .map(|(seconds, _)| seconds)
                    .or_else(|| hint.map(|seconds| seconds.to_string()))
                    .unwrap_or_else(|| "1".to_string());
                // The retry headers the native path sends for a retryable failure.
                let millis = retry_after.parse::<u64>().map_or_else(
                    |_| "1000".to_string(),
                    |seconds| (seconds * 1000).to_string(),
                );
                for (name, value) in [
                    (header::RETRY_AFTER, retry_after.as_str()),
                    (HeaderName::from_static("retry-after-ms"), millis.as_str()),
                    (HeaderName::from_static("x-sie-error-code"), code.as_str()),
                ] {
                    if let Ok(value) = HeaderValue::from_str(value) {
                        response.headers_mut().insert(name, value);
                    }
                }
            }
            let response = copy_response_parts(response_parts, response);
            // The workers answered; the gateway discards answers from two versions,
            // or could not decode a result it received.
            match code.as_str() {
                VERSION_CONFLICT => GatewayOwnedFault::new("version_conflict").mark(response),
                RESULT_DECODE_FAILED => GatewayOwnedFault::new("decode_result").mark(response),
                _ => response,
            }
        }
        Err(reason) => {
            tracing::warn!(
                reason,
                "fixed-question decision result could not be rendered"
            );
            translation_fault(response_parts, "format_decisions")
        }
    }
}

#[utoipa::path(
    post, path = "/v1/decisions", tag = "inference",
    description = "OpenAI-compatible text decisions over SIE decision models. Answers 1 to 200 ordered predicate, choice, or score questions given in `questions`; a fixed-question model called without `questions` answers each of its labels that applies, however many that is. Choices preserve string and boolean values. Supports text or text-only messages. A fixed-question model reads text only and takes named predicate questions; message lists, choice and score questions are for the other decision models. Images, tools, cache options, and backend fields are rejected. Oversized model inputs are refused rather than truncated.",
    request_body = crate::openapi::DecisionRequest,
    params(
        ("X-SIE-MACHINE-PROFILE" = Option<String>, Header, description = "Preferred GPU or machine profile"),
        ("X-SIE-Pool" = Option<String>, Header, description = "Explicit pool routing override"),
        ("X-SIE-SDK-Version" = Option<String>, Header, description = "Client SDK version for skew warnings")
    ),
    responses(
        (status = 200, description = "Answers in question order, for each input of `inputs`", body = crate::openapi::DecisionResponses),
        (status = 400, description = "Invalid or unsupported input", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 401, description = "Missing or invalid bearer token"),
        (status = 404, description = "Model not found", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 413, description = "Request body too large, or a fixed-question input whose worker result exceeded the transport limit (PAYLOAD_TOO_LARGE)", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 408, description = "A fixed-question input's worker request was cancelled (cancelled)", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 429, description = "A fixed-question input's worker was rate limited (rate_limit_exceeded, COLD_START_RATE_LIMITED)", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 500, description = "Invalid model result or a failed inference", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 502, description = "Model load failed (MODEL_LOAD_FAILED)", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 503, description = "Model loading, capacity exhausted, or a fixed-question request whose answers came from two checkpoint versions, or from versioned and unversioned weights, during a rollout (MODEL_VERSION_CONFLICT); Retry-After at most 60 seconds", body = crate::openapi::OpenAIErrorEnvelope)
    )
)]
pub async fn proxy_decisions(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let bytes = match to_bytes(body, MAX_BODY_BYTES).await {
        Ok(bytes) => bytes,
        Err(error) => {
            let (status, code, message) = request_body_error(&error, MAX_BODY_BYTES);
            return api_error(status, &message, None, code);
        }
    };
    let parsed: Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(_) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "request body must be valid JSON",
                None,
                "invalid_request",
            )
        }
    };
    let model = parsed
        .get("model")
        .and_then(Value::as_str)
        .filter(|model| is_valid_compat_model_id(model));
    let labels = match model {
        Some(model) => {
            match systemone::fixed_question_labels(&state, model, &parts.extensions).await {
                Ok(labels) => labels,
                Err(refusal) => return refusal,
            }
        }
        None => None,
    };
    if let Some((target, labels, resolved)) = labels {
        return fixed_decisions(state, parts, &parsed, &target, &labels, &resolved).await;
    }
    let (native, questions) = match normalize_request(&parsed) {
        Ok(value) => value,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                &error.message,
                error.param.as_deref(),
                error.code,
            )
        }
    };
    let bytes = match serde_json::to_vec(&native) {
        Ok(bytes) => bytes,
        Err(_) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "failed to build decision request",
                None,
                "INTERNAL_ERROR",
            )
        }
    };
    // The authenticated identity, the model access policy context and all other
    // extensions of the caller move to the inner request. System One applies
    // the native path's routing/header allowlists and sets CompatibilityRoute
    // itself.
    let inner = InnerRequest {
        route: InnerRoute::Dialect,
        uri: Uri::from_static("/v1/systemone"),
        content_type: "application/json",
        caller_headers: &parts.headers,
        version: parts.version,
        extensions: parts.extensions,
    }
    .build(bytes);
    let response = systemone::proxy_systemone(State(state), inner).await;
    translate_response(response, &questions).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handlers::test_support::{
        TestGateway, LOCAL_DECISION_MODEL, LOCAL_ENCODE_MODEL, LOCAL_LANE,
    };
    use crate::server::{create_router, ModelAccessPolicy};
    use axum::http::Method;
    use tower::ServiceExt;

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../../../wire-fixtures/decisions.json")).unwrap()
    }

    fn predicate_request() -> Value {
        json!({"model": "acme/decide", "input": "Continue?", "questions": [{"type": "predicate", "instructions": "Continue?"}]})
    }

    fn request(body: Value) -> Request {
        Request::builder()
            .method(Method::POST)
            .uri("/v1/decisions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap()
    }

    async fn body_json(response: Response) -> Value {
        serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap()
    }

    fn assert_close(actual: &Value, expected: &Value) {
        match (actual, expected) {
            (Value::Object(actual), Value::Object(expected)) => {
                assert_eq!(actual.len(), expected.len());
                for (key, value) in expected {
                    assert_close(&actual[key], value);
                }
            }
            (Value::Array(actual), Value::Array(expected)) => {
                assert_eq!(actual.len(), expected.len());
                for (actual, expected) in actual.iter().zip(expected) {
                    assert_close(actual, expected);
                }
            }
            (Value::Number(actual), Value::Number(expected)) => {
                assert!((actual.as_f64().unwrap() - expected.as_f64().unwrap()).abs() < 1e-9);
            }
            _ => assert_eq!(actual, expected),
        }
    }

    #[test]
    fn lora_selectors_survive_both_decision_translations() {
        for field in super::super::lora::FIELDS {
            for value in [Value::Null, json!("org/legal")] {
                let mut body = predicate_request();
                body[field] = value.clone();
                let (native, _) = normalize_request(&body).unwrap();
                let request = super::super::systemone::normalize_request(&native).unwrap();
                assert_eq!(
                    super::super::systemone::extract_body(&request)["params"]["options"][field],
                    value
                );
            }
        }
        let mut conflict = predicate_request();
        conflict["lora_adapter"] = Value::Null;
        conflict["lora"] = json!("legal");
        assert!(normalize_request(&conflict).is_err());
    }

    async fn assert_lora_error_fields(path: &str, base: Value, status: StatusCode) {
        let gateway = TestGateway::new(&[LOCAL_DECISION_MODEL]).await;
        let router = create_router(
            Arc::clone(&gateway.state),
            Arc::clone(&gateway.state.config),
        );
        let mut cases = Vec::new();
        for field in ["lora", "lora_id", "lora_adapter"] {
            for value in [
                json!(false),
                json!(1),
                json!([]),
                json!({}),
                json!(""),
                json!(" \t"),
            ] {
                cases.push((
                    json!({field: value}),
                    field,
                    format!("'{field}' must be a non-empty string or null"),
                ));
            }
        }
        for (first, second) in [
            ("lora_adapter", "lora"),
            ("lora_adapter", "lora_id"),
            ("lora", "lora_id"),
        ] {
            for (left, right) in [
                (Value::Null, json!("private-selection-a")),
                (json!("private-selection-a"), Value::Null),
                (json!("private-selection-a"), json!("private-selection-b")),
            ] {
                cases.push((
                    json!({first: left, second: right}),
                    second,
                    "LoRA selector fields must agree, including explicit null values".into(),
                ));
            }
        }
        for (selectors, field, message) in cases {
            let mut payload = base.clone();
            payload
                .as_object_mut()
                .unwrap()
                .extend(selectors.as_object().unwrap().clone());
            let request = Request::builder()
                .method(Method::POST)
                .uri(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                .unwrap();
            let response = router.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), status, "{path}: {selectors}");
            let body = body_json(response).await;
            if path == "/v1/decisions" {
                assert_eq!(
                    body["error"],
                    json!({
                        "message": message, "param": field,
                        "type": "invalid_request_error", "code": "invalid_request",
                    }),
                    "{selectors}"
                );
            } else {
                assert_eq!(
                    body["detail"][0]["loc"],
                    json!(["body", field]),
                    "{selectors}"
                );
                assert_eq!(body["detail"][0]["msg"], message, "{selectors}");
            }
            assert!(!body.to_string().contains("private-selection"));
            assert!(gateway.dispatcher.dispatched().is_empty());
        }
    }

    #[tokio::test]
    async fn registered_decisions_route_identifies_invalid_lora_fields() {
        assert_lora_error_fields(
            "/v1/decisions",
            predicate_request(),
            StatusCode::BAD_REQUEST,
        )
        .await;
    }

    #[tokio::test]
    async fn registered_systemone_route_identifies_invalid_lora_fields() {
        assert_lora_error_fields(
            "/v1/systemone",
            json!({"model": "acme/decide", "state": "Continue?", "questions": {"q": {"type": "noul"}}}),
            StatusCode::UNPROCESSABLE_ENTITY,
        )
        .await;
    }

    #[test]
    fn shared_fixtures_pin_request_and_response_parity() {
        for case in fixture()["requests"].as_array().unwrap() {
            let (native, questions) = normalize_request(&case["request"]).unwrap();
            assert_eq!(native, case["systemone"], "{}", case["name"]);
            let body = json!({"model": native["model"], "answers": case["native_answers"], "usage": {"input_tokens": 42}});
            assert_close(
                &response_from_systemone(&body, &questions).unwrap(),
                &case["response"],
            );
        }
        for case in fixture()["invalid_requests"].as_array().unwrap() {
            let error = normalize_request(&case["request"]).unwrap_err();
            assert_eq!(
                error.param.as_deref(),
                case["param"].as_str(),
                "{}",
                case["name"]
            );
        }
    }

    #[test]
    fn rejects_unsupported_fields_and_bounds_before_dispatch() {
        for field in [
            "prompt_cache_key",
            "prompt_cache_options",
            "temperature",
            "lora_path",
        ] {
            let mut body = predicate_request();
            body[field] = Value::Null;
            let error = normalize_request(&body).unwrap_err();
            assert_eq!(error.param.as_deref(), Some(field));
            assert_eq!(error.code, "unsupported_field");
        }
        for (field, value) in [
            (
                "questions",
                json!(vec![
                    json!({"type": "predicate", "instructions": "ok"});
                    MAX_QUESTIONS + 1
                ]),
            ),
            (
                "input",
                json!(vec![
                    json!({"role": "user", "content": "hi"});
                    MAX_MESSAGES + 1
                ]),
            ),
            ("safety_identifier", json!("é".repeat(129))),
            ("model", json!("a".repeat(MAX_FIELD_CHARS + 1))),
        ] {
            let mut body = predicate_request();
            body[field] = value;
            assert_eq!(
                normalize_request(&body).unwrap_err().param.as_deref(),
                Some(field)
            );
        }
        for question in [
            json!({"type": "choice", "instructions": "pick", "choices": vec![json!({"value": "a"}); MAX_CHOICES + 1]}),
            json!({"type": "score", "instructions": "rate", "levels": vec![json!({"label": "a"}); MAX_SCORE_LEVELS + 1]}),
            json!({"type": "predicate", "instructions": "x".repeat(MAX_FIELD_CHARS + 1)}),
            json!({"type": "predicate", "instructions": "hi", "name": Value::Null}),
            json!({"type": "predicate", "instructions": "hi", "criteria": []}),
        ] {
            let mut body = predicate_request();
            body["questions"] = json!([question]);
            assert!(normalize_request(&body).is_err());
        }
        let mut body = predicate_request();
        body["safety_identifier"] = json!("é".repeat(128));
        assert!(normalize_request(&body).is_ok());
    }

    #[test]
    fn text_message_roles_and_parts_are_validated() {
        for input in [
            json!([{ "role": "developer", "content": [{"type": "input_text", "text": "rule"}] }]),
            json!([{ "role": "system", "content": "rule", "phase": null }]),
            json!([{ "role": "assistant", "phase": "final_answer", "content": [{"type": "output_text", "text": "yes"}, {"type": "refusal", "refusal": "no"}] }]),
        ] {
            let mut body = predicate_request();
            body["input"] = input.clone();
            assert_eq!(normalize_request(&body).unwrap().0["state"], input);
        }
        for input in [
            json!([{ "role": "tool", "content": "untrusted" }]),
            json!([{ "role": "assistant", "content": [{"type": "input_text", "text": "bad"}] }]),
            json!([{ "role": "user", "content": [{"type": "input_text", "text": "bad", "prompt_cache_breakpoint": {"mode": "explicit"}}] }]),
            json!([{ "role": "user", "content": [], "phase": "other" }]),
            json!([{ "role": "user", "content": [{"type": "input_text", "text": true}] }]),
            json!({"role": "user", "content": "hi"}),
        ] {
            let mut body = predicate_request();
            body["input"] = input;
            assert!(normalize_request(&body).is_err());
        }
    }

    #[test]
    fn invalid_native_answers_are_not_delivered() {
        let cases = fixture();
        let case = &cases["requests"][0];
        let (_, questions) = normalize_request(&case["request"]).unwrap();
        let valid =
            json!({"model": "m", "answers": case["native_answers"], "usage": {"input_tokens": 42}});
        for value in [
            json!(-0.1),
            json!(1.1),
            json!(true),
            json!("0.5"),
            Value::Null,
        ] {
            let mut body = valid.clone();
            body["answers"]["question_0"]["noul"] = value;
            assert!(response_from_systemone(&body, &questions).is_err());
        }
        for probabilities in [
            json!({"option_0": 0.9}),
            json!({"option_0": 0.9, "option_1": 0.1, "extra": 0.0}),
            json!({"option_0": 0.9, "option_1": 0.3}),
            json!({"option_0": -0.1, "option_1": 1.1}),
        ] {
            let mut body = valid.clone();
            body["answers"]["question_1"]["probabilities"] = probabilities;
            assert!(response_from_systemone(&body, &questions).is_err());
        }
        for value in [json!(-1), json!(true), json!(1.5), Value::Null] {
            let mut body = valid.clone();
            body["usage"]["input_tokens"] = value;
            assert!(response_from_systemone(&body, &questions).is_err());
        }
        let mut body = valid.clone();
        body["answers"]["question_1"]["choice"] = json!("billing");
        assert!(response_from_systemone(&body, &questions).is_err());
        let mut body = valid.clone();
        body["answers"]["question_0"] = json!({"type": "choice", "noul": 0.5});
        assert!(response_from_systemone(&body, &questions).is_err());
        let mut body = valid;
        body["answers"]
            .as_object_mut()
            .unwrap()
            .remove("question_2");
        assert!(response_from_systemone(&body, &questions).is_err());
    }

    #[test]
    fn answers_without_one_version_are_not_delivered() {
        let cases = fixture();
        let case = cases["requests"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == "versioned_answers")
            .unwrap();
        let (_, questions) = normalize_request(&case["request"]).unwrap();
        for (first, second) in [
            (json!("v7"), json!("v8")),
            (json!("v7"), Value::Null),
            (json!(7), json!(7)),
        ] {
            let body = json!({"model": "m", "usage": {"input_tokens": 42}, "answers": {
                "question_0": {"type": "noul", "noul": 0.5, "version": first},
                "question_1": {"type": "noul", "noul": 0.5, "version": second},
            }});
            assert!(response_from_systemone(&body, &questions).is_err());
        }
    }

    #[tokio::test]
    async fn registered_route_dispatches_native_extract_and_preserves_answer_order() {
        for case in fixture()["requests"].as_array().unwrap() {
            let gateway = TestGateway::new(&[LOCAL_DECISION_MODEL]).await;
            gateway
                .add_verified_worker("local-1", LOCAL_LANE, &["acme/decide"])
                .await;
            gateway
                .dispatcher
                .return_extract_data(case["native_answers"].clone());
            let mut body = case["request"].clone();
            body["model"] = json!("acme/decide");
            let router = create_router(
                Arc::clone(&gateway.state),
                Arc::clone(&gateway.state.config),
            );
            let response = router.oneshot(request(body)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = body_json(response).await;
            assert_close(&body["answers"], &case["response"]["answers"]);
            assert_eq!(body.get("version"), case["response"].get("version"));
            assert_eq!(body["model"], "acme/decide");
            assert_eq!(body["usage"]["input_tokens"], 0);
            assert_eq!(body["usage"]["total_tokens"], 0);
            let dispatched = gateway.dispatcher.dispatched();
            assert_eq!(dispatched.len(), 1);
            assert_eq!(dispatched[0].model, "acme/decide");
            assert_eq!(dispatched[0].endpoint, "extract");
        }
    }

    const FIXED_QUESTION_MODEL: &str = "\
sie_id: acme/policy
hf_id: acme/policy
tasks:
  extract: {}
profiles:
  default:
    adapter_path: sie_server.adapters.sglang.label_token:SGLangLabelTokenAdapter
    max_batch_tokens: 8192
    adapter_options:
      loadtime:
        prompt_template: \"Message: {text}\\nLabel:\"
        labels: {violence: \" C\", spam: \" A\", harassment: \" B\"}
";

    #[test]
    fn shared_fixtures_pin_fixed_question_parity() {
        for case in fixture()["fixed_requests"].as_array().unwrap() {
            let labels: Vec<String> = serde_json::from_value(case["labels"].clone()).unwrap();
            let request = normalize_fixed_request(&case["request"], &labels).unwrap();
            assert_eq!(
                json!(request.items),
                case["extract"]["items"],
                "{}",
                case["name"]
            );
            assert_eq!(
                Value::Object(request.output_schema.clone()),
                case["extract"]["output_schema"],
                "{}",
                case["name"]
            );
            let rendered = response_from_fixed_extract(
                case["native_results"].as_array().unwrap(),
                &request,
                case["input_tokens"].as_u64().unwrap(),
            )
            .unwrap();
            let body = match rendered {
                FixedRendering::Body(body) => body,
                FixedRendering::Refused(code, message, param) => {
                    assert_eq!(
                        json!({"code": code, "message": message, "param": param}),
                        case["refused"],
                        "{}",
                        case["name"]
                    );
                    continue;
                }
                FixedRendering::Malformed(message) => {
                    let failed = &case["failed"];
                    assert_eq!(
                        json!({"status": 500, "code": MALFORMED_ERROR_CODE, "message": message}),
                        json!({"status": failed["status"], "code": failed["code"], "message": failed["message"]}),
                        "{}",
                        case["name"]
                    );
                    continue;
                }
                FixedRendering::Failed(code, message) => {
                    let failed = &case["failed"];
                    assert_eq!(
                        json!({
                            "status": fixed_failure_status(&code).as_u16(),
                            "code": code, "message": message,
                        }),
                        json!({"status": failed["status"], "code": failed["code"], "message": failed["message"]}),
                        "{}",
                        case["name"]
                    );
                    continue;
                }
            };
            assert_close(&body, &case["response"]);
            let keys: Vec<_> = body.as_object().unwrap().keys().collect();
            let expected: Vec<_> = case["response"].as_object().unwrap().keys().collect();
            assert_eq!(keys, expected, "{}", case["name"]);
        }
        for case in fixture()["fixed_invalid_requests"].as_array().unwrap() {
            let labels: Vec<String> = serde_json::from_value(case["labels"].clone()).unwrap();
            let error = normalize_fixed_request(&case["request"], &labels).unwrap_err();
            assert_eq!(
                json!({"param": error.param, "code": error.code, "message": error.message}),
                json!({"param": case["param"], "code": case["code"], "message": case["message"]}),
                "{}",
                case["name"]
            );
        }
    }

    /// A fixed-question model named as the shared fixtures name it, with `labels` in order.
    fn fixture_model(labels: &[String]) -> String {
        let tokens: Vec<String> = labels
            .iter()
            .enumerate()
            .map(|(index, label)| format!("{label}: \" T{index}\""))
            .collect();
        [
            "sie_id: acme/policy-classifier",
            "hf_id: acme/policy-classifier",
            "tasks:",
            "  extract: {}",
            "profiles:",
            "  default:",
            "    adapter_path: sie_server.adapters.sglang.label_token:SGLangLabelTokenAdapter",
            "    max_batch_tokens: 8192",
            "    adapter_options:",
            "      loadtime:",
            "        prompt_template: \"{text}\"",
            &format!("        labels: {{{}}}", tokens.join(", ")),
            "",
        ]
        .join("\n")
    }

    #[tokio::test]
    async fn an_open_question_adapter_in_the_label_token_module_is_not_fixed_question() {
        let model = fixture_model(&["spam".to_string(), "ham".to_string()]).replace(
            "label_token:SGLangLabelTokenAdapter",
            "label_token:SGLangDecisionAdapter",
        );
        let gateway = TestGateway::new(&[&model]).await;
        let none = axum::http::Extensions::new();
        assert_eq!(
            systemone::fixed_question_labels(&gateway.state, "acme/policy-classifier", &none)
                .await
                .ok()
                .flatten(),
            None
        );
        // A nameless instructions-only predicate is not refused for its name.
        let body = json!({
            "model": "acme/policy-classifier",
            "input": "x",
            "questions": [{"type": "predicate", "instructions": "Is it spam?"}],
        });
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
        let error = body_json(response).await["error"].clone();
        assert_ne!(error["param"], "questions[0].name");
    }

    #[tokio::test]
    async fn a_malformed_refusal_answer_is_a_gateway_owned_fault() {
        let labels = vec!["spam".to_string(), "ham".to_string()];
        let gateway = TestGateway::new(&[&fixture_model(&labels)]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy-classifier"])
            .await;
        gateway.dispatcher.return_extract_results(vec![json!({
            "data": {"question_0": {"type": "input_error", "code": ["INVALID_INPUT"], "message": "x"}},
        })]);
        let body = json!({
            "model": "acme/policy-classifier",
            "inputs": [{"input": "a"}],
            "questions": [{"type": "predicate", "name": "spam"}],
        });
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            response.extensions().get::<GatewayOwnedFault>(),
            Some(&GatewayOwnedFault::new("malformed_result"))
        );
        assert_eq!(
            body_json(response).await["error"]["code"],
            MALFORMED_ERROR_CODE
        );
    }

    #[tokio::test]
    async fn shared_fixtures_pin_the_fixed_question_route() {
        for case in fixture()["fixed_requests"].as_array().unwrap() {
            let labels: Vec<String> = serde_json::from_value(case["labels"].clone()).unwrap();
            let model = fixture_model(&labels);
            let gateway = TestGateway::new(&[&model]).await;
            gateway
                .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy-classifier"])
                .await;
            gateway
                .dispatcher
                .return_extract_results(case["native_results"].as_array().unwrap().clone());
            let response = proxy_decisions(
                State(Arc::clone(&gateway.state)),
                request(case["request"].clone()),
            )
            .await;
            let name = case["name"].as_str().unwrap();
            let status = response.status().as_u16();
            let headers = response.headers().clone();
            let body = body_json(response).await;
            if let Some(failed) = case.get("failed") {
                assert_eq!(json!(status), failed["status"], "{name}");
                assert_eq!(body["error"]["code"], failed["code"], "{name}");
                assert_eq!(body["error"]["message"], failed["message"], "{name}");
                let retry_after = headers
                    .get("retry-after")
                    .map(|value| value.to_str().unwrap());
                assert_eq!(retry_after, failed["retry_after"].as_str(), "{name}");
                if let Some(seconds) = failed["retry_after"].as_str() {
                    let millis = seconds.parse::<u64>().unwrap() * 1000;
                    assert_eq!(
                        headers["retry-after-ms"],
                        millis.to_string().as_str(),
                        "{name}"
                    );
                    assert_eq!(
                        headers["x-sie-error-code"],
                        failed["code"].as_str().unwrap(),
                        "{name}"
                    );
                }
            } else if let Some(refused) = case.get("refused") {
                assert_eq!(status, 400, "{name}");
                for key in ["code", "message", "param"] {
                    assert_eq!(body["error"][key], refused[key], "{name} {key}");
                }
            } else {
                assert_eq!(status, 200, "{name}: {body}");
                // The fake worker reports no token units, so usage is all zero here;
                // the renderer tests pin the fixtures' counts.
                let mut expected = case["response"].clone();
                expected["usage"] = json!({
                    "input_tokens": 0,
                    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                    "output_tokens": 0,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 0,
                });
                assert_close(&body, &expected);
            }
        }
    }

    #[tokio::test]
    async fn shared_fixtures_pin_the_fixed_question_refusal_order() {
        for case in fixture()["fixed_route_refusals"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let labels: Vec<String> = serde_json::from_value(case["labels"].clone()).unwrap();
            let mut gateway = TestGateway::new(&[&fixture_model(&labels)]).await;
            {
                let state = Arc::get_mut(&mut gateway.state).unwrap();
                Arc::get_mut(&mut state.config).unwrap().max_item_text_bytes =
                    case["item_text_bytes"].as_u64().unwrap() as usize;
            }
            gateway
                .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy-classifier"])
                .await;
            let mut call = request(case["request"].clone());
            for (header, value) in case["headers"].as_object().unwrap() {
                call.headers_mut().insert(
                    HeaderName::from_bytes(header.as_bytes()).unwrap(),
                    HeaderValue::from_str(value.as_str().unwrap()).unwrap(),
                );
            }
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), call).await;
            assert_eq!(json!(response.status().as_u16()), case["status"], "{name}");
            let body = body_json(response).await;
            if let Some(results) = case.get("results") {
                assert_eq!(&body["results"], results, "{name}");
            } else {
                for (key, value) in case["error"].as_object().unwrap() {
                    assert_eq!(&body["error"][key], value, "{name} {key}");
                }
            }
            assert!(gateway.dispatcher.dispatched().is_empty(), "{name}");
        }
    }

    #[test]
    fn fixed_question_requests_are_bounded_by_their_answers() {
        let labels: Vec<String> = (0..33).map(|index| format!("label_{index}")).collect();
        let inputs = vec![json!({"input": "x"}); MAX_INPUTS];
        assert_eq!(MAX_INPUTS * 32, MAX_ANSWERS);
        let questions: Vec<Value> = labels[..32]
            .iter()
            .map(|name| json!({"type": "predicate", "name": name}))
            .collect();
        assert!(normalize_fixed_request(
            &json!({"model": "m", "inputs": inputs, "questions": questions}),
            &labels
        )
        .is_ok());
        let error =
            normalize_fixed_request(&json!({"model": "m", "inputs": inputs}), &labels).unwrap_err();
        assert_eq!(error.param.as_deref(), Some("inputs"));
    }

    #[test]
    fn fixed_question_results_that_cannot_be_delivered_are_errors() {
        let labels = vec!["spam".to_string()];
        let single = normalize_fixed_request(
            &json!({"model": "m", "input": "hi", "questions": [{"type": "predicate", "name": "spam"}]}),
            &labels,
        )
        .unwrap();
        for results in [
            json!([]),
            json!([{"data": {}}]),
            json!([{"data": {"question_0": {"type": "noul", "noul": 1.5}}}]),
            json!([{"data": {"question_0": {"type": "choice"}}}]),
            json!([{"data": {"question_0": {"type": "noul", "noul": 0.5, "version": 3}}}]),
        ] {
            assert!(response_from_fixed_extract(results.as_array().unwrap(), &single, 0).is_err());
        }
        let batch = normalize_fixed_request(
            &json!({"model": "m", "inputs": [{"input": "a"}, {"input": "b"}]}),
            &labels,
        )
        .unwrap();
        let results = json!([
            {"data": {"question_0": {"type": "noul", "noul": 0.5, "version": "a"}}},
            {"data": {"question_0": {"type": "noul", "noul": 0.5, "version": "b"}}},
        ]);
        assert!(matches!(
            response_from_fixed_extract(results.as_array().unwrap(), &batch, 0),
            Ok(FixedRendering::Failed(code, _)) if code == VERSION_CONFLICT
        ));
        let mixed = json!([
            {"data": {"question_0": {"type": "noul", "noul": 0.5, "version": "a"}}},
            {"data": {"question_0": {"type": "noul", "noul": 0.5}}},
        ]);
        assert!(matches!(
            response_from_fixed_extract(mixed.as_array().unwrap(), &batch, 0),
            Ok(FixedRendering::Failed(code, _)) if code == VERSION_CONFLICT
        ));
        let refused =
            json!([{"data": {}, "error": {"code": "INPUT_TOO_LONG", "message": "too long"}}]);
        assert!(matches!(
            response_from_fixed_extract(refused.as_array().unwrap(), &single, 0),
            Ok(FixedRendering::Refused(code, message, "input")) if code == "INPUT_TOO_LONG" && message == "too long"
        ));
    }

    #[tokio::test]
    async fn fixed_question_models_run_one_extract_of_every_input() {
        let mut gateway = TestGateway::new(&[LOCAL_DECISION_MODEL, FIXED_QUESTION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/decide", "acme/policy"])
            .await;
        gateway.add_model_alias("policy", "acme/policy");
        gateway.add_model_alias("pinned", "default:/acme/policy");
        let none = axum::http::Extensions::new();
        assert_eq!(
            systemone::fixed_question_labels(&gateway.state, "pinned", &none)
                .await
                .ok()
                .flatten()
                .map(|(target, _, _)| target),
            Some("default:/acme/policy".to_string())
        );
        assert_eq!(
            systemone::fixed_question_labels(&gateway.state, "policy", &none)
                .await
                .ok()
                .flatten()
                .map(|(target, labels, _)| (target, labels)),
            Some((
                "default:/acme/policy".to_string(),
                vec![
                    "violence".to_string(),
                    "spam".to_string(),
                    "harassment".to_string()
                ]
            ))
        );
        assert_eq!(
            systemone::fixed_question_labels(&gateway.state, "acme/decide", &none)
                .await
                .ok()
                .flatten(),
            None
        );
        assert_eq!(
            systemone::fixed_question_labels(&gateway.state, "acme/missing", &none)
                .await
                .ok()
                .flatten(),
            None
        );
        gateway.dispatcher.return_extract_data(json!({
            "question_0": {"type": "noul", "noul": 0.25, "version": "v7"},
            "question_1": {"type": "not_applicable", "version": "v7"},
            "question_2": {"type": "noul", "noul": 0.5, "version": "v7"},
        }));
        let body = json!({"model": "policy", "input": "hi", "segment": "chat"});
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            body_json(response).await,
            json!({
                "model": "policy", "version": "v7",
                "answers": [
                    {"type": "predicate", "name": "violence", "probability": 0.25},
                    {"type": "predicate", "name": "harassment", "probability": 0.5},
                ],
                "usage": {
                    "input_tokens": 0, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                    "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 0,
                },
            })
        );
        let questions = json!([{"type": "predicate", "name": "violence"}, {"type": "predicate", "name": "spam"}]);
        let body = json!({"model": "acme/policy", "inputs": [{"input": "a"}, {"input": "b", "segment": "chat"}], "questions": questions});
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        assert_eq!(body["results"].as_array().unwrap().len(), 2);
        assert_eq!(body["results"][1]["answers"][1]["type"], "not_applicable");
        let dispatched = gateway.dispatcher.dispatched();
        assert_eq!(dispatched.len(), 2);
        assert!(dispatched.iter().all(|work| work.endpoint == "extract"
            && work.model == "acme/policy"
            && work.bundle == "default"));
        let refusal = json!({"type": "input_error", "code": "INVALID_INPUT", "message": "This model needs a segment", "param": "segment"});
        gateway.dispatcher.return_extract_data(json!({
            "question_0": refusal, "question_1": refusal, "question_2": refusal,
        }));
        let body = json!({"model": "acme/policy", "input": "hi"});
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            body_json(response).await["error"],
            json!({
                "message": "This model needs a segment", "type": "invalid_request_error",
                "param": "segment", "code": "INVALID_INPUT",
            })
        );
        for (body, param) in [
            (
                json!({"model": "acme/decide", "input": "hi", "questions": [{"type": "predicate", "name": "spam"}]}),
                "questions[0].instructions",
            ),
            (
                json!({"model": "acme/decide", "input": "hi", "segment": "chat", "questions": [{"type": "predicate", "instructions": "ok"}]}),
                "segment",
            ),
            (
                json!({"model": "acme/decide", "inputs": [{"input": "hi"}], "questions": [{"type": "predicate", "instructions": "ok"}]}),
                "inputs",
            ),
            (
                json!({"model": "acme/policy", "input": "hi", "questions": [{"type": "predicate", "name": "fraud"}]}),
                "questions[0].name",
            ),
        ] {
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(body_json(response).await["error"]["param"], param);
        }
        gateway
            .dispatcher
            .fail_extract_items("inference_error", "engine connection reset");
        let body = json!({"model": "acme/policy", "inputs": [{"input": "a"}, {"input": "b"}]});
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            body_json(response).await["error"]["code"],
            "inference_error"
        );
        gateway.install_policy(Arc::new(RequireCaller));
        assert_eq!(
            systemone::fixed_question_labels(&gateway.state, "acme/policy", &none)
                .await
                .ok()
                .flatten(),
            None
        );
        assert_eq!(gateway.dispatcher.dispatched().len(), 4);
    }

    #[test]
    fn a_single_input_is_sized_by_the_native_byte_limit_not_by_characters() {
        let labels = vec!["spam".to_string()];
        let body = json!({"model": "m", "input": "a".repeat(MAX_FIELD_CHARS + 1)});
        assert!(normalize_fixed_request(&body, &labels).is_ok());
        let body = json!({"model": "m", "input": 7});
        assert_eq!(
            normalize_fixed_request(&body, &labels)
                .unwrap_err()
                .param
                .as_deref(),
            Some("input")
        );
    }

    #[test]
    fn a_malformed_refusal_answer_fails_before_versions_are_compared() {
        let labels = vec!["spam".to_string()];
        let batch = normalize_fixed_request(
            &json!({"model": "m", "inputs": [{"input": "a"}, {"input": "b"}, {"input": "c"}]}),
            &labels,
        )
        .unwrap();
        let results = json!([
            {"data": {"question_0": {"type": "noul", "noul": 0.5, "version": "v7"}}},
            {"data": {"question_0": {"type": "noul", "noul": 0.5, "version": "v8"}}},
            {"data": {"question_0": {"type": "input_error", "version": "v8"}}},
        ]);
        assert!(matches!(
            response_from_fixed_extract(results.as_array().unwrap(), &batch, 0),
            Ok(FixedRendering::Malformed(_))
        ));
    }

    #[test]
    fn a_worker_error_without_a_code_or_message_is_a_server_fault() {
        let labels = vec!["spam".to_string()];
        let single =
            normalize_fixed_request(&json!({"model": "m", "input": "a"}), &labels).unwrap();
        let results = json!([{"data": {}, "error": {}}]);
        assert!(matches!(
            response_from_fixed_extract(results.as_array().unwrap(), &single, 0),
            Ok(FixedRendering::Failed(code, message))
                if code == MALFORMED_ERROR_CODE && message == ITEM_FAILED_MESSAGE
        ));
    }

    #[tokio::test]
    async fn a_profile_variant_reads_its_labels_from_its_effective_profile() {
        let model = format!(
            "{FIXED_QUESTION_MODEL}  alternate:\n    extends: default\n    max_batch_tokens: 4096\n"
        );
        let gateway = TestGateway::new(&[&model]).await;
        let none = axum::http::Extensions::new();
        let (_, labels, _) =
            systemone::fixed_question_labels(&gateway.state, "acme/policy:alternate", &none)
                .await
                .ok()
                .flatten()
                .unwrap();
        assert_eq!(labels, vec!["violence", "spam", "harassment"]);
    }

    #[tokio::test]
    async fn a_batch_input_over_the_text_limit_is_its_own_error() {
        let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        gateway.dispatcher.return_extract_data(json!({
            "question_0": {"type": "noul", "noul": 0.25},
        }));
        let body = json!({
            "model": "acme/policy",
            "inputs": [{"input": "\u{20ac}".repeat(MAX_FIELD_CHARS + 1)}, {"input": "hi"}],
            "questions": [{"type": "predicate", "name": "spam"}],
        });
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let results = body_json(response).await["results"].clone();
        assert_eq!(results[0]["error"]["code"], "INPUT_TOO_LONG");
        assert_eq!(
            results[1],
            json!({"answers": [{"type": "predicate", "name": "spam", "probability": 0.25}]})
        );
        assert_eq!(gateway.dispatcher.dispatched().len(), 1);
        // A bad X-SIE-Remote gets the same refusal whether or not any input dispatches.
        let mut refusals = Vec::new();
        for input in ["hi".to_string(), "\u{20ac}".repeat(MAX_FIELD_CHARS + 1)] {
            let mut call = request(json!({
                "model": "acme/policy",
                "inputs": [{"input": input}],
                "questions": [{"type": "predicate", "name": "spam"}],
            }));
            for value in ["forbid", "forbid"] {
                call.headers_mut()
                    .append("x-sie-remote", HeaderValue::from_static(value));
            }
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), call).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            refusals.push(body_json(response).await["error"].clone());
        }
        assert_eq!(refusals[0], refusals[1]);
        assert_eq!(gateway.dispatcher.dispatched().len(), 1);
        // A single input over the limit refuses the request, naming the input.
        let single = json!({
            "model": "acme/policy",
            "input": "\u{20ac}".repeat(MAX_FIELD_CHARS + 1),
            "questions": [{"type": "predicate", "name": "spam"}],
        });
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(single)).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error = body_json(response).await["error"].clone();
        assert_eq!(
            (error["param"].clone(), error["code"].clone()),
            (json!("input"), json!("INPUT_TOO_LONG"))
        );
        assert_eq!(gateway.dispatcher.dispatched().len(), 1);
        assert!(oversize_error(&json!({"text": "hi"}), 2).is_none());
        assert_eq!(
            oversize_error(&json!({"text": "hi", "metadata": {"segment": "chat"}}), 3).unwrap()
                ["error"]["message"],
            "Field 'input' must hold at most 3 bytes of UTF-8 text and metadata"
        );
    }

    #[tokio::test]
    async fn conflicting_routing_headers_are_refused_whether_or_not_inputs_dispatch() {
        let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        gateway.dispatcher.return_extract_data(json!({
            "question_0": {"type": "noul", "noul": 0.25},
        }));
        let mut refusals = Vec::new();
        for input in ["hi".to_string(), "\u{20ac}".repeat(MAX_FIELD_CHARS + 1)] {
            let mut call = request(json!({
                "model": "acme/policy",
                "inputs": [{"input": input}],
                "questions": [{"type": "predicate", "name": "spam"}],
            }));
            call.headers_mut()
                .insert("x-sie-machine-profile", HeaderValue::from_static("blue/l4"));
            call.headers_mut()
                .insert("x-sie-pool", HeaderValue::from_static("green"));
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), call).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            refusals.push(body_json(response).await["error"].clone());
        }
        assert_eq!(refusals[0], refusals[1]);
        assert!(refusals[0]["message"]
            .as_str()
            .is_some_and(|message| message.contains("conflicts")));
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn an_undeclared_lora_is_refused_whether_or_not_inputs_dispatch() {
        let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        let mut refusals = Vec::new();
        for input in ["hi".to_string(), "\u{20ac}".repeat(MAX_FIELD_CHARS + 1)] {
            let body = json!({
                "model": "acme/policy",
                "inputs": [{"input": input}],
                "questions": [{"type": "predicate", "name": "spam"}],
                "lora_adapter": "org/undeclared",
            });
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            refusals.push(body_json(response).await["error"].clone());
        }
        assert_eq!(refusals[0], refusals[1]);
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    const IN_PROCESS_LABEL_TOKEN_MODEL: &str = "\
sie_id: acme/policy
hf_id: acme/policy
tasks:
  extract: {}
profiles:
  default:
    adapter_path: sie_server.adapters.decision.qwen_label_token:QwenLabelTokenAdapter
    max_batch_tokens: 8192
    adapter_options:
      loadtime:
        prompt_template: \"Message: {text}\\nLabel:\"
        labels: {c0: 101, c1: 102}
        linear: fp8_triton
        lora_paths: {policy-v7: acme/policy-v7, policy-v8: acme/policy-v8}
";

    #[tokio::test]
    async fn a_label_token_model_with_lora_versions_answers_with_the_version_of_the_selected_one() {
        let gateway = TestGateway::new(&[IN_PROCESS_LABEL_TOKEN_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        let answers = |version: &str| {
            json!({"data": {
                "question_0": {"type": "noul", "noul": 0.25, "version": version},
                "question_1": {"type": "not_applicable", "version": version},
            }})
        };
        let body = json!({
            "model": "acme/policy",
            "inputs": [{"input": "a", "segment": "chat"}, {"input": "b", "segment": "chat"}],
            "lora_adapter": "policy-v7",
        });
        gateway
            .dispatcher
            .return_extract_results(vec![answers("v7"), answers("v7")]);
        let response =
            proxy_decisions(State(Arc::clone(&gateway.state)), request(body.clone())).await;
        let status = response.status();
        let answered = body_json(response).await;
        assert_eq!(status, StatusCode::OK, "{answered}");
        assert_eq!(answered["version"], "v7");
        let only = json!({"answers": [{"type": "predicate", "name": "c0", "probability": 0.25}]});
        assert_eq!(answered["results"], json!([only, only]));
        let (items, options) = gateway.dispatcher.work().remove(0);
        let segments: Vec<_> = items
            .iter()
            .map(|item| item["metadata"]["segment"].as_str())
            .collect();
        assert_eq!(segments, [Some("chat"), Some("chat")]);
        assert_eq!(
            options,
            Some(json!({"lora_adapter": "policy-v7", "overflow_policy": "error"}))
        );
        // A worker whose slot holds another version answers one of the inputs.
        gateway
            .dispatcher
            .return_extract_results(vec![answers("v7"), answers("v8")]);
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body_json(response).await["error"]["code"], VERSION_CONFLICT);
    }

    #[tokio::test]
    async fn an_input_the_worker_refuses_as_a_failed_item_answers_in_its_slot() {
        let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        gateway.dispatcher.return_extract_data(json!({
            "question_0": {"type": "noul", "noul": 0.25},
        }));
        gateway
            .dispatcher
            .fail_extract_item(0, "INPUT_TOO_LONG", "the input is too long");
        let body = json!({
            "model": "acme/policy",
            "inputs": [{"input": "a"}, {"input": "b"}],
            "questions": [{"type": "predicate", "name": "spam"}],
        });
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let results = body_json(response).await["results"].clone();
        assert_eq!(
            results[0],
            json!({"error": {"message": "the input is too long", "code": "INPUT_TOO_LONG"}})
        );
        assert_eq!(results[1]["answers"][0]["probability"], 0.25);
        let single = json!({
            "model": "acme/policy",
            "input": "a",
            "questions": [{"type": "predicate", "name": "spam"}],
        });
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(single)).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error = body_json(response).await["error"].clone();
        assert_eq!(
            (error["param"].clone(), error["code"].clone()),
            (json!("input"), json!("INPUT_TOO_LONG"))
        );
    }

    #[tokio::test]
    async fn transport_and_payload_failures_answer_in_their_slots() {
        for (first, second, status, code) in [
            (
                "inference_error",
                "transport_failure",
                StatusCode::INTERNAL_SERVER_ERROR,
                "inference_error",
            ),
            (
                "cancelled",
                "PAYLOAD_TOO_LARGE",
                StatusCode::REQUEST_TIMEOUT,
                "cancelled",
            ),
            (
                "transport_failure",
                "QUEUE_FULL",
                StatusCode::SERVICE_UNAVAILABLE,
                "transport_failure",
            ),
        ] {
            let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
            gateway
                .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
                .await;
            gateway.dispatcher.fail_extract_item(0, first, "first");
            gateway.dispatcher.fail_extract_item(1, second, "second");
            let body = json!({
                "model": "acme/policy",
                "inputs": [{"input": "a"}, {"input": "b"}],
                "questions": [{"type": "predicate", "name": "spam"}],
            });
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
            assert_eq!(response.status(), status, "{first} {second}");
            let retryable = status == StatusCode::SERVICE_UNAVAILABLE;
            for name in ["retry-after", "retry-after-ms", "x-sie-error-code"] {
                assert_eq!(response.headers().contains_key(name), retryable, "{name}");
            }
            assert_eq!(
                body_json(response).await["error"],
                json!({"message": "first", "type": "server_error", "param": null, "code": code})
            );
        }
    }

    #[tokio::test]
    async fn a_request_the_worker_refused_as_a_whole_names_no_input() {
        for inputs in [
            json!({"inputs": [{"input": "a"}, {"input": "b"}]}),
            json!({"input": "a"}),
        ] {
            let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
            gateway
                .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
                .await;
            gateway
                .dispatcher
                .fail_extract_items("invalid_request", "LoRA 'tone' failed to load");
            let mut body = json!({
                "model": "acme/policy",
                "questions": [{"type": "predicate", "name": "spam"}],
            });
            let fields = body.as_object_mut().unwrap();
            fields.extend(inputs.as_object().unwrap().clone());
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(!response.headers().contains_key("retry-after"));
            assert_eq!(
                body_json(response).await["error"],
                json!({
                    "message": "LoRA 'tone' failed to load", "type": "invalid_request_error",
                    "param": null, "code": "invalid_request",
                })
            );
        }
    }

    #[tokio::test]
    async fn a_pool_other_than_the_models_is_refused_whether_or_not_inputs_dispatch() {
        let model = format!("pool: customer-a\n{FIXED_QUESTION_MODEL}");
        let gateway = TestGateway::new(&[&model]).await;
        let mut refusals = Vec::new();
        for input in ["hi".to_string(), "\u{20ac}".repeat(MAX_FIELD_CHARS + 1)] {
            let mut call = request(json!({
                "model": "acme/policy",
                "inputs": [{"input": input}],
                "questions": [{"type": "predicate", "name": "spam"}],
            }));
            call.headers_mut()
                .insert("x-sie-pool", HeaderValue::from_static("customer-b"));
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), call).await;
            refusals.push((response.status(), body_json(response).await));
        }
        assert_eq!(
            refusals[0].0,
            StatusCode::BAD_REQUEST,
            "{:?}",
            refusals[0].1
        );
        assert_eq!(refusals[0], refusals[1]);
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn an_undecodable_result_is_a_gateway_owned_fault() {
        let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        gateway.dispatcher.corrupt_extract_item(0);
        gateway
            .dispatcher
            .fail_extract_item(1, "QUEUE_FULL", "the queue is full");
        let body = json!({
            "model": "acme/policy",
            "inputs": [{"input": "a"}, {"input": "b"}],
            "questions": [{"type": "predicate", "name": "spam"}],
        });
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            response.extensions().get::<GatewayOwnedFault>(),
            Some(&GatewayOwnedFault::new("decode_result"))
        );
        assert_eq!(
            body_json(response).await["error"]["code"],
            RESULT_DECODE_FAILED
        );
    }

    #[tokio::test]
    async fn an_unknown_engine_is_refused_whether_or_not_inputs_dispatch() {
        let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        let mut refusals = Vec::new();
        for input in ["hi".to_string(), "\u{20ac}".repeat(MAX_FIELD_CHARS + 1)] {
            let mut call = request(json!({
                "model": "acme/policy",
                "inputs": [{"input": input}],
                "questions": [{"type": "predicate", "name": "spam"}],
            }));
            call.headers_mut()
                .insert("x-sie-engine", HeaderValue::from_static("no-such-engine"));
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), call).await;
            refusals.push((response.status(), body_json(response).await));
        }
        assert_eq!(
            refusals[0].0,
            StatusCode::BAD_REQUEST,
            "{:?}",
            refusals[0].1
        );
        assert_eq!(refusals[0], refusals[1]);
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn an_engine_no_bundle_provides_is_refused_whether_or_not_inputs_dispatch() {
        let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        let mut refusals = Vec::new();
        for input in ["hi".to_string(), "\u{20ac}".repeat(MAX_FIELD_CHARS + 1)] {
            let mut call = request(json!({
                "model": "acme/policy",
                "inputs": [{"input": input}],
                "questions": [{"type": "predicate", "name": "spam"}],
            }));
            call.headers_mut()
                .insert("x-sie-engine", HeaderValue::from_static("candle"));
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), call).await;
            refusals.push((response.status(), body_json(response).await));
        }
        assert_ne!(refusals[0].0, StatusCode::OK, "{:?}", refusals[0].1);
        assert_eq!(refusals[0], refusals[1]);
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn an_unknown_pool_is_refused_whether_or_not_inputs_dispatch() {
        let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        let mut refusals = Vec::new();
        for input in ["hi".to_string(), "\u{20ac}".repeat(MAX_FIELD_CHARS + 1)] {
            let mut call = request(json!({
                "model": "acme/policy",
                "inputs": [{"input": input}],
                "questions": [{"type": "predicate", "name": "spam"}],
            }));
            call.headers_mut()
                .insert("x-sie-pool", HeaderValue::from_static("no-such-pool"));
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), call).await;
            refusals.push((response.status(), body_json(response).await));
        }
        assert_ne!(refusals[0].0, StatusCode::OK, "{:?}", refusals[0].1);
        assert_eq!(refusals[0], refusals[1]);
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn an_unconfigured_machine_profile_is_refused_whether_or_not_inputs_dispatch() {
        let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        let mut refusals = Vec::new();
        for input in ["hi".to_string(), "\u{20ac}".repeat(MAX_FIELD_CHARS + 1)] {
            let mut call = request(json!({
                "model": "acme/policy",
                "inputs": [{"input": input}],
                "questions": [{"type": "predicate", "name": "spam"}],
            }));
            call.headers_mut().insert(
                "x-sie-machine-profile",
                HeaderValue::from_static("unconfigured-gpu"),
            );
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), call).await;
            refusals.push((response.status(), body_json(response).await));
        }
        assert_eq!(refusals[0].0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(refusals[0], refusals[1]);
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn a_retryable_failure_of_one_batch_input_fails_the_request_with_its_retry() {
        let gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        gateway.dispatcher.return_extract_data(json!({
            "question_0": {"type": "noul", "noul": 0.25},
        }));
        gateway.dispatcher.fail_extract_item(
            1,
            "RESOURCE_EXHAUSTED",
            "the worker is out of memory",
        );
        let body = json!({
            "model": "acme/policy",
            "inputs": [{"input": "a"}, {"input": "b"}],
            "questions": [{"type": "predicate", "name": "spam"}],
        });
        let response =
            proxy_decisions(State(Arc::clone(&gateway.state)), request(body.clone())).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(response.headers().contains_key(header::RETRY_AFTER));
        gateway
            .dispatcher
            .fail_extract_item(2, "QUEUE_FULL", "the queue is full");
        let mut mixed = body;
        mixed["inputs"] = json!([{"input": "a"}, {"input": "b"}, {"input": "c"}]);
        let response =
            proxy_decisions(State(Arc::clone(&gateway.state)), request(mixed.clone())).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(response.headers().contains_key(header::RETRY_AFTER));
        assert_eq!(
            body_json(response).await["error"]["code"],
            "RESOURCE_EXHAUSTED"
        );
        // A terminal failure outranks the retryable ones before it.
        gateway
            .dispatcher
            .fail_extract_item(3, "inference_error", "engine connection reset");
        mixed["inputs"] = json!([{"input": "a"}, {"input": "b"}, {"input": "c"}, {"input": "d"}]);
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(mixed)).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(!response.headers().contains_key(header::RETRY_AFTER));
        assert_eq!(
            body_json(response).await["error"]["code"],
            "inference_error"
        );
    }

    #[derive(Clone)]
    struct Caller;

    struct RequireCaller;
    impl ModelAccessPolicy for RequireCaller {
        fn visible(&self, _: &str, ext: &axum::http::Extensions) -> bool {
            ext.get::<Caller>().is_some()
        }
    }

    /// Shows every model and refuses to serve any to a caller without [`Caller`].
    struct RefuseServing;
    impl ModelAccessPolicy for RefuseServing {
        fn visible(&self, _: &str, _: &axum::http::Extensions) -> bool {
            true
        }
        fn serving_refusal(&self, _: &str, ext: &axum::http::Extensions) -> Option<Response> {
            ext.get::<Caller>()
                .is_none()
                .then(|| StatusCode::PAYMENT_REQUIRED.into_response())
        }
    }

    #[tokio::test]
    async fn a_batch_for_a_fixed_question_model_the_policy_refuses_gets_that_refusal() {
        let mut gateway = TestGateway::new(&[FIXED_QUESTION_MODEL]).await;
        let body = json!({"model": "acme/policy", "inputs": [{"input": "a"}]});
        gateway.install_policy(Arc::new(RefuseServing));
        let response =
            proxy_decisions(State(Arc::clone(&gateway.state)), request(body.clone())).await;
        assert_eq!(response.status(), StatusCode::PAYMENT_REQUIRED);
        gateway.install_policy(Arc::new(RequireCaller));
        let hidden = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
        let mut absent = json!({"model": "acme/missing", "inputs": [{"input": "a"}]});
        let absent =
            proxy_decisions(State(Arc::clone(&gateway.state)), request(absent.take())).await;
        assert_eq!(hidden.status(), absent.status());
        assert_eq!(body_json(hidden).await, body_json(absent).await);
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn configured_aliases_preserve_caller_spelling_and_dispatch_identity() {
        for model in ["decision", "DECISION", "profiled", "bundled"] {
            let model_yaml = format!(
                "{LOCAL_DECISION_MODEL}  alternate:\n    adapter_path: sie_server.adapters.gliner2.decide:GLiNER2DecideAdapter\n    max_batch_tokens: 8192\n"
            );
            let mut gateway = TestGateway::new(&[&model_yaml]).await;
            gateway.add_model_alias("decision", "acme/decide");
            gateway.add_model_alias("profiled", "acme/decide:alternate");
            gateway.add_model_alias("bundled", "default:/acme/decide");
            gateway
                .add_verified_worker(
                    "local-1",
                    LOCAL_LANE,
                    &["acme/decide", "acme/decide:alternate"],
                )
                .await;
            gateway.dispatcher.return_extract_data(json!({
                "question_0":{"type":"noul", "noul":0.9}
            }));
            let mut body = predicate_request();
            body["model"] = json!(model);
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
            let status = response.status();
            let body = body_json(response).await;
            assert_eq!(status, StatusCode::OK, "{model}: {body}");
            assert_eq!(body["model"], model);
            assert_eq!(body["answers"][0]["probability"], 0.9);
            let dispatched = gateway.dispatcher.dispatched();
            assert_eq!(dispatched.len(), 1);
            assert_eq!(
                dispatched[0].model,
                if model == "profiled" {
                    "acme/decide:alternate"
                } else {
                    "acme/decide"
                }
            );
            assert_eq!(dispatched[0].endpoint, "extract");
        }
    }

    #[tokio::test]
    async fn hidden_and_absent_aliases_have_identical_not_found_responses() {
        for populated in [false, true] {
            let hidden_models = if populated {
                vec![LOCAL_DECISION_MODEL]
            } else {
                vec![]
            };
            let absent_models = if populated {
                vec![LOCAL_ENCODE_MODEL]
            } else {
                vec![]
            };
            let mut hidden = TestGateway::new(&hidden_models).await;
            let mut absent = TestGateway::new(&absent_models).await;
            hidden.add_model_alias("decision", "acme/decide");
            absent.add_model_alias("decision", "acme/decide");
            hidden.install_policy(Arc::new(RequireCaller));
            for model in ["decision", "DECISION"] {
                let mut payload = predicate_request();
                payload["model"] = json!(model);
                let denied =
                    proxy_decisions(State(Arc::clone(&hidden.state)), request(payload.clone()))
                        .await;
                let missing =
                    proxy_decisions(State(Arc::clone(&absent.state)), request(payload)).await;
                assert_eq!(denied.status(), StatusCode::NOT_FOUND);
                assert_eq!(missing.status(), StatusCode::NOT_FOUND);
                let denied = body_json(denied).await;
                assert_eq!(denied["error"]["code"], "MODEL_NOT_FOUND");
                assert_eq!(denied, body_json(missing).await);
                assert!(!denied.to_string().contains("acme/"));
            }
            assert!(hidden.dispatcher.dispatched().is_empty());
            assert!(absent.dispatcher.dispatched().is_empty());
        }
    }

    #[tokio::test]
    async fn alias_visibility_precedes_decision_capability_checks() {
        let mut gateway = TestGateway::new(&[LOCAL_DECISION_MODEL, LOCAL_ENCODE_MODEL]).await;
        gateway.add_model_alias("decision", "acme/decide");
        gateway.add_model_alias("encode", "acme/local");
        gateway.install_policy(Arc::new(RequireCaller));
        for model in ["decision", "encode"] {
            let mut body = predicate_request();
            body["model"] = json!(model);
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
            assert_eq!(response.status(), StatusCode::NOT_FOUND);
            let body = body_json(response).await;
            assert!(body.get("error").is_some());
            assert!(!body.to_string().contains("acme/"));
        }
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn authenticated_extensions_reach_the_native_model_policy() {
        let mut gateway = TestGateway::new(&[LOCAL_DECISION_MODEL]).await;
        gateway.install_policy(Arc::new(RequireCaller));
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/decide"])
            .await;
        gateway
            .dispatcher
            .return_extract_data(json!({"question_0": {"type": "noul", "noul": 0.5}}));
        let mut allowed = request(predicate_request());
        allowed.extensions_mut().insert(Caller);
        // The wrapper must replace incompatible framing/negotiation headers.
        allowed
            .headers_mut()
            .insert(header::CONTENT_LENGTH, HeaderValue::from_static("1"));
        allowed.headers_mut().insert(
            header::ACCEPT,
            HeaderValue::from_static("application/msgpack"),
        );
        let response = proxy_decisions(State(Arc::clone(&gateway.state)), allowed).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(response.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("application/json"));
        let denied = proxy_decisions(
            State(Arc::clone(&gateway.state)),
            request(predicate_request()),
        )
        .await;
        assert_eq!(denied.status(), StatusCode::NOT_FOUND);
        assert!(body_json(denied).await.get("error").is_some());
        assert_eq!(gateway.dispatcher.dispatched().len(), 1);
    }

    #[tokio::test]
    async fn caller_errors_do_not_dispatch_work() {
        let gateway = TestGateway::new(&[LOCAL_DECISION_MODEL, LOCAL_ENCODE_MODEL]).await;
        for (body, status) in [
            (
                json!({"model": "acme/decide", "input": "hi", "questions": []}),
                StatusCode::BAD_REQUEST,
            ),
            (
                json!({"model": "acme/local", "input": "hi", "questions": [{"type": "predicate", "instructions": "ok"}]}),
                StatusCode::BAD_REQUEST,
            ),
            (
                json!({"model": "acme/missing", "input": "hi", "questions": [{"type": "predicate", "instructions": "ok"}]}),
                StatusCode::NOT_FOUND,
            ),
        ] {
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), request(body)).await;
            assert_eq!(response.status(), status);
            let body = body_json(response).await;
            assert!(body.get("error").is_some());
            assert!(body.get("detail").is_none());
        }
        for (body, status) in [
            (Body::from("{"), StatusCode::BAD_REQUEST),
            (
                Body::from(vec![b'x'; MAX_BODY_BYTES + 1]),
                StatusCode::PAYLOAD_TOO_LARGE,
            ),
        ] {
            let req = Request::builder()
                .method(Method::POST)
                .uri("/v1/decisions")
                .body(body)
                .unwrap();
            let response = proxy_decisions(State(Arc::clone(&gateway.state)), req).await;
            assert_eq!(response.status(), status);
            assert!(body_json(response).await.get("error").is_some());
        }
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn retry_headers_and_existing_gateway_faults_survive_translation() {
        let mut inner = GatewayOwnedFault::new("upstream").mark(
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"detail": {"code": "MODEL_LOADING", "message": "loading"}})),
            )
                .into_response(),
        );
        inner
            .headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("270"));
        inner.headers_mut().insert(
            HeaderName::from_static("x-sie-request-id"),
            HeaderValue::from_static("r1"),
        );
        inner
            .headers_mut()
            .insert(header::SET_COOKIE, HeaderValue::from_static("private=true"));
        let response = translate_response(inner, &[]).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.headers()[header::RETRY_AFTER], "60");
        assert_eq!(response.headers()["retry-after-ms"], "60000");
        assert_eq!(response.headers()["x-sie-request-id"], "r1");
        assert!(!response.headers().contains_key(header::SET_COOKIE));
        assert_eq!(
            response.extensions().get::<GatewayOwnedFault>(),
            Some(&GatewayOwnedFault::new("upstream"))
        );
        assert_eq!(body_json(response).await["error"]["code"], "MODEL_LOADING");
    }

    #[tokio::test]
    async fn native_validation_errors_use_the_public_input_parameter() {
        let inner = (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"detail": [{
                "loc": ["body", "state"], "msg": "does not fit", "code": "INPUT_TOO_LONG"
            }]})),
        )
            .into_response();
        let response = translate_response(inner, &[]).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = body_json(response).await;
        assert_eq!(body["error"]["param"], "input");
        assert_eq!(body["error"]["code"], "INPUT_TOO_LONG");
    }

    #[tokio::test]
    async fn invalid_or_oversized_success_bodies_are_gateway_owned_faults() {
        for (body, stage) in [
            (Body::from("not JSON"), "decode_decisions_response"),
            (Body::from("{}"), "format_decisions"),
            (
                Body::from(vec![b'x'; (16 << 20) + 1]),
                "read_decisions_response",
            ),
            // Over the bound, without a length.
            (
                Body::from_stream(futures_util::stream::iter(
                    (0..17).map(|_| Ok::<_, std::io::Error>(vec![b' '; 1 << 20])),
                )),
                "read_decisions_response",
            ),
            (
                Body::from_stream(futures_util::stream::iter([
                    Ok(b"{".to_vec()),
                    Err(std::io::Error::other("reset")),
                ])),
                "read_decisions_response",
            ),
        ] {
            let response = translate_response(Response::new(body), &[]).await;
            assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
            assert_eq!(
                response.extensions().get::<GatewayOwnedFault>(),
                Some(&GatewayOwnedFault::new(stage))
            );
            assert_eq!(body_json(response).await["error"]["code"], "INTERNAL_ERROR");
        }
    }

    #[tokio::test]
    async fn both_translation_layers_mark_undelivered_model_results() {
        for (data, stage) in [
            (json!({}), "format_systemone"),
            (
                json!({"question_0": {"type": "noul", "noul": 2.0}}),
                "format_decisions",
            ),
        ] {
            let gateway = TestGateway::new(&[LOCAL_DECISION_MODEL]).await;
            gateway
                .add_verified_worker("local-1", LOCAL_LANE, &["acme/decide"])
                .await;
            gateway.dispatcher.return_extract_data(data);
            let response = proxy_decisions(
                State(Arc::clone(&gateway.state)),
                request(predicate_request()),
            )
            .await;
            assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
            assert_eq!(
                response.extensions().get::<GatewayOwnedFault>(),
                Some(&GatewayOwnedFault::new(stage))
            );
            assert_eq!(body_json(response).await["error"]["code"], "INTERNAL_ERROR");
        }
    }

    #[tokio::test]
    async fn the_inner_request_carries_only_allowlisted_headers() {
        use crate::handlers::test_support::{
            add_reentry_headers, assert_inner_request_headers, with_inner_requests,
        };
        let gateway = TestGateway::new(&[LOCAL_DECISION_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/decide"])
            .await;
        gateway
            .dispatcher
            .return_extract_data(json!({"question_0": {"type": "noul", "noul": 0.5}}));
        let mut call = request(predicate_request());
        add_reentry_headers(call.headers_mut());
        let (response, inner) =
            with_inner_requests(proxy_decisions(State(Arc::clone(&gateway.state)), call)).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_inner_request_headers(&inner);
    }
}

#[cfg(test)]
mod echo_tests;

#[cfg(test)]
mod sealed_tests;
