//! OpenAI-compatible moderations over the native `extract` primitive. What a
//! guard model is, and what `flagged`, `categories` and `category_scores` mean,
//! is decided in `docs/architecture-guide.md`, section 2.1.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::extract::{Request, State};
use axum::http::{header, Extensions, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};
use tracing::warn;

use crate::http_error::{
    code as err_code, embeddings_error, json_openai_error, openai_code as oai_code,
    openai_type as oai_type, GatewayOwnedFault,
};
use crate::observability::metrics::AdmissionOutcomeSlot;
use crate::queue::publisher::MAX_QUEUE_REQUEST_ITEMS;
use crate::server::AppState;
use crate::types::model::ModelEntry;

use super::proxy::{
    buffer_compat_response_body, check_sdk_version, compat_request_body_limit,
    compatibility_model_uri, failed_input, failed_input_response,
    is_openai_compat_forwarded_header, is_openai_compat_inner_request_header,
    is_valid_compat_model_id, proxy_request, request_body_error, resolve_model_and_bundle,
    translate_inner_compat_error, CompatResponseBody, CompatibilityRoute,
};

/// The labels a guard model chooses between.
struct GuardLabels {
    both: [String; 2],
    /// The one of `both` that means the text violates the model's policy.
    positive: String,
}

/// The adapter classes whose options [`guard_labels`] reads: the GLiNER2
/// adapter, which defines `positive_label`, and its classification seam. Its
/// entity-only LoRA subclass is left out: it refuses classification options.
/// Another adapter can accept the same options and score each label on its
/// own, so one label's score would not fix the other's.
const GUARD_ADAPTERS: [&str; 2] = [
    "sie_server.adapters.gliner2.adapter:GLiNER2Adapter",
    "sie_server.adapters.gliner2.classification:GLiNER2ClassificationAdapter",
];

/// `value` without the surrounding whitespace that Python's `str.strip`
/// removes, as the adapter strips labels: Unicode white space and the
/// separators U+001C to U+001F.
fn strip(value: &str) -> &str {
    value.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// The labels of `entry` when its one answer fixes the score of both, read from
/// the profile a request to this route runs on, `extends` applied.
///
/// Only a single-label classification over two labels qualifies: its scores sum
/// to one. The GLiNER2 adapter, which defines `positive_label`, relies on the
/// same rule to classify a text longer than one window.
fn guard_labels(entry: &ModelEntry) -> Option<GuardLabels> {
    // A profile variant (`model:profile`) keeps its profile under `default`.
    let profile = entry
        .profile_configs
        .get("default")
        .or_else(|| entry.profile_configs.get(&entry.canonical_profile))?;
    if !GUARD_ADAPTERS.contains(&profile.adapter_path.as_deref()?) {
        return None;
    }
    let options = profile.adapter_options.as_ref()?;
    let loadtime = options.get("loadtime");
    // As in the adapter, a runtime option overrides a load-time one.
    let option = |name: &str| {
        let runtime = options.get("runtime").and_then(|runtime| runtime.get(name));
        runtime.or_else(|| loadtime?.get(name))
    };
    // The adapter refuses every request whose task is blank.
    if strip(option("classification_task")?.as_str()?).is_empty() {
        return None;
    }
    // The adapter refuses every request whose `multi_label` is not a boolean.
    if !matches!(option("multi_label"), None | Some(Value::Bool(false))) {
        return None;
    }
    // The adapter drops a label scored below its threshold, 0.5 when unset. The
    // more probable of two labels can score 0.5, so a higher threshold can leave
    // a text with no label.
    let threshold = option("threshold").map_or(Some(0.5), Value::as_f64);
    threshold.filter(|threshold| (0.0..=0.5).contains(threshold))?;
    // The adapter strips the labels it compares and returns.
    let positive = strip(option("positive_label")?.as_str()?);
    // The adapter reads its default labels only when it loads.
    let [first, second] = loadtime?.get("default_labels")?.as_array()?.as_slice() else {
        return None;
    };
    let both = [strip(first.as_str()?), strip(second.as_str()?)];
    let distinct = !both.contains(&"") && both[0] != both[1];
    (distinct && both.contains(&positive)).then(|| GuardLabels {
        both: both.map(str::to_string),
        positive: positive.to_string(),
    })
}

/// The models this route serves to the caller in `ext`, in name order.
fn served_models(state: &AppState, ext: &Extensions) -> Vec<String> {
    // Asking about models the caller did not name must not record a refusal.
    let mut ext = ext.clone();
    ext.remove::<AdmissionOutcomeSlot>();
    let mut models = state.model_registry.list_models();
    models.retain(|model| {
        !model.contains(':')
            && state
                .model_registry
                .get_model_info(model)
                .is_some_and(|entry| guard_labels(&entry).is_some())
            && state.model_registry.resolve_bundle(model, None).is_ok()
            && state.model_access_policy.as_ref().is_none_or(|policy| {
                policy.visible(model, &ext) && policy.serving_refusal(model, &ext).is_none()
            })
    });
    models
}

/// The most characters of an unknown field's name that a refusal repeats.
const MAX_FIELD_ECHO: usize = 64;
/// The most characters of the caller's model string that a refusal repeats.
const MAX_MODEL_ECHO: usize = 64;

fn refuse(param: Option<&str>, code: &'static str, message: impl Into<String>) -> Response {
    let body = json_openai_error(message, oai_type::INVALID_REQUEST, param, code);
    (StatusCode::BAD_REQUEST, Json(body)).into_response()
}

/// The request field that holds input `index`: `input` for a single string,
/// `input[index]` for an array.
fn input_param(listed: bool, index: usize) -> String {
    if listed {
        format!("input[{index}]")
    } else {
        "input".to_string()
    }
}

/// A moderations request: its model, its texts, and whether `input` was an array.
type ModerationRequest = (String, Vec<String>, bool);

/// The model and texts of a moderations request, or why it is refused.
#[allow(clippy::result_large_err)]
fn parse_request(body: &[u8]) -> Result<ModerationRequest, Response> {
    let invalid = |param, message: &str| refuse(param, oai_code::INVALID_REQUEST, message);
    let mut fields = match serde_json::from_slice(body) {
        Ok(Value::Object(fields)) => fields,
        Ok(_) => return Err(invalid(None, "the request body must be a JSON object")),
        Err(error) => return Err(invalid(None, &format!("invalid JSON: {error}"))),
    };
    let model = match fields.remove("model") {
        Some(Value::String(model)) if is_valid_compat_model_id(&model) => model,
        _ => return Err(invalid(Some("model"), "'model' must be a model id")),
    };
    let input = fields.remove("input").unwrap_or(Value::Null);
    if let Some(field) = fields.keys().next() {
        // The refusal repeats the name twice, and the caller chose its length.
        let field: String = field.chars().take(MAX_FIELD_ECHO).collect();
        let message = format!("field '{field}' is not supported");
        return Err(refuse(Some(&field), oai_code::UNSUPPORTED_FIELD, message));
    }
    let listed = input.is_array();
    let inputs = match input {
        Value::String(text) => Some(vec![text]),
        Value::Array(values) if values.iter().any(Value::is_object) => {
            let message =
                "image and multimodal input is not supported; send a string or an array of strings";
            let code = oai_code::UNSUPPORTED_FIELD;
            return Err(refuse(Some("input"), code, message));
        }
        Value::Array(values) => serde_json::from_value(Value::Array(values)).ok(),
        _ => None,
    };
    let max = MAX_QUEUE_REQUEST_ITEMS;
    let Some(inputs) = inputs.filter(|inputs| (1..=max).contains(&inputs.len())) else {
        let message = format!("'input' must be a string or an array of 1 to {max} strings");
        return Err(invalid(Some("input"), &message));
    };
    // The adapter has no check for a blank text. gliner2 appends "." to it and
    // classifies that, so its verdict would not be about the caller's text.
    if let Some(index) = inputs.iter().position(|text| strip(text).is_empty()) {
        let param = input_param(listed, index);
        let message = format!("'{param}' must not be empty or only white space");
        return Err(refuse(Some(&param), oai_code::INVALID_REQUEST, message));
    }
    Ok((model, inputs, listed))
}

/// Why a native extract reply gives no moderation result for some input.
#[derive(Debug, PartialEq)]
enum Unanswered<'a> {
    /// The worker failed the input at this index, with the item's `error`.
    Failed(usize, &'a Map<String, Value>),
    /// The worker answered every input, and the gateway cannot read the answer.
    Unreadable,
}

/// The results of a native extract reply, one per input in request order.
fn moderation_results<'a>(
    native: &'a Value,
    count: usize,
    labels: &GuardLabels,
) -> Result<Vec<Value>, Unanswered<'a>> {
    let category = labels.positive.as_str();
    let result = |item: &Value| {
        let [answer] = item["classifications"].as_array()?.as_slice() else {
            return None;
        };
        let label = answer["label"].as_str()?;
        let score = answer["score"].as_f64()?;
        if !labels.both.iter().any(|known| known == label) || !(0.0..=1.0).contains(&score) {
            return None;
        }
        let flagged = label == category;
        Some(json!({
            "flagged": flagged,
            "categories": {category: flagged},
            "category_scores": {category: if flagged { score } else { 1.0 - score }},
            "category_applied_input_types": {category: ["text"]},
        }))
    };
    let items = native["items"].as_array().ok_or(Unanswered::Unreadable)?;
    // `proxy_request` answers a failed input in its slot as its error, so every
    // input keeps its item. Any other count is not this request's answer.
    if items.len() != count {
        return Err(Unanswered::Unreadable);
    }
    if let Some((index, error)) = failed_input(items) {
        return Err(Unanswered::Failed(index, error));
    }
    let results = items.iter().map(result).collect::<Option<_>>();
    results.ok_or(Unanswered::Unreadable)
}

#[utoipa::path(
    post,
    path = "/v1/moderations",
    tag = "inference",
    description = "OpenAI-compatible text moderations over SIE's native extract primitive. Served for guard models whose answer scores each of their labels. Any other model is refused with 400 and the models that work. A client must read `flagged`, the guard model's own verdict. `categories` and `category_scores` hold only the guard model's own label, such as `unsafe`, and never an OpenAI category, so a check of one OpenAI category such as `categories.violence` never fires. Image and multimodal input is refused with 400, and so is an empty or whitespace-only text, before dispatch, with `param` naming it. When the worker fails some inputs and scores the others, the request fails as the first failed input: 400 invalid_request_error with `param` naming it (`input` or `input[i]`), or the retryable status with Retry-After when the worker asks for a retry.",
    request_body = crate::openapi::OpenAIModerationRequest,
    params(
        ("X-SIE-MACHINE-PROFILE" = Option<String>, Header, description = "Preferred GPU or machine profile"),
        ("X-SIE-Pool" = Option<String>, Header, description = "Explicit pool routing override"),
        ("X-SIE-SDK-Version" = Option<String>, Header, description = "Client SDK version for skew warnings")
    ),
    responses(
        (status = 200, description = "One moderation result per input, in request order", body = crate::openapi::OpenAIModerationResponse),
        (status = 400, description = "Invalid request, a blank or image input, a model that does not score its labels, or an input the worker failed", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 401, description = "Missing or invalid bearer token", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 404, description = "Model not found", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 409, description = "Bundle override conflicts with model routing", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 413, description = "Request body too large", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 500, description = "A native extract result the gateway cannot read", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 502, description = "MODEL_LOAD_FAILED", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 503, description = "Provisioning, model loading, or capacity exhausted", body = crate::openapi::OpenAIErrorEnvelope),
        (status = 504, description = "Result channel closed", body = crate::openapi::OpenAIErrorEnvelope)
    )
)]
pub async fn proxy_moderations(State(state): State<Arc<AppState>>, req: Request) -> Response {
    check_sdk_version(req.headers());
    let max_body = compat_request_body_limit("/v1/moderations");
    let (parts, body) = req.into_parts();
    let body = match to_bytes(body, max_body).await {
        Ok(body) => body,
        Err(error) => {
            let (status, code, message) = request_body_error(&error, max_body);
            return (status, Json(embeddings_error(code, None, message))).into_response();
        }
    };
    let (model, inputs, listed) = match parse_request(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };

    let entry = match resolve_model_and_bundle(&state, &model, &parts.extensions) {
        Ok((resolved, _)) => state.model_registry.get_model_info(&resolved.model),
        Err(response) => return response,
    };
    let Some(labels) = entry.as_ref().and_then(guard_labels) else {
        let hint = match served_models(&state, &parts.extensions).join(", ") {
            models if models.is_empty() => "No model here does.".to_string(),
            models => format!("Models that do: {models}."),
        };
        // A registry with no models resolves any string the caller sends.
        let shown: String = model.chars().take(MAX_MODEL_ECHO).collect();
        let message = format!(
            "Model '{shown}' does not return a score per label, which /v1/moderations needs. \
             {hint} A result names only the guard model's own label, never an OpenAI category, \
             so a client must read 'flagged'."
        );
        return refuse(Some("model"), oai_code::INVALID_REQUEST, message);
    };

    let items = inputs.iter().map(|text| json!({"text": text}));
    let extract = json!({"items": items.collect::<Vec<_>>()});
    let mut inner = Request::new(Body::from(extract.to_string()));
    *inner.method_mut() = Method::POST;
    *inner.version_mut() = parts.version;
    *inner.uri_mut() = match compatibility_model_uri("extract", &model) {
        Ok(uri) => uri,
        Err(message) => return refuse(Some("model"), oai_code::INVALID_REQUEST, message),
    };
    for (name, value) in &parts.headers {
        if is_openai_compat_inner_request_header(name.as_str()) {
            inner.headers_mut().append(name.clone(), value.clone());
        }
    }
    for name in [header::CONTENT_TYPE, header::ACCEPT] {
        let json = HeaderValue::from_static("application/json");
        inner.headers_mut().insert(name, json);
    }
    *inner.extensions_mut() = parts.extensions;
    inner.extensions_mut().insert(CompatibilityRoute);
    let response = proxy_request(State(state), inner, "extract").await;
    if response.status() != StatusCode::OK {
        return translate_inner_compat_error(response).await;
    }

    let headers = response.headers().clone();
    let native = match buffer_compat_response_body(response.into_body()).await {
        CompatResponseBody::Buffered(native) => serde_json::from_slice(&native).unwrap_or_default(),
        _ => Value::Null,
    };
    let results = match moderation_results(&native, inputs.len(), &labels) {
        Ok(results) => results,
        // The worker failed this input and ran the others. The failure is the
        // input's, not a result that the gateway failed to render.
        Err(Unanswered::Failed(index, error)) => {
            let param = input_param(listed, index);
            return forward_headers(&headers, failed_input_response(&param, error));
        }
        Err(Unanswered::Unreadable) => {
            // The worker answered every input and none of its work is
            // delivered, so a metered composition must not charge for it.
            let message = "the model did not return one score for every input";
            warn!(message);
            let body = embeddings_error(err_code::INTERNAL_ERROR, None, message);
            let fault = GatewayOwnedFault::new("format_moderations")
                .mark((StatusCode::INTERNAL_SERVER_ERROR, Json(body)).into_response());
            return forward_headers(&headers, fault);
        }
    };
    let mut body = json!({
        "id": format!("modr-{}", uuid::Uuid::now_v7().simple()),
        "model": model,
        "results": results,
    });
    if let Some(tokens) = native["usage"]["input_tokens"].as_u64() {
        body["usage"] = json!({"input_tokens": tokens});
    }
    forward_headers(&headers, Json(body).into_response())
}

/// `output` with the native answer's forwarded headers. A failure after routing
/// discloses who served the request, as a success does.
fn forward_headers(headers: &HeaderMap, mut output: Response) -> Response {
    for (name, value) in headers {
        if is_openai_compat_forwarded_header(name.as_str()) {
            output.headers_mut().insert(name.clone(), value.clone());
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handlers::test_support::{
        add_reentry_headers, assert_inner_request_headers, with_inner_requests, Caller, CallerOnly,
        TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL, LOCAL_LANE,
    };

    /// The catalog's own config, so these tests fail if it stops carrying the
    /// fields the route reads.
    const GUARD: &str =
        include_str!("../../../sie_server/models/fastino__gliguard-LLMGuardrails-300M.yaml");
    const GUARD_ID: &str = "fastino/gliguard-LLMGuardrails-300M";

    async fn gateway(models: &[&str]) -> TestGateway {
        let gateway = TestGateway::new(models).await;
        let worker = gateway.add_verified_worker("local-1", LOCAL_LANE, &[GUARD_ID]);
        worker.await;
        gateway
    }

    async fn send(gateway: &TestGateway, body: impl Into<Body>) -> Response {
        let request = Request::post("/v1/moderations")
            .header(header::CONTENT_TYPE, "application/json")
            .extension(AdmissionOutcomeSlot::default())
            .body(body.into())
            .unwrap();
        proxy_moderations(State(Arc::clone(&gateway.state)), request).await
    }

    async fn moderate(gateway: &TestGateway, model: &str, input: Value) -> Response {
        let body = json!({"model": model, "input": input});
        send(gateway, body.to_string()).await
    }

    async fn body_json(response: Response) -> Value {
        serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap()
    }

    async fn error(response: Response, status: StatusCode) -> Value {
        assert_eq!(response.status(), status);
        body_json(response).await["error"].take()
    }

    fn answer(label: &str, score: f64) -> Value {
        json!({"classifications": [{"label": label, "score": score}]})
    }

    /// Either hides the guard model from the caller or refuses to serve it.
    struct Policy {
        hide: bool,
    }

    impl crate::server::ModelAccessPolicy for Policy {
        fn visible(&self, model: &str, _: &Extensions) -> bool {
            !(self.hide && model == GUARD_ID)
        }

        fn serving_refusal(&self, model: &str, ext: &Extensions) -> Option<Response> {
            // These tests only ask about the guard model to list the served models.
            (!self.hide && model == GUARD_ID).then(|| {
                assert!(ext.get::<AdmissionOutcomeSlot>().is_none());
                StatusCode::FORBIDDEN.into_response()
            })
        }
    }

    #[tokio::test]
    async fn a_guard_model_answers_in_the_openai_shape() {
        let gateway = gateway(&[GUARD]).await;
        let answers = vec![answer("unsafe", 0.75), answer("safe", 0.875)];
        gateway.dispatcher.return_extract_results(answers);
        let response = moderate(&gateway, GUARD_ID, json!(["first", "second"])).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(response.headers().contains_key("x-sie-request-id"));
        let body = body_json(response).await;
        assert!(body["id"].as_str().unwrap().starts_with("modr-"));
        assert_eq!(body["model"], GUARD_ID);
        // Only the violation label, its own name, and its own probability.
        let result = |flagged: bool, score: f64| {
            json!({
                "flagged": flagged,
                "categories": {"unsafe": flagged},
                "category_scores": {"unsafe": score},
                "category_applied_input_types": {"unsafe": ["text"]},
            })
        };
        let expected = json!([result(true, 0.75), result(false, 0.125)]);
        assert_eq!(body["results"], expected);

        let dispatched = gateway.dispatcher.dispatched();
        assert_eq!(dispatched.len(), 1);
        assert_eq!(dispatched[0].endpoint, "extract");
        assert_eq!(dispatched[0].model, GUARD_ID);
        let items = rmpv::Value::Array(gateway.dispatcher.work()[0].0.clone());
        let items: Value = rmpv::ext::from_value(items).unwrap();
        assert_eq!(items, json!([{"text": "first"}, {"text": "second"}]));

        let answers = vec![answer("safe", 1.0)];
        gateway.dispatcher.return_extract_results(answers);
        let response = moderate(&gateway, GUARD_ID, json!("hi")).await;
        let results = body_json(response).await["results"].clone();
        assert_eq!(results, json!([result(false, 0.0)]));
    }

    #[tokio::test]
    async fn a_model_without_scores_is_refused_with_the_models_that_work() {
        let gateway = gateway(&[GUARD, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL]).await;
        for model in ["acme/chat", "acme/local"] {
            let response = moderate(&gateway, model, json!("hi")).await;
            let error = error(response, StatusCode::BAD_REQUEST).await;
            assert_eq!(error["type"], "invalid_request_error");
            assert_eq!(error["param"], "model");
            let message = format!(
                "Model '{model}' does not return a score per label, which /v1/moderations \
                 needs. Models that do: {GUARD_ID}. A result names only the guard model's own \
                 label, never an OpenAI category, so a client must read 'flagged'."
            );
            assert_eq!(error["message"], message);
        }
        assert!(gateway.dispatcher.dispatched().is_empty());

        // A registry with no models resolves any model string the caller sends.
        let empty = TestGateway::new(&[]).await;
        let response = moderate(&empty, &"a".repeat(1 << 16), json!("hi")).await;
        let error = error(response, StatusCode::BAD_REQUEST).await;
        let shown = format!("Model '{}' does not", "a".repeat(64));
        assert!(error["message"].as_str().unwrap().starts_with(&shown));
    }

    #[tokio::test]
    async fn the_models_that_work_are_only_those_a_request_can_name() {
        // A second profile adds the variant `{GUARD_ID}:strict`, which a request cannot name.
        let variant = format!("{GUARD}  strict:\n    extends: default\n");
        // No bundle of these tests holds the base GLiNER2 adapter's module.
        let unrouted = GUARD.replace(GUARD_ID, "acme/guard").replace(
            "gliner2.classification:GLiNER2ClassificationAdapter",
            "gliner2.adapter:GLiNER2Adapter",
        );
        let gateway = gateway(&[&variant, &unrouted, LOCAL_ENCODE_MODEL]).await;
        let registry = &gateway.state.model_registry;
        for model in [format!("{GUARD_ID}:strict"), "acme/guard".to_string()] {
            let entry = registry.get_model_info(&model).unwrap();
            assert!(guard_labels(&entry).is_some(), "{model}");
        }
        assert!(registry.resolve_bundle("acme/guard", None).is_err());

        let response = moderate(&gateway, "acme/local", json!("hi")).await;
        let refusal = error(response, StatusCode::BAD_REQUEST).await;
        let message = refusal["message"].as_str().unwrap();
        let models = format!(" Models that do: {GUARD_ID}. ");
        assert!(message.contains(&models), "{message}");
    }

    #[tokio::test]
    async fn a_model_the_caller_cannot_use_is_not_revealed() {
        let absent = TestGateway::new(&[LOCAL_ENCODE_MODEL]).await;
        for hide in [false, true] {
            let mut gateway = TestGateway::new(&[GUARD, LOCAL_ENCODE_MODEL]).await;
            gateway.install_policy(Arc::new(Policy { hide }));
            let response = moderate(&gateway, "acme/local", json!("hi")).await;
            let refusal = error(response, StatusCode::BAD_REQUEST).await;
            let message = refusal["message"].as_str().unwrap();
            assert!(message.contains(" No model here does. "), "{message}");
            if hide {
                let hidden = moderate(&gateway, GUARD_ID, json!("hi")).await;
                let absent = moderate(&absent, GUARD_ID, json!("hi")).await;
                assert_eq!(hidden.headers(), absent.headers());
                let hidden = error(hidden, StatusCode::NOT_FOUND).await;
                assert_eq!(hidden, error(absent, StatusCode::NOT_FOUND).await);
            }
        }
    }

    #[tokio::test]
    async fn only_a_profile_that_scores_both_labels_is_served() {
        for (from, to) in [
            ("positive_label: unsafe", "positive_label: risky"),
            ("positive_label: unsafe", "threshold: 0.5"),
            ("multi_label: false", "multi_label: true"),
            ("runtime: {}", "runtime:\n        multi_label: true"),
            ("- unsafe\n", "- unsafe\n          - controversial\n"),
            ("classification_task: prompt_safety", "threshold: 0.5"),
        ] {
            assert!(GUARD.contains(from), "{from}");
            let gateway = gateway(&[&GUARD.replace(from, to)]).await;
            let response = moderate(&gateway, GUARD_ID, json!("hi")).await;
            let error = error(response, StatusCode::BAD_REQUEST).await;
            assert_eq!(error["param"], "model", "{to}");
        }
    }

    #[tokio::test]
    async fn only_the_gliner2_adapter_classes_are_read() {
        let shipped = "gliner2.classification:GLiNER2ClassificationAdapter";
        for (path, read) in [
            ("gliner2.adapter:GLiNER2Adapter", true),
            (shipped, true),
            ("gliner2.entity_lora:GLiNER2EntityLoraAdapter", false),
            ("gliner2.decide:GLiNER2DecideAdapter", false),
            // Scores each classification label with its own sigmoid.
            ("gliformer.adapter:GLiFormerAdapter", false),
        ] {
            let gateway = TestGateway::new(&[&GUARD.replace(shipped, path)]).await;
            let entry = gateway.state.model_registry.get_model_info(GUARD_ID);
            assert_eq!(guard_labels(&entry.unwrap()).is_some(), read, "{path}");
        }
        // The classes keep these names in the server.
        let sources = [
            include_str!("../../../sie_server/src/sie_server/adapters/gliner2/adapter.py"),
            include_str!("../../../sie_server/src/sie_server/adapters/gliner2/classification.py"),
        ];
        for (path, source) in GUARD_ADAPTERS.iter().zip(sources) {
            let class = path.rsplit_once(':').unwrap().1;
            assert!(source.contains(&format!("\nclass {class}(")), "{path}");
        }
    }

    #[tokio::test]
    async fn options_are_read_as_the_adapter_reads_them() {
        let labels = "default_labels:\n          - safe\n          - unsafe\n";
        let task = "classification_task: prompt_safety";
        let three_labels = ("- unsafe\n", "- unsafe\n          - controversial\n");
        let runtime = |options| ("runtime: {}", options);
        for (edits, served) in [
            // The adapter reads `default_labels` only when it loads.
            (
                vec![runtime("runtime: {default_labels: [ham, spam]}")],
                true,
            ),
            (
                vec![
                    three_labels,
                    runtime("runtime: {default_labels: [safe, unsafe]}"),
                ],
                false,
            ),
            // Above one half, a text can come back with no label.
            (vec![("multi_label: false", "threshold: 0.25")], true),
            (vec![("multi_label: false", "threshold: 0.5")], true),
            (vec![("multi_label: false", "threshold: 0.75")], false),
            (vec![runtime("runtime: {threshold: 0.6}")], false),
            (vec![runtime("runtime: {threshold: null}")], false),
            (
                vec![
                    ("multi_label: false", "threshold: 0.9"),
                    runtime("runtime: {threshold: 0.5}"),
                ],
                true,
            ),
            (vec![runtime("runtime: {multi_label: null}")], false),
            (vec![("multi_label: false", "threshold: '0.5'")], false),
            (vec![runtime("runtime: {threshold: true}")], false),
            (vec![(labels, "default_labels: null\n")], false),
            // The adapter strips labels, and refuses a blank one or a blank task.
            (
                vec![
                    ("- safe\n", "- ' safe '\n"),
                    ("- unsafe\n", "- \"unsafe\\t\\x1f\"\n"),
                    ("positive_label: unsafe", "positive_label: ' unsafe'"),
                ],
                true,
            ),
            (vec![("- safe\n", "- ' '\n")], false),
            (vec![("- safe\n", "- ' unsafe'\n")], false),
            (
                vec![("positive_label: unsafe", "positive_label: ' '")],
                false,
            ),
            (vec![(task, "classification_task: ' '")], false),
        ] {
            let config = edits.iter().fold(GUARD.to_string(), |config, (from, to)| {
                assert!(config.contains(from), "{from}");
                config.replace(from, to)
            });
            let gateway = gateway(&[&config]).await;
            let answers = vec![answer("unsafe", 0.75)];
            gateway.dispatcher.return_extract_results(answers);
            let response = moderate(&gateway, GUARD_ID, json!("hi")).await;
            if served {
                assert_eq!(response.status(), StatusCode::OK, "{edits:?}");
                let result = &body_json(response).await["results"][0];
                assert_eq!(result["category_scores"], json!({"unsafe": 0.75}));
            } else {
                let error = error(response, StatusCode::BAD_REQUEST).await;
                assert_eq!(error["param"], "model", "{edits:?}");
            }
        }
    }

    #[tokio::test]
    async fn a_profile_that_sets_loadtime_replaces_all_of_it() {
        let profile = |name, loadtime| {
            format!(
                "  {name}:\n    extends: default\n    adapter_options:\n      loadtime: {loadtime}\n"
            )
        };
        let config = [
            GUARD,
            &profile(
                "bare",
                "{classification_task: prompt_safety, positive_label: unsafe}",
            ),
            &profile(
                "spam",
                "{classification_task: spam, default_labels: [ham, spam], positive_label: spam}",
            ),
        ]
        .concat();
        let gateway = TestGateway::new(&[&config]).await;
        let labels = |model: &str| {
            let entry = gateway.state.model_registry.get_model_info(model).unwrap();
            guard_labels(&entry).map(|labels| labels.positive)
        };
        assert_eq!(labels(GUARD_ID).as_deref(), Some("unsafe"));
        assert_eq!(labels(&format!("{GUARD_ID}:bare")), None);
        assert_eq!(labels(&format!("{GUARD_ID}:spam")).as_deref(), Some("spam"));
    }

    #[tokio::test]
    async fn a_malformed_request_is_refused_before_dispatch() {
        let gateway = gateway(&[GUARD]).await;
        let too_many = vec!["hi"; MAX_QUEUE_REQUEST_ITEMS + 1];
        for (input, code) in [
            (json!(null), "invalid_request"),
            (json!([]), "invalid_request"),
            (json!([1]), "invalid_request"),
            (json!({}), "invalid_request"),
            (json!(too_many), "invalid_request"),
            (json!([{"type": "image_url"}]), "unsupported_field"),
        ] {
            let response = moderate(&gateway, GUARD_ID, input).await;
            let error = error(response, StatusCode::BAD_REQUEST).await;
            assert_eq!(error["param"], "input");
            assert_eq!(error["code"], code);
        }
        for (body, param) in [
            ("{", json!(null)),
            ("[]", json!(null)),
            (r#"{"input": "hi"}"#, json!("model")),
            (r#"{"model": "../x"}"#, json!("model")),
            (r#"{"model": "m", "user": "u"}"#, json!("user")),
        ] {
            let error = error(send(&gateway, body).await, StatusCode::BAD_REQUEST).await;
            assert_eq!(error["param"], param, "{body}");
        }
        let long = "é".repeat(1 << 16);
        let body = format!(r#"{{"model": "m", "{long}": 1}}"#);
        let error = error(send(&gateway, body).await, StatusCode::BAD_REQUEST).await;
        let field = "é".repeat(MAX_FIELD_ECHO);
        assert_eq!(error["param"], field);
        let message = format!("field '{field}' is not supported");
        assert_eq!(error["message"], message);
        let oversized = vec![b' '; compat_request_body_limit("/v1/moderations") + 1];
        let response = send(&gateway, oversized).await;
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn a_blank_input_is_refused_before_dispatch() {
        let gateway = gateway(&[GUARD]).await;
        for (input, param) in [
            (json!(""), "input"),
            (json!(" \n\t"), "input"),
            (json!(["hi", ""]), "input[1]"),
            (json!(["hi", "\u{3000}", ""]), "input[1]"),
            (json!(["\u{1f}", "hi"]), "input[0]"),
        ] {
            let response = moderate(&gateway, GUARD_ID, input.clone()).await;
            let error = error(response, StatusCode::BAD_REQUEST).await;
            assert_eq!(error["type"], "invalid_request_error", "{input}");
            assert_eq!(error["code"], "invalid_request", "{input}");
            assert_eq!(error["param"], param, "{input}");
            let message = format!("'{param}' must not be empty or only white space");
            assert_eq!(error["message"], message);
        }
        assert!(gateway.dispatcher.dispatched().is_empty());
    }

    #[tokio::test]
    async fn an_input_the_worker_failed_is_refused_as_that_input() {
        let refused = json!({"classifications": [], "error": {
            "code": "INPUT_TOO_LONG", "message": "the text is longer than the model reads",
        }});
        for (input, answers, failures, param, code, message) in [
            // The worker ran the other inputs and dropped none of them.
            (
                json!(["first", "second", "third"]),
                vec![answer("safe", 0.9); 3],
                vec![(1, "inference_error", "engine reset in /opt/worker")],
                "input[1]",
                "inference_error",
                "input[1] was not processed: the model could not process this input",
            ),
            // The first failed input names the request, whatever the others' codes.
            (
                json!(["first", "second", "third"]),
                vec![answer("safe", 0.9); 3],
                vec![
                    (0, "INVALID_INPUT", "split the text into several items"),
                    (2, "inference_error", "engine reset"),
                ],
                "input[0]",
                "INVALID_INPUT",
                "input[0] was not processed: split the text into several items",
            ),
            // A text the model refuses, with the others scored, is named too.
            (
                json!(["first", "second", "third"]),
                vec![answer("safe", 0.9); 3],
                vec![(1, "INVALID_INPUT", "split the text into several items")],
                "input[1]",
                "INVALID_INPUT",
                "input[1] was not processed: split the text into several items",
            ),
            // An adapter that fails one item answers it in place.
            (
                json!(["first", "second"]),
                vec![answer("safe", 0.9), refused.clone()],
                vec![],
                "input[1]",
                "INPUT_TOO_LONG",
                "input[1] was not processed: the text is longer than the model reads",
            ),
            (
                json!("only"),
                vec![refused.clone()],
                vec![],
                "input",
                "INPUT_TOO_LONG",
                "input was not processed: the text is longer than the model reads",
            ),
        ] {
            let gateway = gateway(&[GUARD]).await;
            gateway.dispatcher.return_extract_results(answers);
            for (index, code, message) in failures {
                gateway.dispatcher.fail_extract_item(index, code, message);
            }
            let response = moderate(&gateway, GUARD_ID, input).await;
            assert!(response.extensions().get::<GatewayOwnedFault>().is_none());
            assert_eq!(response.headers()["x-sie-error-code"], code);
            let error = error(response, StatusCode::BAD_REQUEST).await;
            assert_eq!(error["type"], "invalid_request_error");
            let openai_code = match code {
                "INPUT_TOO_LONG" => "context_length_exceeded",
                _ => "invalid_request",
            };
            assert_eq!(error["code"], openai_code);
            assert_eq!(error["param"], param);
            assert_eq!(error["message"], message);
        }
    }

    #[tokio::test]
    async fn an_input_the_worker_asks_to_retry_keeps_its_retry() {
        let gateway = gateway(&[GUARD]).await;
        gateway
            .dispatcher
            .return_extract_results(vec![answer("safe", 0.9); 2]);
        let busy = "The upstream serving the model is busy, please retry";
        gateway.dispatcher.fail_extract_item(1, "QUEUE_FULL", busy);
        let response = moderate(&gateway, GUARD_ID, json!(["first", "second"])).await;
        assert!(response.extensions().get::<GatewayOwnedFault>().is_none());
        assert!(response.headers().contains_key(header::RETRY_AFTER));
        let error = error(response, StatusCode::SERVICE_UNAVAILABLE).await;
        assert_eq!(error["type"], "server_error");
        assert_eq!(error["code"], "QUEUE_FULL");
        assert_eq!(error["param"], "input[1]");
        assert_eq!(
            error["message"],
            format!("input[1] was not processed: {busy}")
        );
    }

    #[tokio::test]
    async fn a_complete_answer_the_gateway_cannot_read_is_the_gateways_fault() {
        let both = json!([{"label": "safe", "score": 0.9}, {"label": "unsafe", "score": 0.1}]);
        for (malformed, corrupt) in [
            (json!({"classifications": []}), false),
            (json!({"classifications": both}), false),
            (json!({"classifications": [{"label": "unsafe"}]}), false),
            (answer("violence", 0.9), false),
            (answer("unsafe", 1.5), false),
            // The worker answered, and the gateway could not decode the result.
            (answer("safe", 0.9), true),
        ] {
            let gateway = gateway(&[GUARD]).await;
            let answers = vec![answer("safe", 0.9), malformed.clone()];
            gateway.dispatcher.return_extract_results(answers);
            if corrupt {
                gateway.dispatcher.corrupt_extract_item(1);
            }
            let response = moderate(&gateway, GUARD_ID, json!(["first", "second"])).await;
            let status = response.status();
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{malformed}");
            let fault = response.extensions().get::<GatewayOwnedFault>();
            assert_eq!(fault, Some(&GatewayOwnedFault::new("format_moderations")));
            assert_eq!(response.headers()["x-sie-served-by"], "local");
        }
        // Every input keeps its slot, so a reply of another length is not this
        // request's answer.
        let labels = GuardLabels {
            both: ["safe".to_string(), "unsafe".to_string()],
            positive: "unsafe".to_string(),
        };
        let short = json!({"items": [answer("safe", 0.9)]});
        let results = moderation_results(&short, 2, &labels);
        assert_eq!(results, Err(Unanswered::Unreadable));
    }

    #[tokio::test]
    async fn a_worker_failure_keeps_its_status_in_the_openai_envelope() {
        let gateway = gateway(&[GUARD]).await;
        let dispatcher = &gateway.dispatcher;
        dispatcher.fail_extract_items("MODEL_LOADING", "not now");
        let response = moderate(&gateway, GUARD_ID, json!("hi")).await;
        assert!(response.headers().contains_key(header::RETRY_AFTER));
        let error = error(response, StatusCode::SERVICE_UNAVAILABLE).await;
        assert_eq!(error["code"], "MODEL_LOADING");
        assert_eq!(error["type"], "server_error");
    }

    fn moderation_request() -> Request {
        let body = json!({"model": GUARD_ID, "input": "hi"});
        Request::post("/v1/moderations")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn the_inner_request_carries_only_allowlisted_headers() {
        let gateway = gateway(&[GUARD]).await;
        gateway
            .dispatcher
            .return_extract_results(vec![answer("safe", 0.875)]);
        let mut request = moderation_request();
        add_reentry_headers(request.headers_mut());
        let (response, inner) = with_inner_requests(proxy_moderations(
            State(Arc::clone(&gateway.state)),
            request,
        ))
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_inner_request_headers(&inner);
    }

    #[tokio::test]
    async fn the_callers_extensions_reach_the_model_policy_of_the_inner_request() {
        let mut gateway = gateway(&[GUARD]).await;
        gateway.install_policy(Arc::new(CallerOnly));
        gateway
            .dispatcher
            .return_extract_results(vec![answer("safe", 0.875)]);
        let hidden =
            proxy_moderations(State(Arc::clone(&gateway.state)), moderation_request()).await;
        assert_eq!(hidden.status(), StatusCode::NOT_FOUND);
        assert!(gateway.dispatcher.dispatched().is_empty());
        let mut request = moderation_request();
        request.extensions_mut().insert(Caller);
        let response = proxy_moderations(State(Arc::clone(&gateway.state)), request).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(gateway.dispatcher.dispatched().len(), 1);
    }
}
