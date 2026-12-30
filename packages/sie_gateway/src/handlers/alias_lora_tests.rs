//! A model alias whose target names a LoRA (`model?lora=name`), on every inference route.

use std::sync::{Arc, Mutex};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use crate::handlers::alias_check::refused_environment_aliases;
use crate::handlers::proxy::hide_alias_lora_source;
use crate::handlers::test_support::{TestGateway, LOCAL_LANE, REMOTE_LANE};
use crate::server::{create_router, ModelAccessPolicy};
use crate::state::model_registry::{AdapterSurfaces, AuthoritativeHashes};

fn model(id: &str, tasks: &str, adapter: &str, loadtime: &str) -> String {
    format!(
        "sie_id: {id}\nhf_id: {id}\n{tasks}\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.{adapter}\n    max_batch_tokens: 8192\n    adapter_options:\n      loadtime:\n        lora_paths: {{v7: acme/lora-v7, v8: {{id: acme/lora-v8, revision: {}}}}}\n{loadtime}",
        "a".repeat(40)
    )
}

/// One model per family of routes, each with the LoRAs `v7` and `v8`.
fn models() -> Vec<String> {
    let extract = "tasks:\n  extract: {}";
    vec![
        model(
            "acme/encoder",
            "tasks:\n  encode:\n    dense:\n      dim: 2",
            "bert_flash:BertFlashAdapter",
            "",
        ),
        model(
            "acme/reranker",
            "tasks:\n  score: {}",
            "bert_flash:BertFlashAdapter",
            "",
        ),
        model(
            "acme/policy",
            extract,
            "decision.qwen_label_token:QwenLabelTokenAdapter",
            "        prompt_template: \"{text}\"\n        labels: {spam: \" A\"}\n",
        ),
        model(
            "acme/decide",
            extract,
            "gliner2.decide:GLiNER2DecideAdapter",
            "",
        ),
        model(
            "acme/audio",
            "inputs:\n  audio: true\ntasks:\n  extract: {}",
            "whisper.adapter:WhisperAdapter",
            "",
        ),
        model("acme/speech", extract, "kokoro.adapter:KokoroAdapter", ""),
        model(
            "acme/chat",
            "tasks:\n  generate: {}",
            "sglang:SGLangAdapter",
            "",
        ),
    ]
}

const MODELS: [&str; 7] = [
    "encoder", "reranker", "policy", "decide", "audio", "speech", "chat",
];

/// A gateway with every model loaded, whose alias `public/<model>` has the target `target(<model id>)`.
async fn gateway(target: impl Fn(&str) -> String) -> TestGateway {
    let models = models();
    let mut gateway =
        TestGateway::new(&models.iter().map(String::as_str).collect::<Vec<_>>()).await;
    for name in MODELS {
        gateway.add_model_alias(&format!("public/{name}"), &target(&format!("acme/{name}")));
    }
    let loaded: Vec<String> = MODELS.iter().map(|name| format!("acme/{name}")).collect();
    let loaded: Vec<&str> = loaded.iter().map(String::as_str).collect();
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &loaded)
        .await;
    gateway
}

struct Route {
    name: &'static str,
    path: String,
    body: Value,
    /// The LoRA selector field this route reads, as a path into the body.
    selector: Option<&'static [&'static str]>,
}

/// A request to every inference route through the alias of a model it serves.
fn routes() -> Vec<Route> {
    const TOP: Option<&[&str]> = Some(&["lora_adapter"]);
    const OPTIONS: Option<&[&str]> = Some(&["options", "lora_adapter"]);
    const PARAMS: Option<&[&str]> = Some(&["params", "options", "lora_adapter"]);
    let route = |name, path: &str, body, selector| Route {
        name,
        path: path.to_string(),
        body,
        selector,
    };
    let messages = json!([{"role": "user", "content": "hi"}]);
    let question = json!({"q": {"type": "noul", "instructions": "Is it spam?"}});
    let mut routes = vec![
        route(
            "encode",
            "/v1/encode/public/encoder",
            json!({"items": [{"text": "hi"}]}),
            PARAMS,
        ),
        route(
            "embeddings",
            "/v1/embeddings",
            json!({"model": "public/encoder", "input": "hi"}),
            None,
        ),
        route(
            "score",
            "/v1/score/public/reranker",
            json!({"query": {"text": "q"}, "items": [{"id": "0", "text": "d"}]}),
            OPTIONS,
        ),
        route(
            "rerank v1",
            "/v1/rerank",
            json!({"model": "public/reranker", "query": "q", "documents": ["d"]}),
            None,
        ),
        route(
            "rerank v2",
            "/v2/rerank",
            json!({"model": "public/reranker", "query": "q", "documents": ["d"]}),
            None,
        ),
        route(
            "extract",
            "/v1/extract/public/decide",
            json!({"items": [{"text": "hi"}], "params": {"output_schema": question}}),
            PARAMS,
        ),
        route(
            "systemone",
            "/v1/systemone",
            json!({"model": "public/decide", "state": "hi", "questions": question}),
            TOP,
        ),
        route(
            "decisions",
            "/v1/decisions",
            json!({"model": "public/decide", "input": "hi", "questions": [{"type": "predicate", "instructions": "Is it spam?"}]}),
            TOP,
        ),
        route(
            "fixed-question decisions",
            "/v1/decisions",
            json!({"model": "public/policy", "inputs": [{"input": "hi"}]}),
            TOP,
        ),
        route(
            "speech",
            "/v1/audio/speech",
            json!({"model": "public/speech", "input": "Hello."}),
            None,
        ),
        route(
            "transcription",
            "/v1/audio/transcriptions",
            json!({"model": "public/audio"}),
            None,
        ),
    ];
    for stream in [false, true] {
        let name = |plain, streamed| if stream { streamed } else { plain };
        routes.extend([
            route(
                name("generate", "streamed generate"),
                "/v1/generate/public__chat",
                json!({"prompt": "hi", "max_new_tokens": 4, "stream": stream}),
                TOP,
            ),
            route(
                name("chat", "streamed chat"),
                "/v1/chat/completions",
                json!({"model": "public/chat", "messages": messages, "max_tokens": 4, "stream": stream}),
                TOP,
            ),
            route(
                name("completions", "streamed completions"),
                "/v1/completions",
                json!({"model": "public/chat", "prompt": "hi", "max_tokens": 4, "stream": stream}),
                None,
            ),
            route(
                name("responses", "streamed responses"),
                "/v1/responses",
                json!({"model": "public/chat", "input": "hi", "stream": stream}),
                None,
            ),
            route(
                name("messages", "streamed messages"),
                "/v1/messages",
                json!({"model": "public/chat", "messages": messages, "max_tokens": 4, "stream": stream}),
                None,
            ),
        ]);
    }
    routes
}

fn request(route: &Route, body: &Value) -> Request<Body> {
    let builder = Request::builder().method("POST").uri(&route.path);
    if route.name == "transcription" {
        let model = body["model"].as_str().unwrap();
        let form = format!(
            "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: application/octet-stream\r\n\r\nRIFFtest\r\n--b--\r\n"
        );
        return builder
            .header("content-type", "multipart/form-data; boundary=b")
            .body(Body::from(form))
            .unwrap();
    }
    builder
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn send(gateway: &TestGateway, route: &Route, body: &Value) -> (StatusCode, String) {
    let router = create_router(
        Arc::clone(&gateway.state),
        Arc::clone(&gateway.state.config),
    );
    let response = router.oneshot(request(route, body)).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

/// The LoRA each dispatched request selected, whichever queue path it took.
fn selected(gateway: &TestGateway) -> Vec<Option<String>> {
    let options = gateway.dispatcher.work().into_iter().map(|(_, options)| {
        let options = options.unwrap_or_default();
        // Workers 0.10.1 and older read only `lora`, and some adapters know a LoRA only by its source.
        assert!(
            options.get("lora_adapter").is_none() && options.get("lora_id").is_none(),
            "{options}"
        );
        let source = options.get("lora")?.as_str().unwrap();
        Some(source.strip_prefix("acme/lora-").unwrap().to_string())
    });
    options.chain(gateway.dispatcher.generate_loras()).collect()
}

fn set(body: &Value, path: &[&str], value: Value) -> Value {
    let mut body = body.clone();
    let mut slot = &mut body;
    for key in path {
        slot = &mut slot[*key];
    }
    *slot = value;
    body
}

#[tokio::test]
async fn every_route_dispatches_the_alias_target_with_its_lora() {
    for (bundle, lora) in [("", "v8"), ("default:/", "v7")] {
        for route in routes() {
            let gateway = gateway(|model| format!("{bundle}{model}?lora={lora}")).await;
            let (_, body) = send(&gateway, &route, &route.body).await;
            assert_eq!(
                selected(&gateway),
                [Some(lora.to_string())],
                "{}: {body}",
                route.name
            );
            let named = route.body["model"].as_str().unwrap_or(&route.path);
            let model = named.rsplit(['/', '_']).next().unwrap();
            let work = &gateway.dispatcher.dispatched()[0];
            assert_eq!(work.model, format!("acme/{model}"), "{}", route.name);
        }
    }
}

#[tokio::test]
async fn a_plain_alias_selects_no_lora_on_any_route() {
    for route in routes() {
        let gateway = gateway(|model| model.to_string()).await;
        send(&gateway, &route, &route.body).await;
        assert_eq!(selected(&gateway), [None], "{}", route.name);
    }
}

#[tokio::test]
async fn a_caller_may_name_only_the_lora_the_alias_pins() {
    for route in routes() {
        let Some(selector) = route.selector else {
            continue;
        };
        let refused = [json!("v7"), json!("acme/lora-v7"), json!("missing")];
        for value in refused {
            let gateway = gateway(|model| format!("{model}?lora=v8")).await;
            let body = set(&route.body, selector, value.clone());
            let (status, answer) = send(&gateway, &route, &body).await;
            assert!(
                matches!(status.as_u16(), 400 | 422),
                "{} {value}: {status} {answer}",
                route.name
            );
            assert!(
                answer.contains("is an alias that selects its own LoRA adapter"),
                "{}: {answer}",
                route.name
            );
            assert!(
                !answer.contains("v8") && !answer.contains("acme/"),
                "{}: {answer}",
                route.name
            );
            if route.name.contains("decisions") {
                let answer: Value = serde_json::from_str(&answer).unwrap();
                assert_eq!(answer["error"]["param"], "lora_adapter", "{answer}");
                assert_eq!(answer["error"]["code"], "invalid_request", "{answer}");
            }
            assert!(gateway.dispatcher.dispatched().is_empty(), "{}", route.name);
        }
        let gateway = gateway(|model| format!("{model}?lora=v8")).await;
        send(&gateway, &route, &set(&route.body, selector, json!("v8"))).await;
        assert_eq!(
            selected(&gateway),
            [Some("v8".to_string())],
            "{}",
            route.name
        );
    }
}

/// Where `null` selects the base model it disagrees with the alias; a
/// generation reads it as an absent field.
#[tokio::test]
async fn an_explicit_null_lora_is_refused_where_it_selects_the_base_model() {
    for route in routes() {
        let Some(selector) = route.selector else {
            continue;
        };
        let generation = route.name.contains("generate") || route.name.contains("chat");
        let gateway = gateway(|model| format!("{model}?lora=v8")).await;
        let (_, answer) = send(&gateway, &route, &set(&route.body, selector, Value::Null)).await;
        let expected: &[Option<String>] = if generation {
            &[Some("v8".to_string())]
        } else {
            &[]
        };
        assert_eq!(selected(&gateway), expected, "{}: {answer}", route.name);
    }
}

#[tokio::test]
async fn the_pinned_lora_may_be_named_by_its_source() {
    let gateway = gateway(|model| format!("{model}?lora=v8")).await;
    let routes = routes();
    let encode = routes.iter().find(|route| route.name == "encode").unwrap();
    for field in ["lora_adapter", "lora", "lora_id"] {
        let body = set(
            &encode.body,
            &["params", "options", field],
            json!("acme/lora-v8"),
        );
        let (status, answer) = send(&gateway, encode, &body).await;
        assert_eq!(status, StatusCode::OK, "{field}: {answer}");
    }
    // Whichever name the caller used, the worker gets the source.
    for field in ["lora_adapter", "lora"] {
        let body = set(&encode.body, &["params", "options", field], json!("v8"));
        assert_eq!(send(&gateway, encode, &body).await.0, StatusCode::OK);
    }
    for (_, options) in gateway.dispatcher.work() {
        assert_eq!(options, Some(json!({"lora": "acme/lora-v8"})));
    }
    let body = set(
        &encode.body,
        &["params", "options", "lora_id"],
        json!("acme/lora-v7"),
    );
    let (status, answer) = send(&gateway, encode, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(answer.contains("options.lora_id"), "{answer}");
}

#[tokio::test]
async fn an_alias_whose_target_lacks_the_lora_is_not_found_on_any_route() {
    for lora in ["missing", "", "V8", "v8?lora=v7"] {
        let gateway = gateway(|model| format!("{model}?lora={lora}")).await;
        for route in routes() {
            let (status, answer) = send(&gateway, &route, &route.body).await;
            // As for any unknown model, `inputs` is then an unknown field.
            let expected = if route.name == "fixed-question decisions" {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::NOT_FOUND
            };
            assert_eq!(status, expected, "{}: {answer}", route.name);
            assert!(!answer.contains("lora="), "{}: {answer}", route.name);
        }
        assert!(gateway.dispatcher.dispatched().is_empty(), "{lora}");
    }
}

/// Only an alias target carries a LoRA: a caller cannot write the form itself,
/// and another profile of the target is another loaded model.
#[tokio::test]
async fn a_request_cannot_spell_the_lora_or_change_the_profile() {
    let gateway = gateway(|model| format!("{model}?lora=v8")).await;
    for path in [
        "/v1/encode/acme/encoder%3Flora=v8",
        "/v1/encode/public/encoder%3Flora=v7",
        "/v1/encode/public/encoder:default",
        "/v1/encode/public__encoder:default",
        "/v1/encode/acme/encoder?lora=v8",
        "/v1/encode/acme/encoder?x=1&lora",
    ] {
        let route = Route {
            name: "encode",
            path: path.to_string(),
            body: json!({"items": [{"text": "hi"}]}),
            selector: None,
        };
        let (status, answer) = send(&gateway, &route, &route.body).await;
        let expected = if path.contains('?') {
            StatusCode::BAD_REQUEST
        } else {
            StatusCode::NOT_FOUND
        };
        assert_eq!(status, expected, "{path}: {answer}");
    }
    assert!(gateway.dispatcher.dispatched().is_empty());
}

#[tokio::test]
async fn the_path_spelling_of_an_alias_keeps_its_lora_and_bundle() {
    for spelling in [
        "public__encoder",
        "PUBLIC/Encoder",
        "default:/public/encoder",
    ] {
        let gateway = gateway(|model| format!("default:/{model}?lora=v8")).await;
        let route = Route {
            name: "encode",
            path: format!("/v1/encode/{spelling}"),
            body: json!({"items": [{"text": "hi"}]}),
            selector: None,
        };
        let (status, answer) = send(&gateway, &route, &route.body).await;
        assert_eq!(status, StatusCode::OK, "{spelling}: {answer}");
        assert_eq!(selected(&gateway), [Some("v8".to_string())], "{spelling}");
        assert_eq!(gateway.dispatcher.dispatched()[0].bundle, "default");
    }
}

#[tokio::test]
async fn msgpack_requests_select_the_lora_and_refuse_another() {
    let gateway = gateway(|model| format!("{model}?lora=v8")).await;
    for (body, status) in [
        (json!({"items": [{"text": "hi"}]}), StatusCode::OK),
        (
            json!({"items": [{"text": "hi"}], "params": {"options": null}}),
            StatusCode::OK,
        ),
        (
            json!({"items": [{"text": "hi"}], "params": {"options": {"lora": "v7"}}}),
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let request = Request::builder()
            .method("POST")
            .uri("/v1/encode/public/encoder")
            .header("content-type", "application/msgpack")
            .body(Body::from(rmp_serde::to_vec_named(&body).unwrap()))
            .unwrap();
        let router = create_router(
            Arc::clone(&gateway.state),
            Arc::clone(&gateway.state.config),
        );
        let response = router.oneshot(request).await.unwrap();
        assert_eq!(response.status(), status, "{body}");
    }
    assert_eq!(
        selected(&gateway),
        [Some("v8".to_string()), Some("v8".to_string())]
    );
}

#[tokio::test]
async fn an_alias_with_a_lora_is_never_bridged_to_a_remote_profile() {
    let chat = model(
        "acme/chat",
        "tasks:\n  generate: {}",
        "sglang:SGLangAdapter",
        "",
    ) + "  remote:\n    adapter_path: sie_server.adapters.remote.sie:SieUpstreamAdapter\n    max_batch_tokens: 8192\n    adapter_options:\n      loadtime:\n        upstream: team-sie\n        upstream_model: acme/chat\nrouting:\n  policy: fallback\n  fallback_profile: remote\n";
    for route in routes()
        .iter()
        .filter(|route| route.body.get("stream").is_some())
    {
        let mut cases = vec![
            ("acme/chat", route.body.clone(), "remote"),
            ("acme/chat?lora=v8", route.body.clone(), "default"),
        ];
        if route.path == "/v1/chat/completions" {
            let body = set(&route.body, &["lora_adapter"], json!("v8"));
            cases.push(("acme/chat", body, "default"));
        }
        for (target, body, bundle) in cases {
            let mut gateway = TestGateway::new(&[&chat]).await;
            gateway.add_model_alias("public/chat", target);
            gateway
                .add_verified_worker("local-1", LOCAL_LANE, &[])
                .await;
            gateway
                .add_verified_worker("remote-1", REMOTE_LANE, &["acme/chat:remote"])
                .await;
            let (_, answer) = send(&gateway, route, &body).await;
            let dispatched = gateway.dispatcher.dispatched();
            assert_eq!(
                dispatched.last().map(|work| work.bundle.as_str()),
                Some(bundle),
                "{} {target}: {answer}",
                route.name
            );
        }
    }
}

/// Records the ids it is asked about and hides the models named in `hidden`.
struct RecordingPolicy {
    asked: Arc<Mutex<Vec<String>>>,
    hidden: &'static str,
}

impl ModelAccessPolicy for RecordingPolicy {
    fn visible(&self, model: &str, _: &axum::http::Extensions) -> bool {
        self.asked.lock().unwrap().push(model.to_string());
        self.hidden.is_empty() || !model.starts_with(self.hidden)
    }

    fn serving_refusal(
        &self,
        model: &str,
        _: &axum::http::Extensions,
    ) -> Option<axum::response::Response> {
        self.asked.lock().unwrap().push(model.to_string());
        None
    }
}

#[tokio::test]
async fn the_access_policy_decides_on_the_resolved_model() {
    for route in routes() {
        for hidden in ["", "acme/"] {
            let mut answers = Vec::new();
            for suffix in ["", "?lora=v8", "?lora=missing"] {
                let mut gateway = gateway(|model| format!("{model}{suffix}")).await;
                let asked = Arc::new(Mutex::new(Vec::new()));
                gateway.install_policy(Arc::new(RecordingPolicy {
                    asked: Arc::clone(&asked),
                    hidden,
                }));
                let answer = send(&gateway, &route, &route.body).await;
                let asked = asked.lock().unwrap();
                assert!(
                    !asked.is_empty() && asked.iter().all(|model| !model.contains('?')),
                    "{}: {asked:?}",
                    route.name
                );
                assert!(hidden.is_empty() || gateway.dispatcher.dispatched().is_empty());
                answers.push(answer);
            }
            if !hidden.is_empty() {
                // A hidden target answers alike whether or not its alias names a LoRA it has.
                assert!(
                    answers.iter().all(|answer| answer == &answers[0]),
                    "{}: {answers:?}",
                    route.name
                );
            }
        }
    }
}

#[tokio::test]
async fn the_listing_and_the_dry_run_show_the_lora_an_alias_selects() {
    let mut gateway = gateway(|model| format!("default:/{model}?lora=v8")).await;
    let state = Arc::get_mut(&mut gateway.state).unwrap();
    Arc::get_mut(&mut state.config)
        .unwrap()
        .published_model_aliases = ["public/encoder", "plain", "broken"]
        .map(String::from)
        .into();
    gateway.add_model_alias("plain", "acme/encoder");
    gateway.add_model_alias("broken", "acme/encoder?lora=missing");
    let get = |method: &str, path: &str, body: Value| {
        let router = create_router(
            Arc::clone(&gateway.state),
            Arc::clone(&gateway.state.config),
        );
        let request = Request::builder()
            .method(method)
            .uri(path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        async move {
            let response = router.oneshot(request).await.unwrap();
            let status = response.status();
            let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            (status, serde_json::from_slice::<Value>(&body).unwrap())
        }
    };

    let (_, encoder) = get("GET", "/v1/models/acme/encoder", Value::Null).await;
    let (_, reranker) = get("GET", "/v1/models/acme/reranker", Value::Null).await;
    let (_, resolved) = get(
        "POST",
        "/v1/configs/resolve",
        json!({"model": "public/encoder"}),
    )
    .await;
    let (_, plain) = get("POST", "/v1/configs/resolve", json!({"model": "plain"})).await;
    let (broken, _) = get("POST", "/v1/configs/resolve", json!({"model": "broken"})).await;

    assert_eq!(encoder["aliases"], json!(["plain", "public/encoder"]));
    assert_eq!(encoder["alias_loras"], json!({"public/encoder": "v8"}));
    assert_eq!(reranker["aliases"], json!([]));
    assert!(reranker.get("alias_loras").is_none());
    assert_eq!(
        (&resolved["model"], &resolved["lora"]),
        (&json!("acme/encoder"), &json!("v8"))
    );
    assert!(plain.get("lora").is_none());
    assert_eq!(broken, StatusCode::NOT_FOUND);
}

/// A gateway that predates the LoRA form looks the whole target up as a model
/// id. No registry id can match it.
#[tokio::test]
async fn the_whole_target_names_no_model() {
    let gateway = gateway(|model| model.to_string()).await;
    for target in ["acme/encoder?lora=v8", "acme__encoder?lora=v8"] {
        assert_eq!(
            gateway
                .state
                .model_registry
                .resolve_canonical_model_name(target),
            None
        );
    }
}

#[tokio::test]
async fn a_profile_option_without_the_pinned_lora_is_refused() {
    let encoder = model(
        "acme/encoder",
        "tasks:\n  encode:\n    dense:\n      dim: 2",
        "bert_flash:BertFlashAdapter",
        "",
    ) + "  other:\n    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter\n    max_batch_tokens: 8192\n";
    let mut gateway = TestGateway::new(&[&encoder]).await;
    gateway.add_model_alias("public/encoder", "acme/encoder?lora=v8");
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &["acme/encoder"])
        .await;
    let routes = routes();
    let encode = routes.iter().find(|route| route.name == "encode").unwrap();
    for (profile, status) in [
        ("default", StatusCode::OK),
        ("other", StatusCode::BAD_REQUEST),
    ] {
        let body = set(
            &encode.body,
            &["params", "options", "profile"],
            json!(profile),
        );
        let (got, answer) = send(&gateway, encode, &body).await;
        assert_eq!(got, status, "{profile}");
        assert!(!answer.contains("v8"), "{answer}");
    }
    assert_eq!(selected(&gateway), [Some("v8".to_string())]);
}

/// A served name that is the source of the pinned LoRA would select other weights.
#[tokio::test]
async fn a_profile_that_serves_other_weights_under_the_pinned_source_is_refused() {
    let shadowing = "{v8: acme/lora-v8, acme/lora-v8: acme/lora-v7}";
    let plain = models().remove(0);
    let own = plain.replace(
        &format!(
            "{{v7: acme/lora-v7, v8: {{id: acme/lora-v8, revision: {}}}}}",
            "a".repeat(40)
        ),
        shadowing,
    );
    assert_ne!(own, plain);
    let other = format!("{plain}  other:\n    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter\n    max_batch_tokens: 8192\n    adapter_options:\n      loadtime:\n        lora_paths: {shadowing}\n");
    let own_and_clean = format!("{own}  clean:\n    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter\n    max_batch_tokens: 8192\n    adapter_options:\n      loadtime:\n        lora_paths: {{v8: acme/lora-v8}}\n");
    for (encoder, options) in [
        (own, json!({})),
        (own_and_clean, json!({"profile": "clean"})),
        (other, json!({"profile": "other"})),
    ] {
        let mut gateway = TestGateway::new(&[&encoder]).await;
        gateway.add_model_alias("public/encoder", "acme/encoder?lora=v8");
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/encoder"])
            .await;
        let routes = routes();
        let encode = routes.iter().find(|route| route.name == "encode").unwrap();
        let mut body = encode.body.clone();
        body["params"] = json!({"options": options});
        let (status, answer) = send(&gateway, encode, &body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{options}: {answer}");
        assert!(!answer.contains("lora-v"), "{answer}");
        assert!(gateway.dispatcher.dispatched().is_empty());
    }
}

/// The pinned name is the served name of one LoRA and the id of another one.
#[tokio::test]
async fn an_alias_whose_lora_name_stands_for_two_loras_is_refused() {
    let declared = format!(
        "{{v7: acme/lora-v7, v8: {{id: acme/lora-v8, revision: {}}}}}",
        "a".repeat(40)
    );
    let models = models();
    for (name, model, paths, lora, expected) in [
        (
            "encode",
            "encoder",
            "{v8: acme/lora-v8, acme/lora-v8: acme/lora-v7}",
            "acme/lora-v8",
            None,
        ),
        (
            "encode",
            "encoder",
            "{v8: acme/lora-v8, acme/lora-v8: acme/lora-v8}",
            "acme/lora-v8",
            Some("v8"),
        ),
        (
            "systemone",
            "decide",
            "{v8: acme/lora-v8, acme/lora-v8: acme/lora-v7}",
            "acme/lora-v8",
            None,
        ),
        ("generate", "chat", "{v8: acme/lora-v8, v9: v8}", "v8", None),
    ] {
        let index = MODELS.iter().position(|name| *name == model).unwrap();
        let config = models[index].replace(&declared, paths);
        assert_ne!(config, models[index]);
        let id = format!("acme/{model}");
        let mut gateway = TestGateway::new(&[&config]).await;
        gateway.add_model_alias(&format!("public/{model}"), &format!("{id}?lora={lora}"));
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &[&id])
            .await;
        let routes = routes();
        let route = routes.iter().find(|route| route.name == name).unwrap();
        let (status, answer) = send(&gateway, route, &route.body).await;
        let case = format!("{name} {paths}: {answer}");
        if expected.is_none() {
            let refused = if name == "systemone" { 422 } else { 400 };
            assert_eq!(status, refused, "{case}");
            assert!(answer.contains("stands for two adapters"), "{case}");
            assert!(!answer.contains("lora-v"), "{case}");
        }
        let expected: Vec<_> = expected.iter().map(|lora| Some(lora.to_string())).collect();
        assert_eq!(selected(&gateway), expected, "{case}");
    }
}

/// A cold lane must not turn the ambiguity refusal into provisioning demand.
#[tokio::test]
async fn completions_refuses_an_ambiguous_alias_before_cold_lane_demand() {
    let declared = format!(
        "{{v7: acme/lora-v7, v8: {{id: acme/lora-v8, revision: {}}}}}",
        "a".repeat(40)
    );
    let models = models();
    let index = MODELS.iter().position(|name| *name == "chat").unwrap();
    let config = models[index].replace(&declared, "{v8: acme/lora-v8, v9: v8}");
    assert_ne!(config, models[index]);
    let routes = routes();

    for name in ["completions", "streamed completions"] {
        let mut gateway = TestGateway::new(&[&config]).await;
        gateway.add_model_alias("public/chat", "acme/chat?lora=v8");
        let route = routes.iter().find(|route| route.name == name).unwrap();

        let (status, answer) = send(&gateway, route, &route.body).await;

        assert_eq!(status, StatusCode::BAD_REQUEST, "{name}: {answer}");
        assert!(answer.contains("stands for two adapters"), "{answer}");
        assert!(
            gateway.state.demand_tracker.active_lanes().is_empty(),
            "{name} recorded cold-lane demand"
        );
        assert!(gateway.dispatcher.dispatched().is_empty(), "{name}");
    }
}

/// `renamed` has the weights of `v8` as `eight`, and other weights as `v8`.
#[tokio::test]
async fn a_caller_names_the_pinned_lora_as_the_profile_it_selects_does() {
    let encoder = models().remove(0)
        + "  renamed:\n    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter\n    max_batch_tokens: 8192\n    adapter_options:\n      loadtime:\n        lora_paths: {eight: acme/lora-v8, v8: acme/lora-v7}\n";
    let mut gateway = TestGateway::new(&[&encoder]).await;
    gateway.add_model_alias("public/encoder", "acme/encoder?lora=v8");
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &["acme/encoder"])
        .await;
    let routes = routes();
    let encode = routes.iter().find(|route| route.name == "encode").unwrap();
    for (options, status) in [
        (
            json!({"profile": "renamed", "lora": "eight"}),
            StatusCode::OK,
        ),
        (
            json!({"profile": "renamed", "lora": "acme/lora-v8"}),
            StatusCode::OK,
        ),
        (
            json!({"profile": "renamed", "lora": "v8"}),
            StatusCode::BAD_REQUEST,
        ),
        (json!({"lora": "eight"}), StatusCode::BAD_REQUEST),
    ] {
        let mut body = encode.body.clone();
        body["params"] = json!({"options": options});
        let (got, answer) = send(&gateway, encode, &body).await;
        assert_eq!(got, status, "{options}: {answer}");
    }
    assert_eq!(selected(&gateway), vec![Some("v8".to_string()); 2]);
}

/// A LoRA alias on a generation model whose grammars another profile serves.
#[tokio::test]
async fn a_constrained_generation_keeps_the_pinned_weights_or_is_refused() {
    let profile = |body: &str| format!("  nospec:\n{body}");
    let own = |paths: &str| {
        profile(&format!("    adapter_path: sie_server.adapters.sglang:SGLangAdapter\n    max_batch_tokens: 8192\n    adapter_options:\n      loadtime:\n        lora_paths: {paths}\n"))
    };
    for (nospec, served) in [
        (
            profile("    extends: default\n    max_batch_tokens: 4096\n"),
            true,
        ),
        (own("{v8: acme/lora-v8}"), true),
        (own("{v8: acme/other}"), false),
        (own("{v7: acme/lora-v7}"), false),
    ] {
        let chat = model(
            "acme/chat",
            "tasks:\n  generate:\n    grammar_profile: nospec\n    capabilities:\n      grammar: [json_schema]",
            "sglang:SGLangAdapter",
            "",
        ) + &nospec;
        let mut gateway = TestGateway::new(&[&chat]).await;
        gateway.add_model_alias("public/chat", "acme/chat?lora=v8");
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/chat", "acme/chat:nospec"])
            .await;
        let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}});
        let routes = routes();
        for (name, field, value) in [
            (
                "chat",
                "response_format",
                json!({"type": "json_schema", "json_schema": {"name": "a", "schema": schema}}),
            ),
            ("generate", "grammar", json!({"json_schema": schema})),
        ] {
            let route = routes.iter().find(|route| route.name == name).unwrap();
            let (status, answer) = send(&gateway, route, &set(&route.body, &[field], value)).await;
            if served {
                assert_eq!(status, StatusCode::OK, "{name} {nospec}: {answer}");
            } else {
                assert_eq!(status, StatusCode::BAD_REQUEST, "{name} {nospec}: {answer}");
                assert!(
                    answer
                        .contains("which the profile that would serve this request does not have")
                        && !answer.contains("v8"),
                    "{answer}"
                );
            }
        }
        let expected = if served { 2 } else { 0 };
        assert_eq!(selected(&gateway), vec![Some("v8".to_string()); expected]);
        assert!(gateway
            .dispatcher
            .dispatched()
            .iter()
            .all(|work| work.model == "acme/chat:nospec"));
    }
}

#[tokio::test]
async fn an_alias_to_a_profile_that_inherits_its_loras_is_served() {
    let chat = model(
        "acme/chat",
        "tasks:\n  generate: {}",
        "sglang:SGLangAdapter",
        "",
    ) + "  same:\n    extends: default\n    max_batch_tokens: 4096\n";
    let mut gateway = TestGateway::new(&[&chat]).await;
    gateway.add_model_alias("public/chat", "acme/chat:same?lora=v8");
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &["acme/chat:same"])
        .await;
    for route in routes()
        .iter()
        .filter(|route| route.body.get("stream").is_some())
    {
        let (status, answer) = send(&gateway, route, &route.body).await;
        assert_eq!(status, StatusCode::OK, "{}: {answer}", route.name);
    }
    assert!(selected(&gateway)
        .iter()
        .all(|lora| lora.as_deref() == Some("v8")));
}

/// `nospec`, which serves the grammars, also has the weights of `v8` as `eight`,
/// and other weights under the name `also`.
#[tokio::test]
async fn a_caller_names_the_pinned_lora_as_the_grammar_profile_does() {
    let chat = "sie_id: acme/chat\nhf_id: acme/chat\ntasks:\n  generate:\n    grammar_profile: nospec\n    capabilities:\n      grammar: [json_schema]\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sglang:SGLangAdapter\n    max_batch_tokens: 8192\n    adapter_options:\n      loadtime:\n        lora_paths: {v8: acme/lora-v8, also: acme/lora-v8}\n  nospec:\n    adapter_path: sie_server.adapters.sglang:SGLangAdapter\n    max_batch_tokens: 8192\n    adapter_options:\n      loadtime:\n        lora_paths: {v8: acme/lora-v8, eight: acme/lora-v8, also: acme/lora-v7}\n";
    let mut gateway = TestGateway::new(&[chat]).await;
    gateway.add_model_alias("public/chat", "acme/chat?lora=v8");
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &["acme/chat", "acme/chat:nospec"])
        .await;
    let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}});
    let routes = routes();
    for (name, field, value) in [
        (
            "chat",
            "response_format",
            json!({"type": "json_schema", "json_schema": {"name": "a", "schema": schema}}),
        ),
        ("generate", "grammar", json!({"json_schema": schema})),
    ] {
        let route = routes.iter().find(|route| route.name == name).unwrap();
        for (lora, constrained, plain) in [
            ("v8", StatusCode::OK, StatusCode::OK),
            ("eight", StatusCode::OK, StatusCode::BAD_REQUEST),
            ("also", StatusCode::BAD_REQUEST, StatusCode::OK),
        ] {
            let body = set(&route.body, &["lora_adapter"], json!(lora));
            let (status, answer) = send(&gateway, route, &body).await;
            assert_eq!(status, plain, "{name} {lora}: {answer}");
            let body = set(&body, &[field], value.clone());
            let (status, answer) = send(&gateway, route, &body).await;
            assert_eq!(status, constrained, "{name} constrained {lora}: {answer}");
        }
    }
    assert_eq!(selected(&gateway), vec![Some("v8".to_string()); 8]);
}

/// `/v1/models` never shows where a LoRA comes from.
#[tokio::test]
async fn the_listing_names_a_lora_by_its_served_name_only() {
    let listed = "sie_id: acme/listed\nhf_id: acme/listed\ntasks:\n  encode:\n    dense:\n      dim: 2\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter\n    max_batch_tokens: 8192\n    adapter_options:\n      loadtime:\n        lora_paths: [acme/private-lora]\n";
    let encoder = models().remove(0);
    let mut gateway = TestGateway::new(&[&encoder, listed]).await;
    let state = Arc::get_mut(&mut gateway.state).unwrap();
    Arc::get_mut(&mut state.config)
        .unwrap()
        .published_model_aliases = ["by-id", "unnamed"].map(String::from).into();
    gateway.add_model_alias("by-id", "acme/encoder?lora=acme/lora-v8");
    gateway.add_model_alias("unnamed", "acme/listed?lora=acme/private-lora");
    let router = create_router(
        Arc::clone(&gateway.state),
        Arc::clone(&gateway.state.config),
    );
    let request = Request::get("/v1/models").body(Body::empty()).unwrap();
    let response = router.oneshot(request).await.unwrap();
    let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    let body = String::from_utf8(body.to_vec()).unwrap();

    assert!(body.contains(r#""alias_loras":{"by-id":"v8"}"#), "{body}");
    assert!(body.contains(r#""aliases":["unnamed"]"#), "{body}");
    assert!(
        !body.contains("private-lora") && !body.contains("lora-v8"),
        "{body}"
    );
}

/// A profile the target does not have, on a model and on a profile variant.
#[tokio::test]
async fn an_unknown_profile_option_reveals_neither_the_lora_nor_its_source() {
    let same = "  same:\n    extends: default\n    max_batch_tokens: 4096\n";
    for variant in ["", ":same"] {
        let models: Vec<String> = models()
            .iter()
            .map(|model| format!("{model}{same}"))
            .collect();
        let mut gateway =
            TestGateway::new(&models.iter().map(String::as_str).collect::<Vec<_>>()).await;
        let loaded = MODELS.map(|name| format!("acme/{name}{variant}"));
        for (name, model) in MODELS.iter().zip(&loaded) {
            gateway.add_model_alias(&format!("public/{name}"), &format!("{model}?lora=v8"));
        }
        gateway
            .add_verified_worker(
                "local-1",
                LOCAL_LANE,
                &loaded.each_ref().map(String::as_str),
            )
            .await;
        for route in routes() {
            let path: &[&str] = match route.name {
                "encode" | "extract" => &["params", "options", "profile"],
                "score" | "rerank v1" | "rerank v2" => &["options", "profile"],
                _ => continue,
            };
            for profile in ["missing", "", "same"] {
                if profile == "same" && variant.is_empty() {
                    continue;
                }
                let body = set(&route.body, path, json!(profile));
                let (status, answer) = send(&gateway, &route, &body).await;
                let case = format!("{} {variant} {profile:?}: {answer}", route.name);
                assert_eq!(status, StatusCode::BAD_REQUEST, "{case}");
                assert!(
                    !answer.contains("v8") && !answer.contains("acme/"),
                    "{case}"
                );
            }
        }
        assert!(gateway.dispatcher.dispatched().is_empty());
    }
}

/// A worker whose config lacks the LoRA repeats the source it was sent.
#[tokio::test]
async fn a_worker_error_does_not_reveal_the_source_of_the_lora() {
    let extracting = [
        "extract",
        "systemone",
        "decisions",
        "speech",
        "transcription",
    ];
    for route in routes()
        .iter()
        .filter(|route| extracting.iter().any(|name| route.name.ends_with(name)))
    {
        let gateway = gateway(|model| format!("{model}?lora=v8")).await;
        gateway.dispatcher.fail_extract_items(
            "INVALID_INPUT",
            "'options.lora' must name a declared LoRA; 'acme/lora-v8' is not one of them.",
        );
        let (_, answer) = send(&gateway, route, &route.body).await;
        assert_eq!(gateway.dispatcher.dispatched().len(), 1, "{}", route.name);
        assert!(!answer.contains("lora-v8"), "{}: {answer}", route.name);
    }
}

#[test]
fn a_worker_error_about_the_alias_lora_reads_naturally() {
    for (error, expected) in [
        (
            "LoRA 'acme/lora-v8' failed to load on model 'acme/m': its weights do not fit this model",
            "The alias's LoRA adapter failed to load on model 'acme/m': its weights do not fit this model",
        ),
        (
            "'options.lora' must name a declared LoRA; 'acme/lora-v8' is not one of them.",
            "'options.lora' must name a declared LoRA; the alias's LoRA adapter is not one of them.",
        ),
        (
            "cannot read acme/lora-v8",
            "cannot read the alias's LoRA adapter",
        ),
    ] {
        assert_eq!(hide_alias_lora_source(error, "acme/lora-v8"), expected);
    }
}

/// An alias from the environment has passed no check, so the gateway reports
/// at start the ones it refuses, and no other.
#[tokio::test]
async fn an_environment_alias_is_reported_exactly_when_its_requests_are_refused() {
    let crossed = "sie_id: acme/crossed\nhf_id: acme/crossed\ntasks:\n  encode:\n    dense:\n      dim: 2\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter\n    max_batch_tokens: 8192\n    adapter_options:\n      loadtime:\n        lora_paths: {v8: acme/a, acme/a: acme/b}\n";
    let mut models = models();
    models.push(crossed.to_string());
    models.push(
        crossed
            .replace("acme/crossed", "acme/crossed-chat")
            .replace("encode:\n    dense:\n      dim: 2", "generate: {}")
            .replace("bert_flash:BertFlashAdapter", "sglang:SGLangAdapter"),
    );
    let mut gateway =
        TestGateway::new(&models.iter().map(String::as_str).collect::<Vec<_>>()).await;
    // (alias, target, the reason it is reported for)
    let encoder_aliases = [
        ("encoder-plain", "acme/encoder", None),
        ("encoder-served", "default:/acme/encoder?lora=v8", None),
        ("encoder-source", "acme/encoder?lora=acme/lora-v8", None),
        (
            "encoder-typo",
            "acme/encodr",
            Some("Model not found: acme/encodr"),
        ),
        (
            "encoder-profile",
            "acme/encoder:fast?lora=v8",
            Some("Model not found: acme/encoder:fast"),
        ),
        (
            "encoder-bundle",
            "elsewhere:/acme/encoder",
            Some("Bundle 'elsewhere' does not support model 'acme/encoder'"),
        ),
        (
            "encoder-lora",
            "acme/encoder?lora=v9",
            Some("model 'acme/encoder' declares no LoRA 'v9'"),
        ),
        (
            "encoder-crossed",
            "acme/crossed?lora=v8",
            Some("is also the served name of another LoRA"),
        ),
        (
            "encoder-ambiguous",
            "acme/crossed?lora=acme/a",
            Some("'acme/a' is the served name of one LoRA and the source of another"),
        ),
    ];
    let chat_aliases = [
        ("chat-plain", "acme/chat", None),
        ("chat-served", "acme/chat?lora=v8", None),
        (
            "chat-source",
            "acme/chat?lora=acme/lora-v8",
            Some("selects a LoRA by its served name in lora_paths; 'acme/lora-v8' is not one"),
        ),
        ("chat-crossed", "acme/crossed-chat?lora=v8", None),
        (
            "chat-ambiguous",
            "acme/crossed-chat?lora=acme/a",
            Some("'acme/a' is the served name of one LoRA and the source of another"),
        ),
    ];
    for (alias, target, _) in encoder_aliases.iter().chain(&chat_aliases) {
        gateway.add_model_alias(alias, target);
    }
    let state = Arc::get_mut(&mut gateway.state).unwrap();
    Arc::get_mut(&mut state.config)
        .unwrap()
        .published_model_aliases = encoder_aliases
        .iter()
        .chain(&chat_aliases)
        .map(|(alias, ..)| alias.to_string())
        .collect();
    // A built-in alias is not the operator's, whether or not its model is served.
    gateway.add_model_alias("code", "acme/not-in-this-catalog");
    gateway
        .add_verified_worker(
            "local-1",
            LOCAL_LANE,
            &[
                "acme/encoder",
                "acme/crossed",
                "acme/chat",
                "acme/crossed-chat",
            ],
        )
        .await;

    let reported = refused_environment_aliases(&gateway.state);
    let names: Vec<&str> = reported.iter().map(|alias| alias.alias.as_str()).collect();
    assert!(names.is_sorted(), "{names:?}");
    let routes = routes();
    let route = |name: &str| routes.iter().find(|route| route.name == name).unwrap();
    for (aliases, route) in [
        (&encoder_aliases[..], route("embeddings")),
        (&chat_aliases[..], route("chat")),
    ] {
        for (alias, target, reason) in aliases {
            let before = gateway.dispatcher.dispatched().len();
            let body = set(&route.body, &["model"], json!(alias));
            let (status, answer) = send(&gateway, route, &body).await;
            let dispatched = gateway.dispatcher.dispatched().len() > before;
            assert_eq!(dispatched, reason.is_none(), "{alias} {status}: {answer}");
            let found = reported.iter().find(|refused| refused.alias == *alias);
            assert_eq!(found.is_some(), reason.is_some(), "{alias}: {found:?}");
            if let (Some(found), Some(reason)) = (found, reason) {
                assert_eq!(found.target, *target);
                assert!(found.reason.contains(reason), "{alias}: {}", found.reason);
            }
        }
    }
    assert!(!names.contains(&"code"), "{names:?}");
}

/// An alias that `sie-config` sends takes the place of the operator's.
#[tokio::test]
async fn an_environment_alias_that_sie_config_replaced_is_not_reported() {
    let models = models();
    let mut gateway =
        TestGateway::new(&models.iter().map(String::as_str).collect::<Vec<_>>()).await;
    let aliases = ["replaced", "kept"];
    for alias in aliases {
        gateway.add_model_alias(alias, "acme/typo");
    }
    let state = Arc::get_mut(&mut gateway.state).unwrap();
    Arc::get_mut(&mut state.config)
        .unwrap()
        .published_model_aliases = aliases.map(str::to_string).into();
    let registry = &gateway.state.model_registry;
    let bundles = registry
        .list_bundles()
        .iter()
        .filter_map(|bundle| registry.get_bundle_info(bundle))
        .collect();
    let configs = models
        .iter()
        .map(|model| serde_saphyr::from_str(model).unwrap())
        .collect();
    registry
        .replace_authoritative_surface_if_current(
            &registry.capture_generation(),
            bundles,
            configs,
            AuthoritativeHashes::default(),
            [("replaced".to_string(), "acme/encoder".to_string())].into(),
            AdapterSurfaces::new(),
        )
        .unwrap();

    let reported = refused_environment_aliases(&gateway.state);

    let names: Vec<&str> = reported.iter().map(|alias| alias.alias.as_str()).collect();
    assert_eq!(names, ["kept"]);
}

/// Before any model config has arrived every alias looks unknown.
#[tokio::test]
async fn no_environment_alias_is_reported_while_the_gateway_knows_no_model() {
    let mut gateway = TestGateway::new(&[]).await;
    gateway.add_model_alias("early", "acme/encoder");
    let state = Arc::get_mut(&mut gateway.state).unwrap();
    Arc::get_mut(&mut state.config)
        .unwrap()
        .published_model_aliases = ["early".to_string()].into();
    assert_eq!(refused_environment_aliases(&gateway.state), []);
}
