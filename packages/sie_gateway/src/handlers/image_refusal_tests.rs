//! The refusal of an image for a model that reads only text, on every route
//! that takes a chat image.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Extensions, Request, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use tower::ServiceExt;

use crate::handlers::test_support::{TestGateway, LOCAL_LANE, REMOTE_LANE};
use crate::observability::metrics::AdmissionOutcomeSlot;
use crate::server::{
    create_router, GenerationRequestIntent, GenerationRoutePolicy, GovernedGenerationRoute,
    ModelAccessPolicy,
};

const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
const PLAIN: &str = "Model 'acme/text' does not support image input";

fn model(id: &str, image: bool, task: &str) -> String {
    format!(
        "sie_id: {id}\nhf_id: {id}\ninputs:\n  text: true\n  image: {image}\ntasks:\n  {task}\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sglang:SGLangAdapter\n    max_batch_tokens: 8192\n"
    )
}

fn text_model() -> String {
    let lora = "    adapter_options:\n      loadtime:\n        lora_paths: {v8: acme/lora-v8}\n";
    model("acme/text", false, "generate: {}") + lora
}

fn vision_model(id: &str) -> String {
    model(id, true, "generate: {}")
}

async fn gateway(models: &[String]) -> TestGateway {
    TestGateway::new(&models.iter().map(String::as_str).collect::<Vec<_>>()).await
}

/// The message that refuses an image for `acme/text`, the same on every route
/// but for the content path that `/v1/messages` puts before it.
async fn refusal(gateway: &TestGateway) -> String {
    refusal_for(gateway, Caller("acme")).await
}

/// What `Policy` knows about the caller, as an edge records it on the request.
#[derive(Clone)]
struct Caller(&'static str);

async fn refusal_for(gateway: &TestGateway, caller: Caller) -> String {
    let url = format!("data:image/png;base64,{PNG}");
    let turn = |content: Value| json!([{"role": "user", "content": content}]);
    let routes = [
        (
            "/v1/chat/completions",
            json!({
                "model": "acme/text",
                "messages": turn(json!([{"type": "image_url", "image_url": {"url": url}}])),
            }),
            json!("messages"),
            "",
        ),
        (
            "/v1/responses",
            json!({
                "model": "acme/text",
                "input": turn(json!([{"type": "input_image", "image_url": url}])),
            }),
            json!("messages"),
            "",
        ),
        (
            "/v1/messages",
            json!({
                "model": "acme/text",
                "max_tokens": 16,
                "messages": turn(json!([{
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": PNG},
                }])),
            }),
            Value::Null,
            "messages.0.content.0.image: ",
        ),
        (
            "/v1/generate/acme__text",
            json!({
                "prompt": "What is this?",
                "max_new_tokens": 8,
                "images": [{"data": PNG, "format": "png"}],
            }),
            json!("images"),
            "",
        ),
    ];
    let mut messages = Vec::new();
    for (path, body, param, prefix) in routes {
        let request = Request::post(path)
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .extension(AdmissionOutcomeSlot::default())
            .extension(caller.clone())
            .body(Body::from(body.to_string()))
            .unwrap();
        let config = Arc::clone(&gateway.state.config);
        let router = create_router(Arc::clone(&gateway.state), config);
        let response = router.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
        let header = response.headers().get("x-sie-error-code").cloned();
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let error = serde_json::from_slice::<Value>(&body).unwrap()["error"].take();
        assert_eq!(error["type"], "invalid_request_error", "{path}: {error}");
        assert_eq!(error["param"], param, "{path}: {error}");
        // The Messages envelope has no code field.
        let code = header.as_ref().map(|code| code.to_str().unwrap());
        let code = error["code"].as_str().or(code);
        assert_eq!(code, Some("unsupported_field"), "{path}: {error}");
        let message = error["message"].as_str().unwrap();
        messages.push(message.strip_prefix(prefix).unwrap().to_string());
    }
    assert!(gateway.dispatcher.dispatched().is_empty());
    assert!(messages.iter().all(|m| *m == messages[0]), "{messages:?}");
    messages.swap_remove(0)
}

#[tokio::test]
async fn the_refusal_names_the_first_three_chat_models_that_read_images() {
    let mut models = vec![text_model()];
    models.extend(["acme/v-d", "acme/v-c", "acme/v-b", "acme/v-a"].map(vision_model));
    // A profile adds the variant `acme/v-a:fast`, which its base stands for.
    models[4].push_str("  fast:\n    extends: default\n");
    let message = refusal(&gateway(&models).await).await;
    let named = " Models that do: 'acme/v-a', 'acme/v-b', 'acme/v-c'.";
    assert_eq!(message, format!("{PLAIN}.{named}"));
}

#[tokio::test]
async fn the_refusal_names_only_models_that_chat_and_have_a_bundle_and_a_pool() {
    let no_bundle = vision_model("acme/no-bundle").replace("adapters.sglang", "adapters.absent");
    let models = [
        text_model(),
        model("acme/embed", true, "encode: {dense: {dim: 2}}"),
        model("acme/ocr", true, "extract: {}"),
        no_bundle,
        vision_model("acme/no-pool") + "pool: absent\n",
        vision_model("acme/vision"),
    ];
    for (models, hint) in [
        (&models[..], ". A model that does: 'acme/vision'."),
        (&models[..5], ""),
    ] {
        let mut gateway = gateway(models).await;
        gateway.add_model_alias("acme/alias", "acme/vision");
        assert_eq!(
            gateway.state.model_registry.list_models().len(),
            models.len()
        );
        assert_eq!(refusal(&gateway).await, format!("{PLAIN}{hint}"));
    }
}

/// Hides `acme/hidden`, shows a model of `other` to `other` only, refuses to serve
/// `acme/refused`, and governs generation with no route for `acme/no-route` and
/// with a route that a request refuses for each `acme/drifted-…`.
struct Policy;

impl ModelAccessPolicy for Policy {
    fn visible(&self, model: &str, ext: &Extensions) -> bool {
        let owner = ext
            .get::<Caller>()
            .is_some_and(|caller| caller.0 == "other");
        model != "acme/hidden" && (owner || !model.starts_with("other/"))
    }

    fn serving_refusal(&self, model: &str, ext: &Extensions) -> Option<Response> {
        // A refusal of a model the caller did not name must not be recorded.
        let probe = ext.get::<AdmissionOutcomeSlot>().is_none();
        assert!(probe || model == "acme/text", "{model}");
        (model == "acme/refused").then(|| StatusCode::FORBIDDEN.into_response())
    }

    fn generation_route_policy(&self) -> Option<&dyn GenerationRoutePolicy> {
        Some(self)
    }
}

impl GenerationRoutePolicy for Policy {
    fn resolve(&self, model: &str, _: GenerationRequestIntent) -> Option<GovernedGenerationRoute> {
        let (pool, machine_profile, bundle) = LOCAL_LANE;
        let mut route = GovernedGenerationRoute {
            model: model.to_string(),
            bundle: bundle.to_string(),
            pool: pool.to_string(),
            machine_profile: machine_profile.to_string(),
        };
        match model {
            "acme/no-route" => return None,
            "acme/drifted-model" => route.model = "acme/text".to_string(),
            "acme/drifted-bundle" => route.bundle = REMOTE_LANE.2.to_string(),
            "acme/drifted-machine" => route.machine_profile = "absent".to_string(),
            "acme/drifted-pool" => route.pool.clear(),
            _ => {}
        }
        Some(route)
    }
}

#[tokio::test]
async fn the_refusal_names_no_model_the_caller_cannot_use() {
    let profiles = "  fast:\n    extends: default\n  slow:\n    extends: default\n";
    let models = [
        text_model(),
        vision_model("acme/no-route"),
        vision_model("acme/refused"),
        vision_model("other/vision"),
        vision_model("acme/hidden"),
        vision_model("acme/hidden") + profiles,
    ];
    // One variant stands for a model whose base id is hidden.
    let variant = [&models[..4], &models[5..]].concat();
    for (models, hint) in [
        (&models[..5], ""),
        (&variant[..], ". A model that does: 'acme/hidden:fast'."),
    ] {
        let mut gateway = gateway(models).await;
        gateway.install_policy(Arc::new(Policy));
        assert_eq!(refusal(&gateway).await, format!("{PLAIN}{hint}"));
    }
}

#[tokio::test]
async fn the_refusal_names_no_model_whose_route_a_request_refuses() {
    for drifted in [
        "acme/drifted-model",
        "acme/drifted-bundle",
        "acme/drifted-machine",
        "acme/drifted-pool",
    ] {
        let models = [
            text_model(),
            vision_model(drifted),
            vision_model("acme/vision"),
        ];
        let mut gateway = gateway(&models).await;
        gateway.install_policy(Arc::new(Policy));
        let named = ". A model that does: 'acme/vision'.";
        assert_eq!(
            refusal(&gateway).await,
            format!("{PLAIN}{named}"),
            "{drifted}"
        );

        let body = json!({"model": drifted, "messages": [{"role": "user", "content": "Hi"}]});
        let request = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let config = Arc::clone(&gateway.state.config);
        let router = create_router(Arc::clone(&gateway.state), config);
        let response = router.oneshot(request).await.unwrap();
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "{drifted}"
        );
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let error = serde_json::from_slice::<Value>(&body).unwrap()["error"].take();
        let unavailable = "Generation route is unavailable for this deployment";
        assert_eq!(error["message"], unavailable, "{drifted}");
    }
}

#[tokio::test]
async fn the_refusal_names_a_private_model_to_its_owner_only() {
    let mut gateway = gateway(&[text_model(), vision_model("other/vision")]).await;
    gateway.install_policy(Arc::new(Policy));
    assert_eq!(refusal_for(&gateway, Caller("acme")).await, PLAIN);
    let named = ". A model that does: 'other/vision'.";
    assert_eq!(
        refusal_for(&gateway, Caller("other")).await,
        format!("{PLAIN}{named}")
    );
}
