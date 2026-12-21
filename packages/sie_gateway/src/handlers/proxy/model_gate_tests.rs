//! Pins the model gate on the three entry points that decide whether a
//! caller may use a model: a native operation (`/v1/encode/{model}`), an
//! OpenAI-compatible body model (`/v1/chat/completions`) and the model
//! listing (`/v1/models`, `/v1/models/{model}`).
//!
//! The gate runs in one order. A model the caller cannot see is answered
//! exactly like a model that does not exist. A visible model the deployment
//! refuses gets the policy's own response. Only a visible, unrefused sealed
//! model reaches its sealed lane. The rows also pin both invalid-pool bodies
//! and the governed bundle-conflict body on the native and the compatible
//! path. The values are today's, so a refactor that changes one fails here.

use super::*;
use crate::handlers::models::{get_model, get_models};
use crate::handlers::test_support::{
    TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL, REMOTE_LANE,
};
use axum::body::to_bytes;
use axum::http::Method;

/// An encode model under the organization the caller cannot see.
const HIDDEN_ENCODE_MODEL: &str = "\
sie_id: org-9/embed
hf_id: org-9/embed
tasks:
  encode:
    dense:
      dim: 2
profiles:
  default:
    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter
    max_batch_tokens: 4096
";

/// A generation model under the organization the caller cannot see.
const HIDDEN_GENERATE_MODEL: &str = "\
sie_id: org-9/chat
hf_id: org-9/chat
tasks:
  generate: {}
profiles:
  default:
    adapter_path: sie_server.adapters.sglang:SGLangAdapter
    max_batch_tokens: 8192
";

/// A hidden model the deployment also refuses. Visibility decides first.
const HIDDEN_REFUSED_MODEL: &str = "\
sie_id: org-9/refused
hf_id: org-9/refused
tasks:
  encode:
    dense:
      dim: 2
  generate: {}
profiles:
  default:
    adapter_path: sie_server.adapters.sglang:SGLangAdapter
    max_batch_tokens: 8192
";

/// A visible model the deployment refuses.
const REFUSED_MODEL: &str = "\
sie_id: acme/refused
hf_id: acme/refused
tasks:
  encode:
    dense:
      dim: 2
  generate: {}
profiles:
  default:
    adapter_path: sie_server.adapters.sglang:SGLangAdapter
    max_batch_tokens: 8192
";

/// The organization this caller cannot see.
const HIDDEN_ORG: &str = "org-9/";
/// The organization whose models the policy serves from a sealed lane.
const SEALED_ORG: &str = "org-1/";
/// The lane a sealed model is served on. A deployment names its own sealed
/// lane. Here it is the test gateway's remote lane, which no catalog route
/// of an unregistered model can reach.
const SEALED_LANE: (&str, &str, &str) = REMOTE_LANE;
/// The status the refusal policy answers with.
const REFUSAL_STATUS: StatusCode = StatusCode::UNAVAILABLE_FOR_LEGAL_REASONS;

/// Hides one organization, refuses every id that ends in `/refused` and
/// seals one organization. Every id it is asked to refuse is recorded, so a
/// row can show that a hidden model never reaches the refusal. An `inert`
/// policy hides, refuses and seals nothing: the deployment that holds no
/// other tenant's model, against which a hidden model's answer is compared.
#[derive(Default)]
struct GatePolicy {
    inert: bool,
    refusal_asked: std::sync::Mutex<Vec<String>>,
    sealed_asked: std::sync::Mutex<Vec<String>>,
    generation: Option<BundleRoute>,
}

impl GatePolicy {
    fn refusal_asked(&self) -> Vec<String> {
        self.refusal_asked.lock().expect("refusal lock").clone()
    }

    fn sealed_asked(&self) -> Vec<String> {
        self.sealed_asked.lock().expect("sealed lock").clone()
    }
}

impl ModelAccessPolicy for GatePolicy {
    fn visible(&self, resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        self.inert || !resolved_model.starts_with(HIDDEN_ORG)
    }

    fn serving_refusal(
        &self,
        resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<Response> {
        self.refusal_asked
            .lock()
            .expect("refusal lock")
            .push(resolved_model.to_string());
        (!self.inert && resolved_model.ends_with("/refused"))
            .then(|| (REFUSAL_STATUS, Json(json!({"refused": resolved_model}))).into_response())
    }

    fn sealed_route(
        &self,
        resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<crate::server::SealedRoute> {
        self.sealed_asked
            .lock()
            .expect("sealed lock")
            .push(resolved_model.to_string());
        let (pool, machine_profile, bundle) = SEALED_LANE;
        (!self.inert && resolved_model.starts_with(SEALED_ORG)).then(|| {
            crate::server::SealedRoute {
                engine: "sealed".to_string(),
                bundle: bundle.to_string(),
                pool: pool.to_string(),
                machine_profile: machine_profile.to_string(),
            }
        })
    }

    fn generation_route_policy(&self) -> Option<&dyn crate::server::GenerationRoutePolicy> {
        self.generation
            .as_ref()
            .map(|route| route as &dyn crate::server::GenerationRoutePolicy)
    }
}

/// Governs generation of `acme/chat` on the `remote` bundle, so an explicit
/// `default` override, which the registry accepts, disagrees with it.
struct BundleRoute;

impl crate::server::GenerationRoutePolicy for BundleRoute {
    fn resolve(
        &self,
        customer_model: &str,
        _intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        (customer_model == "acme/chat").then(|| GovernedGenerationRoute {
            model: "acme/chat".to_string(),
            bundle: "remote".to_string(),
            pool: "default".to_string(),
            machine_profile: "l4".to_string(),
        })
    }
}

const VISIBLE_MODELS: [&str; 3] = [LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL, REFUSED_MODEL];
const HIDDEN_MODELS: [&str; 3] = [
    HIDDEN_ENCODE_MODEL,
    HIDDEN_GENERATE_MODEL,
    HIDDEN_REFUSED_MODEL,
];

/// A gateway holding the visible models, and the hidden ones when
/// `with_hidden` is set, behind a fresh [`GatePolicy`].
async fn gateway(with_hidden: bool, policy: GatePolicy) -> (TestGateway, Arc<GatePolicy>) {
    let mut models = VISIBLE_MODELS.to_vec();
    if with_hidden {
        models.extend(HIDDEN_MODELS);
    }
    let mut gateway = TestGateway::new(&models).await;
    let policy = Arc::new(policy);
    gateway.install_policy(Arc::clone(&policy) as Arc<dyn ModelAccessPolicy>);
    gateway.set_request_timeout(0.2);
    (gateway, policy)
}

/// One HTTP answer: status, content type and the exact body bytes.
#[derive(Debug, PartialEq, Eq)]
struct Answer {
    status: StatusCode,
    content_type: Option<String>,
    body: String,
}

impl Answer {
    async fn of(response: Response) -> Self {
        let status = response.status();
        let content_type = response
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .map(|value| value.to_str().expect("content type").to_string());
        let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
        Self {
            status,
            content_type,
            body: String::from_utf8(bytes.to_vec()).expect("utf8 body"),
        }
    }

    fn json(&self) -> Value {
        serde_json::from_str(&self.body).expect("json body")
    }
}

fn post(uri: &str, headers: &[(&str, &str)], body: &Value) -> Request {
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    builder
        .body(Body::from(serde_json::to_vec(body).expect("body")))
        .expect("request")
}

fn get(uri: &str) -> Request {
    Request::builder()
        .method(Method::GET)
        .uri(uri)
        .body(Body::empty())
        .expect("request")
}

async fn encode(gateway: &TestGateway, model: &str, headers: &[(&str, &str)]) -> Answer {
    let request = post(
        &format!("/v1/encode/{model}"),
        headers,
        &json!({"items": [{"text": "hello"}]}),
    );
    Answer::of(
        proxy_request(State(Arc::clone(&gateway.state)), request, "encode")
            .await
            .into_response(),
    )
    .await
}

async fn generate(gateway: &TestGateway, model: &str, headers: &[(&str, &str)]) -> Answer {
    let request = post(
        &format!("/v1/generate/{model}"),
        headers,
        &json!({"prompt": "hello", "max_new_tokens": 4}),
    );
    Answer::of(
        proxy_request(State(Arc::clone(&gateway.state)), request, "generate")
            .await
            .into_response(),
    )
    .await
}

async fn chat(gateway: &TestGateway, model: &str, headers: &[(&str, &str)]) -> Answer {
    let request = post(
        "/v1/chat/completions",
        headers,
        &json!({
            "model": model,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        }),
    );
    Answer::of(proxy_chat(State(Arc::clone(&gateway.state)), request).await).await
}

async fn model_info(gateway: &TestGateway, model: &str) -> Answer {
    Answer::of(
        get_model(
            axum::extract::Path(model.to_string()),
            State(Arc::clone(&gateway.state)),
            get(&format!("/v1/models/{model}")),
        )
        .await,
    )
    .await
}

async fn model_list(gateway: &TestGateway) -> Answer {
    Answer::of(
        get_models(State(Arc::clone(&gateway.state)), get("/v1/models"))
            .await
            .into_response(),
    )
    .await
}

/// A hidden model and an absent one get one answer on every entry point:
/// the same status, content type and body bytes. The absent answer comes
/// from the same request to a deployment that does not hold the model and
/// hides nothing, so it is the unknown-model answer.
#[tokio::test]
async fn a_hidden_model_is_answered_byte_for_byte_like_an_absent_one() {
    let (holds, holds_policy) = gateway(true, GatePolicy::default()).await;
    let inert = GatePolicy {
        inert: true,
        ..GatePolicy::default()
    };
    let (lacks, lacks_policy) = gateway(false, inert).await;

    for model in ["org-9/embed", "org-9/refused"] {
        let hidden = encode(&holds, model, &[]).await;
        assert_eq!(hidden.status, StatusCode::NOT_FOUND, "encode {model}");
        assert_eq!(hidden.json()["detail"]["code"], err_code::MODEL_NOT_FOUND);
        assert_eq!(hidden, encode(&lacks, model, &[]).await, "encode {model}");
    }
    for model in ["org-9/chat", "org-9/refused"] {
        let hidden = chat(&holds, model, &[]).await;
        assert_eq!(hidden.status, StatusCode::NOT_FOUND, "chat {model}");
        assert_eq!(hidden.json()["error"]["code"], oai_code::MODEL_NOT_FOUND);
        assert_eq!(hidden, chat(&lacks, model, &[]).await, "chat {model}");
    }
    for model in ["org-9/embed", "org-9/chat", "org-9/refused"] {
        let hidden = model_info(&holds, model).await;
        assert_eq!(hidden.status, StatusCode::NOT_FOUND, "model {model}");
        assert_eq!(hidden, model_info(&lacks, model).await, "model {model}");
    }
    // The listing is compared as JSON: the order of a model's profiles
    // differs between two gateways even when both hold the same models.
    let listing = model_list(&holds).await;
    assert_eq!(listing.status, StatusCode::OK);
    assert!(!listing.body.contains(HIDDEN_ORG), "{}", listing.body);
    let absent = model_list(&lacks).await;
    assert_eq!(
        (listing.status, listing.content_type.clone(), listing.json()),
        (absent.status, absent.content_type.clone(), absent.json())
    );

    assert!(
        holds_policy
            .refusal_asked()
            .iter()
            .all(|asked| !asked.starts_with(HIDDEN_ORG)),
        "a hidden model reached the serving refusal: {:?}",
        holds_policy.refusal_asked()
    );
    assert!(holds.dispatcher.dispatched().is_empty());
    // The absent answers came from past the gate, from the unknown-model arm.
    assert!(!lacks_policy.refusal_asked().is_empty());
}

/// A visible model the deployment refuses gets the policy's whole response
/// on the native and the compatible path, before any lane is chosen. The
/// model listing does not consult the refusal: the model is listed and
/// described like any other.
#[tokio::test]
async fn a_refused_model_gets_the_policys_response() {
    let (gateway, policy) = gateway(true, GatePolicy::default()).await;
    let expected = Answer {
        status: REFUSAL_STATUS,
        content_type: Some("application/json".to_string()),
        body: r#"{"refused":"acme/refused"}"#.to_string(),
    };

    assert_eq!(encode(&gateway, "acme/refused", &[]).await, expected);
    assert_eq!(chat(&gateway, "acme/refused", &[]).await, expected);
    assert_eq!(
        policy.refusal_asked(),
        vec!["acme/refused".to_string(), "acme/refused".to_string()]
    );
    assert!(gateway.dispatcher.dispatched().is_empty());

    let info = model_info(&gateway, "acme/refused").await;
    assert_eq!(info.status, StatusCode::OK, "{}", info.body);
    assert_eq!(info.json()["name"], "acme/refused");
    let listing = model_list(&gateway).await.json();
    assert!(
        listing["data"]
            .as_array()
            .expect("data")
            .iter()
            .any(|model| model["id"] == "acme/refused"),
        "{listing}"
    );
}

/// The refusal is asked before the sealed route. A sealed model that is
/// also refused gets the refusal and never reaches its lane.
#[tokio::test]
async fn a_refused_sealed_model_never_reaches_its_lane() {
    let (gateway, policy) = gateway(true, GatePolicy::default()).await;
    let expected = Answer {
        status: REFUSAL_STATUS,
        content_type: Some("application/json".to_string()),
        body: r#"{"refused":"org-1/refused"}"#.to_string(),
    };

    assert_eq!(encode(&gateway, "org-1/refused", &[]).await, expected);
    assert_eq!(chat(&gateway, "org-1/refused", &[]).await, expected);
    assert!(
        policy.sealed_asked().is_empty(),
        "{:?}",
        policy.sealed_asked()
    );
    assert!(gateway.dispatcher.dispatched().is_empty());
}

/// A visible, unrefused sealed model goes to its sealed lane on the native
/// and the compatible path.
#[tokio::test]
async fn a_sealed_model_goes_to_its_sealed_lane() {
    let (gateway, policy) = gateway(true, GatePolicy::default()).await;

    gateway
        .add_verified_worker("sealed-worker", SEALED_LANE, &["org-1/custom"])
        .await;

    let native = encode(&gateway, "org-1/custom", &[]).await;
    assert_eq!(native.status, StatusCode::OK, "{}", native.body);
    let compatible = chat(&gateway, "org-1/custom", &[]).await;
    assert_eq!(compatible.status, StatusCode::OK, "{}", compatible.body);

    let lanes: Vec<(String, String, String, String, String)> = gateway
        .dispatcher
        .dispatched()
        .into_iter()
        .map(|work| {
            (
                work.endpoint,
                work.pool,
                work.machine_profile,
                work.bundle,
                work.model,
            )
        })
        .collect();
    let (pool, machine_profile, bundle) = SEALED_LANE;
    let sealed = |endpoint: &str| {
        (
            endpoint.to_string(),
            pool.to_string(),
            machine_profile.to_string(),
            bundle.to_string(),
            "org-1/custom".to_string(),
        )
    };
    assert_eq!(lanes, vec![sealed("encode"), sealed("generate")]);
    // The engine is the dispatcher's sealed-lane discriminator, so it is
    // pinned on its own, apart from the lane fields.
    assert_eq!(gateway.dispatcher.engines(), vec!["sealed", "sealed"]);
    assert_eq!(
        policy.refusal_asked(),
        vec!["org-1/custom".to_string(), "org-1/custom".to_string()]
    );
}

/// An invalid `X-SIE-Pool` header is refused on both paths. The native
/// OpenAI-shaped body names the parameter `pool` and the compatible body
/// names it `X-SIE-Pool`. The native encode body carries no parameter.
#[tokio::test]
async fn an_invalid_pool_is_refused_with_each_paths_body() {
    let (gateway, _) = gateway(true, GatePolicy::default()).await;
    let invalid = [("X-SIE-Pool", "not a pool")];

    let native = encode(&gateway, "acme/local", &invalid).await;
    assert_eq!(native.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        native.json(),
        json!({
            "detail": {
                "code": "INVALID_REQUEST",
                "message": "Invalid pool name: only [A-Za-z0-9_-] are allowed (max 128 chars)",
            }
        })
    );

    let native = generate(&gateway, "acme/chat", &invalid).await;
    assert_eq!(native.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        native.json(),
        json!({
            "error": {
                "message": "Invalid pool name: only [A-Za-z0-9_-] are allowed (max 128 chars)",
                "type": "invalid_request_error",
                "param": "pool",
                "code": "invalid_request",
            }
        })
    );

    let compatible = chat(&gateway, "acme/chat", &invalid).await;
    assert_eq!(compatible.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        compatible.json(),
        json!({
            "error": {
                "message": "Invalid pool name: only [A-Za-z0-9_-] are allowed (max 128 chars)",
                "type": "invalid_request_error",
                "param": "X-SIE-Pool",
                "code": "invalid_request",
            }
        })
    );
    assert!(gateway.dispatcher.dispatched().is_empty());
}

/// A bundle override that disagrees with the governed generation route is
/// refused with the same body on the native and the compatible path.
#[tokio::test]
async fn a_bundle_override_against_the_governed_route_is_refused_on_both_paths() {
    let policy = GatePolicy {
        generation: Some(BundleRoute),
        ..GatePolicy::default()
    };
    let (gateway, _) = gateway(true, policy).await;
    let expected = json!({
        "error": {
            "message": "Bundle override 'default' conflicts with the deployment route for this model",
            "type": "invalid_request_error",
            "param": "model",
            "code": "invalid_request",
        }
    });

    let native = generate(&gateway, "default:/acme/chat", &[]).await;
    assert_eq!(native.status, StatusCode::BAD_REQUEST, "{}", native.body);
    assert_eq!(native.json(), expected);

    let compatible = chat(&gateway, "default:/acme/chat", &[]).await;
    assert_eq!(
        compatible.status,
        StatusCode::BAD_REQUEST,
        "{}",
        compatible.body
    );
    assert_eq!(compatible.json(), expected);
    assert!(gateway.dispatcher.dispatched().is_empty());
}
