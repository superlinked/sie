//! Pins the refusals that repeat a value the caller chose: a pool, machine
//! profile or engine header, or the bundle of a `bundle:/model` string. Each
//! row reaches one refusal and holds its status and message. A refusal
//! repeats at most the value's first 64 characters, as a model-not-found
//! message does.

use super::*;
use crate::handlers::test_support::{
    TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL, LOCAL_LANE,
};
use axum::body::to_bytes;
use axum::http::Method;

/// An encode model assigned to the pool `assigned`.
const ASSIGNED_MODEL: &str = "\
sie_id: acme/assigned
hf_id: acme/assigned
pool: assigned
tasks:
  encode:
    dense:
      dim: 2
profiles:
  default:
    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter
    max_batch_tokens: 4096
";

/// Governs generation of `acme/chat` on the local lane.
struct LocalRoute;

impl crate::server::GenerationRoutePolicy for LocalRoute {
    fn resolve(
        &self,
        customer_model: &str,
        _intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        let (pool, machine_profile, bundle) = LOCAL_LANE;
        (customer_model == "acme/chat").then(|| GovernedGenerationRoute {
            model: "acme/chat".to_string(),
            bundle: bundle.to_string(),
            pool: pool.to_string(),
            machine_profile: machine_profile.to_string(),
        })
    }

    fn resolve_remote(
        &self,
        _customer_model: &str,
        _intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        None
    }
}

struct Governs;

impl ModelAccessPolicy for Governs {
    fn visible(&self, _resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        true
    }

    fn generation_route_policy(&self) -> Option<&dyn crate::server::GenerationRoutePolicy> {
        Some(&LocalRoute)
    }
}

/// The route a row's request takes.
#[derive(Clone, Debug)]
enum Path {
    /// Native encode of this model.
    Encode(String),
    /// OpenAI-compatible chat with this model.
    Chat(String),
}

/// The headers of a row's request.
type Headers = Vec<(&'static str, String)>;

/// One refusal that repeats the caller's value.
struct Row {
    name: &'static str,
    /// Under a deployment generation route.
    governed: bool,
    /// The request that carries `value`.
    request: fn(&str) -> (Path, Headers),
    status: u16,
    /// The message, given the value as the refusal repeats it.
    message: fn(&str) -> String,
}

fn encode(model: &str) -> Path {
    Path::Encode(model.to_string())
}

fn chat(model: &str) -> Path {
    Path::Chat(model.to_string())
}

const ROWS: &[Row] = &[
    Row {
        name: "X-SIE-Pool against the machine profile's pool",
        governed: false,
        request: |value| {
            let headers = vec![
                ("X-SIE-Pool", value.to_string()),
                ("X-SIE-MACHINE-PROFILE", "other/l4".to_string()),
            ];
            (encode("acme/local"), headers)
        },
        status: 400,
        message: |shown| {
            format!("X-SIE-Pool '{shown}' conflicts with pool 'other' in X-SIE-MACHINE-PROFILE")
        },
    },
    Row {
        name: "the machine profile's pool against X-SIE-Pool",
        governed: false,
        request: |value| {
            let headers = vec![
                ("X-SIE-Pool", "eval".to_string()),
                ("X-SIE-MACHINE-PROFILE", format!("{value}/l4")),
            ];
            (encode("acme/local"), headers)
        },
        status: 400,
        message: |shown| {
            format!("X-SIE-Pool 'eval' conflicts with pool '{shown}' in X-SIE-MACHINE-PROFILE")
        },
    },
    Row {
        name: "unknown engine",
        governed: false,
        request: |value| {
            let headers = vec![("X-SIE-Engine", value.to_string())];
            (encode("acme/local"), headers)
        },
        status: 400,
        message: |shown| format!(r#"X-SIE-Engine value "{shown}" is not in ["pytorch", "candle"]"#),
    },
    Row {
        name: "unconfigured machine profile, native",
        governed: false,
        request: |value| {
            let headers = vec![("X-SIE-MACHINE-PROFILE", value.to_string())];
            (encode("acme/local"), headers)
        },
        status: 503,
        message: |shown| format!("GPU type '{shown}' is not configured in this cluster."),
    },
    Row {
        name: "unconfigured machine profile, compatible",
        governed: false,
        request: |value| {
            let headers = vec![("X-SIE-MACHINE-PROFILE", value.to_string())];
            (chat("acme/chat"), headers)
        },
        status: 503,
        message: |shown| format!("GPU type '{shown}' is not configured in this cluster."),
    },
    Row {
        name: "unknown pool, native",
        governed: false,
        request: |value| {
            (
                encode("acme/local"),
                vec![("X-SIE-Pool", value.to_string())],
            )
        },
        status: 404,
        message: |shown| format!("Pool '{shown}' not found"),
    },
    Row {
        name: "unknown pool, compatible",
        governed: false,
        request: |value| (chat("acme/chat"), vec![("X-SIE-Pool", value.to_string())]),
        status: 404,
        message: |shown| format!("Pool '{shown}' not found"),
    },
    Row {
        name: "pool other than the model's",
        governed: false,
        request: |value| {
            let headers = vec![("X-SIE-Pool", value.to_string())];
            (encode("acme/assigned"), headers)
        },
        status: 400,
        message: |shown| {
            format!("Model is assigned to pool 'assigned', but request targeted pool '{shown}'")
        },
    },
    Row {
        name: "bundle that does not serve the model, native",
        governed: false,
        request: |value| (encode(&format!("{value}:/acme/local")), Vec::new()),
        status: 409,
        message: |shown| {
            format!(
                r#"Bundle '{shown}' does not support model 'acme/local'. Compatible bundles: ["default"]"#
            )
        },
    },
    Row {
        name: "bundle that does not serve the model, compatible",
        governed: false,
        request: |value| (chat(&format!("{value}:/acme/chat")), Vec::new()),
        status: 409,
        message: |shown| {
            format!(
                r#"Bundle '{shown}' does not support model 'acme/chat'. Compatible bundles: ["default"]"#
            )
        },
    },
    Row {
        name: "X-SIE-Pool against the deployment route",
        governed: true,
        request: |value| (chat("acme/chat"), vec![("X-SIE-Pool", value.to_string())]),
        status: 400,
        message: |shown| {
            format!("X-SIE-Pool '{shown}' conflicts with the deployment route for this model")
        },
    },
    Row {
        name: "X-SIE-MACHINE-PROFILE against the deployment route",
        governed: true,
        request: |value| {
            let headers = vec![("X-SIE-MACHINE-PROFILE", value.to_string())];
            (chat("acme/chat"), headers)
        },
        status: 400,
        message: |shown| {
            format!(
                "X-SIE-MACHINE-PROFILE '{shown}' conflicts with the deployment route for this model"
            )
        },
    },
];

/// The status and body the row's request answers for `value`.
async fn answer(row: &Row, value: &str) -> (u16, Value) {
    let mut gateway =
        TestGateway::new(&[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL, ASSIGNED_MODEL]).await;
    if row.governed {
        gateway.install_policy(Arc::new(Governs));
    }
    gateway.set_request_timeout(0.2);
    let state = Arc::clone(&gateway.state);
    let (path, headers) = (row.request)(value);
    let (uri, body) = match &path {
        Path::Encode(model) => (
            format!("/v1/encode/{model}"),
            json!({"items": [{"text": "hello"}]}),
        ),
        Path::Chat(model) => (
            "/v1/chat/completions".to_string(),
            json!({
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
            }),
        ),
    };
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(name, value);
    }
    let request = builder
        .body(Body::from(serde_json::to_vec(&body).expect("body")))
        .expect("request");
    let response = match path {
        Path::Encode(_) => proxy_request(State(state), request, "encode")
            .await
            .into_response(),
        Path::Chat(_) => proxy_chat(State(state), request).await,
    };
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (status, serde_json::from_slice(&bytes).expect("JSON body"))
}

/// The message of either envelope.
fn message(body: &Value) -> &str {
    body.pointer("/detail/message")
        .or_else(|| body.pointer("/error/message"))
        .and_then(Value::as_str)
        .expect("a message")
}

#[tokio::test]
async fn each_refusal_repeats_a_short_value_whole() {
    for row in ROWS {
        let (status, body) = answer(row, "zz-short").await;
        assert_eq!(status, row.status, "{}", row.name);
        assert_eq!(message(&body), (row.message)("zz-short"), "{}", row.name);
    }
}

#[tokio::test]
async fn the_native_unconfigured_profile_names_the_value_whole() {
    let row = ROWS
        .iter()
        .find(|row| row.name == "unconfigured machine profile, native")
        .expect("row");
    let (_, body) = answer(row, "zz-short").await;
    assert_eq!(body["detail"]["gpu"], "zz-short");
}

/// 128 characters: the longest pool name the allowlist admits, so every row
/// reaches its refusal.
fn long_value() -> String {
    format!("{}{}", "a".repeat(64), "b".repeat(64))
}

#[tokio::test]
async fn each_refusal_repeats_a_long_value_up_to_64_characters() {
    let shown = "a".repeat(64);
    for row in ROWS {
        let (status, body) = answer(row, &long_value()).await;
        assert_eq!(status, row.status, "{}", row.name);
        assert_eq!(message(&body), (row.message)(&shown), "{}", row.name);
    }
}

#[tokio::test]
async fn the_native_unconfigured_profile_names_up_to_64_characters() {
    let row = ROWS
        .iter()
        .find(|row| row.name == "unconfigured machine profile, native")
        .expect("row");
    let (_, body) = answer(row, &long_value()).await;
    assert_eq!(body["detail"]["gpu"], "a".repeat(64));
}
