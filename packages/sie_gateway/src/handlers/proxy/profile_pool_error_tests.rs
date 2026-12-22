//! Pins the answer to a rejected machine-profile or pool override on every
//! path that renders one: native encode, native generate, OpenAI-compatible
//! chat, and both generation paths under a deployment route. Each row holds
//! the exact body bytes.
//!
//! A header that is not valid UTF-8 names the header. An invalid pool and a
//! pool that conflicts with the machine profile's inline pool name `pool` on
//! the native generate path and `X-SIE-Pool` on the compatible path and on
//! both governed paths. The native encode body is the `detail` envelope and
//! names no parameter.

use super::*;
use crate::handlers::test_support::{
    TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL, LOCAL_LANE,
};
use axum::body::to_bytes;
use axum::http::Method;

const INVALID_POOL: &str = "Invalid pool name: only [A-Za-z0-9_-] are allowed (max 128 chars)";
const MISMATCH: &str = "X-SIE-Pool 'eval' conflicts with pool 'other' in X-SIE-MACHINE-PROFILE";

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

async fn gateway(governed: bool) -> TestGateway {
    let mut gateway = TestGateway::new(&[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL]).await;
    if governed {
        gateway.install_policy(Arc::new(Governs));
    }
    gateway.set_request_timeout(0.2);
    gateway
}

fn post(uri: &str, headers: &[(&str, HeaderValue)], body: &Value) -> Request {
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, value.clone());
    }
    builder
        .body(Body::from(serde_json::to_vec(body).expect("body")))
        .expect("request")
}

async fn text(response: Response) -> (StatusCode, String) {
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

#[derive(Clone, Copy, Debug)]
enum Path {
    Encode,
    Generate,
    Chat,
}

async fn send(
    gateway: &TestGateway,
    path: Path,
    headers: &[(&str, HeaderValue)],
) -> (StatusCode, String) {
    let state = Arc::clone(&gateway.state);
    let response = match path {
        Path::Encode => {
            let request = post(
                "/v1/encode/acme/local",
                headers,
                &json!({"items": [{"text": "hello"}]}),
            );
            proxy_request(State(state), request, "encode")
                .await
                .into_response()
        }
        Path::Generate => {
            let request = post(
                "/v1/generate/acme/chat",
                headers,
                &json!({"prompt": "hello", "max_new_tokens": 4}),
            );
            proxy_request(State(state), request, "generate")
                .await
                .into_response()
        }
        Path::Chat => {
            let request = post(
                "/v1/chat/completions",
                headers,
                &json!({
                    "model": "acme/chat",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 4,
                }),
            );
            proxy_chat(State(state), request).await
        }
    };
    text(response).await
}

fn detail(message: &str) -> String {
    json!({"detail": {"code": "INVALID_REQUEST", "message": message}}).to_string()
}

fn openai(message: &str, param: &str) -> String {
    json!({"error": {
        "message": message,
        "type": "invalid_request_error",
        "param": param,
        "code": "invalid_request",
    }})
    .to_string()
}

/// The four rejected overrides, as request headers.
fn overrides() -> [(&'static str, Vec<(&'static str, HeaderValue)>); 4] {
    let not_utf8 = || HeaderValue::from_bytes(b"\xff").expect("opaque header bytes");
    [
        ("pool not UTF-8", vec![("X-SIE-Pool", not_utf8())]),
        (
            "profile not UTF-8",
            vec![("X-SIE-MACHINE-PROFILE", not_utf8())],
        ),
        (
            "invalid pool",
            vec![("X-SIE-Pool", HeaderValue::from_static("not a pool"))],
        ),
        (
            "pool mismatch",
            vec![
                ("X-SIE-Pool", HeaderValue::from_static("eval")),
                (
                    "X-SIE-MACHINE-PROFILE",
                    HeaderValue::from_static("other/l4"),
                ),
            ],
        ),
    ]
}

/// The expected body per override, in the order of [`overrides`], given the
/// `param` the path's pool errors name (`None` for the `detail` envelope).
fn expected(pool_param: Option<&str>) -> [String; 4] {
    match pool_param {
        None => [
            detail("X-SIE-Pool header must be valid UTF-8"),
            detail("X-SIE-MACHINE-PROFILE header must be valid UTF-8"),
            detail(INVALID_POOL),
            detail(MISMATCH),
        ],
        Some(param) => [
            openai("X-SIE-Pool header must be valid UTF-8", "X-SIE-Pool"),
            openai(
                "X-SIE-MACHINE-PROFILE header must be valid UTF-8",
                "X-SIE-MACHINE-PROFILE",
            ),
            openai(INVALID_POOL, param),
            openai(MISMATCH, param),
        ],
    }
}

#[tokio::test]
async fn a_rejected_profile_or_pool_override_has_each_paths_exact_body() {
    let rows = [
        (false, Path::Encode, None),
        (false, Path::Generate, Some("pool")),
        (false, Path::Chat, Some("X-SIE-Pool")),
        (true, Path::Generate, Some("X-SIE-Pool")),
        (true, Path::Chat, Some("X-SIE-Pool")),
    ];
    for (governed, path, pool_param) in rows {
        let gateway = gateway(governed).await;
        for ((name, headers), body) in overrides().into_iter().zip(expected(pool_param)) {
            let answer = send(&gateway, path, &headers).await;
            assert_eq!(
                answer,
                (StatusCode::BAD_REQUEST, body),
                "{path:?} governed={governed} {name}"
            );
        }
        assert!(gateway.dispatcher.dispatched().is_empty(), "{path:?}");
    }
}
