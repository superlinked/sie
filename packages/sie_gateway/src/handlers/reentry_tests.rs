//! What each dialect handler hands to the request it re-enters the gateway
//! with: the method, URI, version, every header, and every extension.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::extract::{Request, State};
use axum::http::request::Parts;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Version};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};

use super::audio::proxy_openai_transcription;
use super::decisions::proxy_decisions;
use super::messages::proxy_messages;
use super::moderations::proxy_moderations;
use super::proxy::{
    proxy_openai_embeddings, proxy_rerank, proxy_rerank_v2, AliasLoraSource, CompatibilityRoute,
    WholeBatch,
};
use super::responses::proxy_responses;
use super::serving_disclosure::{DeferredFallbackFinish, FallbackAttempt, ServingDisclosure};
use super::speech::proxy_openai_speech;
use super::systemone::proxy_systemone;
use super::test_support::{
    with_entered_requests, with_inner_bodies, Caller, CallerOnly, TestGateway,
    HYBRID_EXTRACT_MODEL, HYBRID_GENERATE_MODEL, LOCAL_DECISION_MODEL, LOCAL_ENCODE_MODEL,
    LOCAL_LANE,
};
use crate::http_error::GatewayOwnedFault;
use crate::observability::metrics::{
    AdmissionOutcome, AdmissionOutcomeSlot, MetricLabels, MetricLabelsSlot, RequestTraceContext,
};
use crate::queue::publisher::UnitCounts;
use crate::types::model::FallbackTrigger;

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

/// A decision model with a fixed question and one LoRA adapter.
const FIXED_QUESTION_MODEL: &str = "\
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
        lora_paths: {v7: acme/lora-v7}
        prompt_template: \"{text}\"
        labels: {spam: \" A\"}
";

const SCORE_MODEL: &str = "\
sie_id: acme/rerank
hf_id: acme/rerank
tasks:
  score: {}
profiles:
  default:
    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter
    max_batch_tokens: 4096
";

const GUARD_MODEL: &str =
    include_str!("../../../sie_server/models/fastino__gliguard-LLMGuardrails-300M.yaml");
const GUARD_ID: &str = "fastino/gliguard-LLMGuardrails-300M";

/// The caller headers every dialect forwards, with the values it forwards. A
/// repeated header keeps each value in order. `x-sie-remote` has a test of its
/// own because two of the handlers read it before they re-enter.
const FORWARDED: [(&str, &[&str]); 9] = [
    ("authorization", &["Bearer first", "Bearer second"]),
    ("x-api-key", &["key-1", "key-2"]),
    ("x-sie-machine-profile", &["l4", "a100"]),
    ("x-sie-pool", &["default", "other"]),
    ("x-sie-engine", &["pytorch", "sglang"]),
    ("x-sie-sdk-version", &["0.1.0", "0.2.0"]),
    ("x-sie-remote", &["forbid"]),
    (
        "traceparent",
        &[
            "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
            "00-1af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-00",
        ],
    ),
    ("tracestate", &["vendor=1", "other=2"]),
];

/// Caller headers no dialect forwards: credentials outside the allowlist,
/// client-address and framing headers, and names the gateway itself writes or
/// that resemble an allowlisted one. The caller's `Accept` is replaced or dropped.
const DROPPED: [&str; 43] = [
    "accept",
    "accept-encoding",
    "anthropic-beta",
    "anthropic-version",
    "baggage",
    "connection",
    "content-encoding",
    "content-length",
    "cookie",
    "expect",
    "forwarded",
    "host",
    "idempotency-key",
    "openai-beta",
    "openai-organization",
    "openai-project",
    "origin",
    "proxy-authorization",
    "referer",
    "retry-after",
    "te",
    "transfer-encoding",
    "upgrade",
    "user-agent",
    "via",
    "x-api-key-id",
    "x-forwarded-authorization",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-forwarded-user",
    "x-real-ip",
    "x-request-id",
    "x-sie-error-code",
    "x-sie-fallback-reason",
    "x-sie-model-revision",
    "x-sie-request-id",
    "x-sie-server-version",
    "x-sie-served-by",
    "x-sie-unknown",
    "x-sie-upstream",
    "x-sie-version",
    "x-sie-worker",
];

/// The gateway-owned markers on one inner request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Markers {
    compatibility_route: bool,
    fallback_attempt: bool,
    deferred_fallback_finish: bool,
    whole_batch: bool,
    alias_lora_source: Option<&'static str>,
}

impl Markers {
    fn count(self) -> usize {
        usize::from(self.compatibility_route)
            + usize::from(self.fallback_attempt)
            + usize::from(self.deferred_fallback_finish)
            + usize::from(self.whole_batch)
            + usize::from(self.alias_lora_source.is_some())
    }

    fn assert_on(self, parts: &Parts, case: &str) {
        let ext = &parts.extensions;
        assert_eq!(
            (
                ext.get::<CompatibilityRoute>().is_some(),
                ext.get::<FallbackAttempt>().is_some(),
                ext.get::<DeferredFallbackFinish>().is_some(),
                ext.get::<WholeBatch>().is_some(),
                ext.get::<AliasLoraSource>().map(|source| source.0.as_str()),
            ),
            (
                self.compatibility_route,
                self.fallback_attempt,
                self.deferred_fallback_finish,
                self.whole_batch,
                self.alias_lora_source,
            ),
            "{case}: {}",
            parts.uri
        );
    }
}

/// One request a handler re-enters the gateway with.
#[derive(Clone, Copy)]
struct Inner {
    uri: &'static str,
    content_type: &'static str,
    /// The `Accept` the handler sets, if it sets one.
    accept: Option<&'static str>,
    markers: Markers,
}

#[derive(Clone, Copy, Debug)]
enum Dialect {
    Transcription,
    Speech,
    SystemOne,
    Decisions,
    Messages,
    Responses,
    Embeddings,
    Rerank,
    RerankV2,
    Moderations,
}

struct Case {
    name: &'static str,
    dialect: Dialect,
    body: Value,
    inner: Vec<Inner>,
}

const AUDIO_MARKERS: Markers = Markers {
    compatibility_route: true,
    fallback_attempt: true,
    deferred_fallback_finish: true,
    whole_batch: false,
    alias_lora_source: None,
};

/// System One, embeddings, rerank and moderations mark the route and leave the
/// fallback to the native path.
const SYSTEMONE_MARKERS: Markers = Markers {
    compatibility_route: true,
    fallback_attempt: false,
    deferred_fallback_finish: false,
    whole_batch: false,
    alias_lora_source: None,
};

fn cases() -> Vec<Case> {
    let decide = Inner {
        uri: "/v1/extract/acme%2Fdecide",
        content_type: "application/json",
        accept: Some("application/json"),
        markers: SYSTEMONE_MARKERS,
    };
    let policy = Inner {
        uri: "/v1/extract/default%3A%2Facme%2Fpolicy",
        content_type: "application/json",
        accept: Some("application/json"),
        markers: Markers {
            whole_batch: true,
            ..SYSTEMONE_MARKERS
        },
    };
    let chat = Inner {
        uri: "/v1/chat/completions",
        content_type: "application/json",
        accept: None,
        markers: Markers::default(),
    };
    vec![
        Case {
            name: "transcription",
            dialect: Dialect::Transcription,
            body: Value::Null,
            inner: vec![Inner {
                uri: "/v1/extract/acme/extract",
                content_type: "application/x-msgpack",
                accept: Some("application/json"),
                markers: AUDIO_MARKERS,
            }],
        },
        Case {
            name: "speech",
            dialect: Dialect::Speech,
            body: json!({"model": "acme/speech", "input": "Hello.", "voice": "af_heart"}),
            inner: vec![Inner {
                uri: "/v1/extract/acme/speech",
                content_type: "application/json",
                accept: Some("application/json"),
                markers: AUDIO_MARKERS,
            }],
        },
        Case {
            name: "systemone",
            dialect: Dialect::SystemOne,
            body: json!({"model": "acme/decide", "state": "hi", "questions": {"q": {"type": "noul"}}}),
            inner: vec![decide],
        },
        Case {
            name: "decisions",
            dialect: Dialect::Decisions,
            body: json!({
                "model": "acme/decide",
                "input": "hi",
                "questions": [{"type": "predicate", "instructions": "Is it spam?"}],
            }),
            // Through System One, which marks its own inner request.
            inner: vec![
                Inner {
                    uri: "/v1/systemone",
                    content_type: "application/json",
                    accept: Some("application/json"),
                    markers: Markers::default(),
                },
                decide,
            ],
        },
        Case {
            name: "fixed-question decisions",
            dialect: Dialect::Decisions,
            body: json!({"model": "acme/policy", "input": "hi"}),
            inner: vec![policy],
        },
        Case {
            name: "fixed-question decisions through an alias with a LoRA",
            dialect: Dialect::Decisions,
            body: json!({"model": "public/policy", "inputs": [{"input": "a"}, {"input": "b"}]}),
            inner: vec![Inner {
                markers: Markers {
                    alias_lora_source: Some("acme/lora-v7"),
                    ..policy.markers
                },
                ..policy
            }],
        },
        Case {
            name: "messages",
            dialect: Dialect::Messages,
            body: json!({
                "model": "acme/chat",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
            }),
            inner: vec![chat],
        },
        Case {
            name: "streamed messages",
            dialect: Dialect::Messages,
            body: json!({
                "model": "acme/chat",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
            }),
            inner: vec![chat],
        },
        Case {
            name: "responses",
            dialect: Dialect::Responses,
            body: json!({"model": "acme/chat", "input": "hi", "max_output_tokens": 16}),
            inner: vec![chat],
        },
        Case {
            name: "streamed responses",
            dialect: Dialect::Responses,
            body: json!({
                "model": "acme/chat",
                "input": "hi",
                "max_output_tokens": 16,
                "stream": true,
            }),
            inner: vec![chat],
        },
        Case {
            name: "embeddings",
            dialect: Dialect::Embeddings,
            body: json!({"model": "acme/local", "input": "hi"}),
            inner: vec![Inner {
                uri: "/v1/encode/acme%2Flocal",
                ..decide
            }],
        },
        Case {
            name: "rerank",
            dialect: Dialect::Rerank,
            body: json!({"model": "acme/rerank", "query": "q", "documents": ["d"]}),
            inner: vec![Inner {
                uri: "/v1/score/acme%2Frerank",
                ..decide
            }],
        },
        Case {
            name: "rerank v2 with a leading slash",
            dialect: Dialect::RerankV2,
            body: json!({"model": "/acme/rerank", "query": "q", "documents": ["d"]}),
            inner: vec![Inner {
                uri: "/v1/score/acme%2Frerank",
                ..decide
            }],
        },
        Case {
            name: "moderations",
            dialect: Dialect::Moderations,
            body: json!({"model": GUARD_ID, "input": "hi"}),
            inner: vec![Inner {
                uri: "/v1/extract/fastino%2Fgliguard%2DLLMGuardrails%2D300M",
                ..decide
            }],
        },
    ]
}

async fn gateway() -> TestGateway {
    let mut gateway = TestGateway::new(&[
        HYBRID_EXTRACT_MODEL,
        SPEECH_MODEL,
        LOCAL_DECISION_MODEL,
        FIXED_QUESTION_MODEL,
        HYBRID_GENERATE_MODEL,
        LOCAL_ENCODE_MODEL,
        SCORE_MODEL,
        GUARD_MODEL,
    ])
    .await;
    gateway.add_model_alias("public/policy", "acme/policy?lora=v7");
    gateway
        .add_verified_worker(
            "local-1",
            LOCAL_LANE,
            &[
                "acme/extract",
                "acme/speech",
                "acme/decide",
                "acme/policy",
                "acme/chat",
                "acme/local",
                "acme/rerank",
                GUARD_ID,
            ],
        )
        .await;
    gateway
}

/// A call of `case` with a method and a version of its own.
fn call(case: &Case) -> Request {
    let (content_type, body) = match case.dialect {
        Dialect::Transcription => (
            "multipart/form-data; boundary=b",
            "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nacme/extract\r\n\
             --b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n\r\n\
             RIFFtest\r\n--b--\r\n"
                .to_string(),
        ),
        _ => ("application/json", case.body.to_string()),
    };
    let mut request = Request::builder()
        .method(Method::PUT)
        .uri("/caller/path?caller=query")
        .version(Version::HTTP_2)
        .header(header::CONTENT_TYPE, content_type)
        .body(Body::from(body))
        .unwrap();
    if matches!(case.dialect, Dialect::Messages) {
        // The handler reads the first value and refuses a version it does not know.
        request
            .headers_mut()
            .insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    }
    request
}

async fn handle(gateway: &TestGateway, dialect: Dialect, request: Request) -> Response {
    let state = State(Arc::clone(&gateway.state));
    match dialect {
        Dialect::Transcription => proxy_openai_transcription(state, request).await,
        Dialect::Speech => proxy_openai_speech(state, request).await,
        Dialect::SystemOne => proxy_systemone(state, request).await,
        Dialect::Decisions => proxy_decisions(state, request).await,
        Dialect::Messages => proxy_messages(state, request).await,
        Dialect::Responses => proxy_responses(state, request).await,
        Dialect::Embeddings => proxy_openai_embeddings(state, request).await,
        Dialect::Rerank => proxy_rerank(state, request).await,
        Dialect::RerankV2 => proxy_rerank_v2(state, request).await,
        Dialect::Moderations => proxy_moderations(state, request).await,
    }
}

/// Call the handler and return its response with its inner requests.
async fn enter(gateway: &TestGateway, case: &Case, request: Request) -> (Response, Vec<Parts>) {
    let (response, mut entered) =
        with_entered_requests(handle(gateway, case.dialect, request)).await;
    if matches!(case.dialect, Dialect::SystemOne) {
        entered.remove(0);
    }
    (response, entered)
}

/// Every header with the bytes of its values, in name order and then arrival
/// order.
fn listed(headers: &HeaderMap) -> Vec<(String, Vec<u8>)> {
    let mut listed: Vec<_> = headers
        .iter()
        .map(|(name, value)| (name.to_string(), value.as_bytes().to_vec()))
        .collect();
    listed.sort_by(|a, b| a.0.cmp(&b.0));
    listed
}

fn expected_headers(inner: &Inner, forwarded: &[(&str, &[&str])]) -> Vec<(String, Vec<u8>)> {
    let mut expected = vec![("content-type".to_string(), inner.content_type.into())];
    if let Some(accept) = inner.accept {
        expected.push(("accept".to_string(), accept.into()));
    }
    for (name, values) in forwarded {
        expected.extend(
            values
                .iter()
                .map(|value| (name.to_string(), value.as_bytes().to_vec())),
        );
    }
    expected.sort_by(|a, b| a.0.cmp(&b.0));
    expected
}

/// The allowlist is exactly [`FORWARDED`]. A list of dropped names cannot show
/// that no other name was added, so this compares the predicate's source.
#[test]
fn the_inner_request_allowlist_is_exactly_the_forwarded_headers() {
    let source = include_str!("reentry.rs");
    let signature = "fn is_openai_compat_inner_request_header(name: &str) -> bool {";
    let (_, body) = source.split_once(signature).expect("the predicate");
    let (body, _) = body.split_once("\n}\n").expect("the predicate's end");
    let names: String = FORWARDED
        .iter()
        .map(|(name, _)| format!("\"{name}\","))
        .collect();
    let expected = format!("[{names}].iter().any(|allowed| name.eq_ignore_ascii_case(allowed))");
    let compact = |text: &str| text.split_whitespace().collect::<String>();
    assert_eq!(compact(body), compact(&expected));
}

/// A value is forwarded byte for byte, whether or not it is readable text.
#[tokio::test]
async fn each_dialect_forwards_opaque_empty_and_long_values_unchanged() {
    let gateway = gateway().await;
    let long = vec![b'a'; 4096];
    let values: [&[u8]; 3] = [b"\xff\xfekey", b"", &long];
    for case in cases() {
        let mut request = call(&case);
        for value in values {
            request
                .headers_mut()
                .append("x-api-key", HeaderValue::from_bytes(value).unwrap());
        }
        let (_, inner) = enter(&gateway, &case, request).await;
        assert_eq!(inner.len(), case.inner.len(), "{}", case.name);
        for parts in &inner {
            let forwarded: Vec<_> = parts
                .headers
                .get_all("x-api-key")
                .iter()
                .map(HeaderValue::as_bytes)
                .collect();
            assert_eq!(forwarded, values, "{}: {}", case.name, parts.uri);
        }
    }
}

#[tokio::test]
async fn each_dialect_forwards_the_allowlisted_headers_and_nothing_else() {
    let gateway = gateway().await;
    for case in cases() {
        let mut request = call(&case);
        for name in DROPPED {
            let name = HeaderName::from_static(name);
            let value = HeaderValue::from_static("application/msgpack");
            request.headers_mut().append(name.clone(), value.clone());
            request.headers_mut().append(name, value);
        }
        for (name, values) in FORWARDED {
            for value in values {
                let mut value = HeaderValue::from_static(value);
                value.set_sensitive(name == "authorization");
                request
                    .headers_mut()
                    .append(HeaderName::from_static(name), value);
            }
        }
        let (_, inner) = enter(&gateway, &case, request).await;
        assert_eq!(inner.len(), case.inner.len(), "{}", case.name);
        for (parts, expected) in inner.iter().zip(&case.inner) {
            let hop = format!("{}: {}", case.name, expected.uri);
            assert_eq!(parts.method, Method::POST, "{hop}");
            assert_eq!(parts.uri.to_string(), expected.uri, "{}", case.name);
            assert_eq!(parts.version, Version::HTTP_2, "{hop}");
            assert_eq!(
                listed(&parts.headers),
                expected_headers(expected, &FORWARDED),
                "{hop}"
            );
            assert!(parts
                .headers
                .get_all(header::AUTHORIZATION)
                .iter()
                .all(HeaderValue::is_sensitive));
        }
    }
}

/// A request without optional headers gains none.
#[tokio::test]
async fn each_dialect_adds_only_its_content_type_and_accept() {
    let gateway = gateway().await;
    for case in cases() {
        let (_, inner) = enter(&gateway, &case, call(&case)).await;
        assert_eq!(inner.len(), case.inner.len(), "{}", case.name);
        for (parts, expected) in inner.iter().zip(&case.inner) {
            assert_eq!(
                listed(&parts.headers),
                expected_headers(expected, &[]),
                "{}: {}",
                case.name,
                expected.uri
            );
        }
    }
}

/// Audio and speech refuse a repeated `X-SIE-Remote` before they re-enter. The
/// other dialects forward both values, so the route they enter refuses it.
#[tokio::test]
async fn a_repeated_remote_header_is_refused_and_never_reduced_to_one_value() {
    let gateway = gateway().await;
    for case in cases() {
        let mut request = call(&case);
        for value in ["allow", "forbid"] {
            request
                .headers_mut()
                .append("x-sie-remote", HeaderValue::from_static(value));
        }
        let (response, inner) = enter(&gateway, &case, request).await;
        assert!(response.status().is_client_error(), "{}", case.name);
        let hops = match case.dialect {
            Dialect::Transcription | Dialect::Speech => 0,
            _ => case.inner.len(),
        };
        assert_eq!(inner.len(), hops, "{}", case.name);
        for parts in &inner {
            let values: Vec<_> = parts.headers.get_all("x-sie-remote").iter().collect();
            assert_eq!(values, ["allow", "forbid"], "{}: {}", case.name, parts.uri);
        }
    }
    assert!(gateway.dispatcher.dispatched().is_empty());
}

#[tokio::test]
async fn each_dialect_adds_only_its_own_markers() {
    let gateway = gateway().await;
    for case in cases() {
        let (_, inner) = enter(&gateway, &case, call(&case)).await;
        assert_eq!(inner.len(), case.inner.len(), "{}", case.name);
        for (parts, expected) in inner.iter().zip(&case.inner) {
            expected.markers.assert_on(parts, case.name);
            // No extension of another type was added.
            assert_eq!(
                parts.extensions.len(),
                expected.markers.count(),
                "{}: {}",
                case.name,
                expected.uri
            );
        }
    }
}

/// An extension type the gateway does not know, as an embedding deployment adds.
#[derive(Clone)]
struct Unlisted(Arc<()>);

#[tokio::test]
async fn each_dialect_moves_every_extension_of_the_caller() {
    let mut gateway = gateway().await;
    gateway.install_policy(Arc::new(CallerOnly));
    for case in cases() {
        // Without the identity the model stays hidden and nothing runs.
        let dispatched = gateway.dispatcher.dispatched().len();
        let (hidden, _) = enter(&gateway, &case, call(&case)).await;
        assert!(hidden.status().is_client_error(), "{}", case.name);
        assert_eq!(gateway.dispatcher.dispatched().len(), dispatched);

        let unlisted = Arc::new(());
        let labels = MetricLabelsSlot::default();
        labels.set(MetricLabels::default());
        let admission = AdmissionOutcomeSlot::default();
        admission.set(AdmissionOutcome::RateLimited);
        let attempt = FallbackAttempt::default();
        let mut request = call(&case);
        let ext = request.extensions_mut();
        ext.insert(Caller);
        ext.insert(Unlisted(Arc::clone(&unlisted)));
        ext.insert(labels.clone());
        ext.insert(admission.clone());
        ext.insert(attempt.clone());
        ext.insert(ServingDisclosure::default());
        ext.insert(RequestTraceContext::new(opentelemetry::Context::new()));
        ext.insert(AliasLoraSource("planted".to_string()));
        let planted = ext.len();
        assert_eq!(planted, 8);

        let (_, inner) = enter(&gateway, &case, request).await;
        assert_eq!(inner.len(), case.inner.len(), "{}", case.name);
        for (parts, expected) in inner.iter().zip(&case.inner) {
            let hop = format!("{}: {}", case.name, expected.uri);
            let ext = &parts.extensions;
            assert!(ext.get::<Caller>().is_some(), "{hop}");
            assert!(
                Arc::ptr_eq(&ext.get::<Unlisted>().expect("moved").0, &unlisted),
                "{hop}"
            );
            assert!(
                std::ptr::eq(
                    ext.get::<MetricLabelsSlot>().unwrap().get().unwrap(),
                    labels.get().unwrap()
                ),
                "{hop}"
            );
            assert_eq!(
                ext.get::<AdmissionOutcomeSlot>().unwrap().get(),
                Some(AdmissionOutcome::RateLimited),
                "{hop}"
            );
            assert!(ext.get::<ServingDisclosure>().is_some(), "{hop}");
            assert!(ext.get::<RequestTraceContext>().is_some(), "{hop}");
            // The gateway's own LoRA selection replaces what was there.
            Markers {
                fallback_attempt: true,
                alias_lora_source: expected.markers.alias_lora_source.or(Some("planted")),
                ..expected.markers
            }
            .assert_on(parts, case.name);
            let added = expected.markers.count()
                - usize::from(expected.markers.fallback_attempt)
                - usize::from(expected.markers.alias_lora_source.is_some());
            assert_eq!(ext.len(), planted + added, "{hop}");
        }
        assert!(
            gateway.dispatcher.dispatched().len() > dispatched,
            "{}",
            case.name
        );
        // An attempt already on the request is the one the inner request
        // carries, not a second one.
        assert!(!attempt.active(), "{}", case.name);
        let carried = inner[0].extensions.get::<FallbackAttempt>().unwrap();
        carried.begin(
            StatusCode::SERVICE_UNAVAILABLE.into_response(),
            FallbackTrigger::Provisioning,
        );
        assert!(attempt.active(), "{}", case.name);
    }
}

/// Call the handler with a JSON `body` and return its response with the body of
/// every request it entered a native route with.
async fn enter_with(
    gateway: &TestGateway,
    dialect: Dialect,
    body: &Value,
) -> (Response, Vec<String>) {
    let request = Request::post("/caller")
        .body(Body::from(body.to_string()))
        .unwrap();
    let (response, bodies) = with_inner_bodies(handle(gateway, dialect, request)).await;
    let bodies = bodies
        .iter()
        .map(|body| String::from_utf8(body.to_vec()).unwrap())
        .collect();
    (response, bodies)
}

/// The native body decides which items the worker runs and counts, so each one
/// is compared byte for byte.
#[tokio::test]
async fn embeddings_rerank_and_moderations_enter_with_one_item_per_text() {
    let gateway = gateway().await;
    for (dialect, body, expected) in [
        (
            Dialect::Embeddings,
            json!({"model": "acme/local", "input": "café \"x\"\n"}),
            r#"{"items":[{"text":"café \"x\"\n"}],"params":{"output_types":["dense"]}}"#,
        ),
        (
            Dialect::Embeddings,
            json!({
                "model": "acme/local", "input": ["b", "", "b"], "encoding_format": "base64",
                "dimensions": 2, "user": "u",
            }),
            r#"{"items":[{"text":"b"},{"text":""},{"text":"b"}],"params":{"output_types":["dense"]}}"#,
        ),
        (
            Dialect::Rerank,
            json!({
                "model": "acme/rerank", "query": " q ", "documents": ["b", "a", "b"], "top_n": 1,
                "return_documents": true, "options": {"max_seq_length": 128},
            }),
            r#"{"query":{"text":" q "},"items":[{"id":"0","text":"b"},{"id":"1","text":"a"},{"id":"2","text":"b"}],"options":{"max_seq_length":128}}"#,
        ),
        (
            Dialect::RerankV2,
            json!({
                "model": "acme/rerank", "query": "q", "documents": ["a"], "top_n": 1,
                "priority": null,
            }),
            r#"{"query":{"text":"q"},"items":[{"id":"0","text":"a"}],"options":{}}"#,
        ),
        (
            Dialect::Moderations,
            json!({"model": GUARD_ID, "input": " café "}),
            r#"{"items":[{"text":" café "}]}"#,
        ),
        (
            Dialect::Moderations,
            json!({"model": GUARD_ID, "input": ["b", "a", "b"]}),
            r#"{"items":[{"text":"b"},{"text":"a"},{"text":"b"}]}"#,
        ),
    ] {
        let (_, bodies) = enter_with(&gateway, dialect, &body).await;
        assert_eq!(bodies, [expected], "{dialect:?}: {body}");
    }
}

/// A model id that makes no native URI is refused before the gateway is
/// re-entered.
#[tokio::test]
async fn a_model_id_without_a_native_uri_never_re_enters() {
    let gateway = gateway().await;
    for (dialect, body, expected) in [
        (
            Dialect::Embeddings,
            json!({"model": "/", "input": "hi"}),
            json!({"error": {
                "message": "invalid model id for path",
                "type": "invalid_request_error",
                "param": "model",
                "code": "invalid_request",
            }}),
        ),
        (
            Dialect::Rerank,
            json!({"model": "/", "query": "q", "documents": ["d"]}),
            json!({"message": "'model' must contain a model id"}),
        ),
        (
            Dialect::Moderations,
            json!({"model": "/", "input": "hi"}),
            json!({"error": {
                "message": "'model' must be a model id",
                "type": "invalid_request_error",
                "param": "model",
                "code": "invalid_request",
            }}),
        ),
    ] {
        let (response, bodies) = enter_with(&gateway, dialect, &body).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{dialect:?}");
        assert_eq!(answer(response).await, expected, "{dialect:?}");
        assert!(bodies.is_empty(), "{dialect:?}");
    }
    assert!(gateway.dispatcher.dispatched().is_empty());
}

async fn answer(response: Response) -> Value {
    serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap()
}

/// Usage is what the worker counted. Only embeddings answer an estimate, and
/// say so, when the worker counted nothing.
#[tokio::test]
async fn embeddings_rerank_and_moderations_answer_the_usage_the_worker_counted() {
    let guard = json!({"classifications": [{"label": "safe", "score": 0.75}]});
    let estimate =
        json!({"prompt_tokens": 2, "total_tokens": 2, "sie_token_source": "character_estimate"});
    let counted = json!({"prompt_tokens": 14, "total_tokens": 14, "sie_token_source": "worker"});
    let embeddings = json!({"model": "acme/local", "input": ["12345678", "x"]});
    let rerank = json!({"model": "acme/rerank", "query": "q", "documents": ["d"]});
    let moderations = json!({"model": GUARD_ID, "input": ["a", "b"]});
    for (dialect, body, items, uncounted, counted) in [
        (Dialect::Embeddings, embeddings, 2, estimate, counted),
        (
            Dialect::Rerank,
            rerank.clone(),
            1,
            Value::Null,
            json!({"input_tokens": 7}),
        ),
        (
            Dialect::RerankV2,
            rerank,
            1,
            Value::Null,
            json!({"input_tokens": 7}),
        ),
        (
            Dialect::Moderations,
            moderations,
            2,
            Value::Null,
            json!({"input_tokens": 14}),
        ),
    ] {
        let gateway = gateway().await;
        gateway
            .dispatcher
            .return_extract_results(vec![guard.clone(); 2]);
        let (response, _) = enter_with(&gateway, dialect, &body).await;
        assert_eq!(response.status(), StatusCode::OK, "{dialect:?}");
        assert_eq!(answer(response).await["usage"], uncounted, "{dialect:?}");

        gateway.dispatcher.report_units(UnitCounts {
            input_tokens: Some(7),
            ..Default::default()
        });
        let (response, _) = enter_with(&gateway, dialect, &body).await;
        assert_eq!(response.status(), StatusCode::OK, "{dialect:?}");
        assert!(response.extensions().get::<GatewayOwnedFault>().is_none());
        assert_eq!(answer(response).await["usage"], counted, "{dialect:?}");
        let work = gateway.dispatcher.work();
        assert_eq!(work.len(), 2, "{dialect:?}");
        assert!(work.iter().all(|(sent, _)| sent.len() == items));
    }
}

/// The worker ran, and the gateway cannot render its answer. The marker keeps
/// the caller from being charged for it.
#[tokio::test]
async fn an_unreadable_rerank_or_moderations_answer_is_the_gateways_fault() {
    let gateway = gateway().await;
    let rerank = json!({"model": "acme/rerank", "query": "q", "documents": ["a", "b"]});
    let moderations = json!({"model": GUARD_ID, "input": "hi"});
    for (dialect, body, stage) in [
        (Dialect::Rerank, &rerank, "format_rerank"),
        (Dialect::RerankV2, &rerank, "format_rerank"),
        (Dialect::Moderations, &moderations, "format_moderations"),
    ] {
        let (response, bodies) = enter_with(&gateway, dialect, body).await;
        assert_eq!(bodies.len(), 1, "{dialect:?}");
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            response.extensions().get::<GatewayOwnedFault>(),
            Some(&GatewayOwnedFault::new(stage)),
            "{dialect:?}"
        );
    }
}
