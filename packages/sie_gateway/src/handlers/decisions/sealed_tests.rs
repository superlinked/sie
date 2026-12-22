//! `/v1/decisions` for a model the access policy serves from a sealed lane.
//! No catalog entry describes such a model, so the policy names its adapter.

use std::sync::Mutex;

use super::*;
use crate::handlers::test_support::{
    TestGateway, LOCAL_DECISION_MODEL, LOCAL_ENCODE_MODEL, LOCAL_LANE, REMOTE_LANE,
};
use crate::server::{ModelAccessPolicy, SealedAdapter, SealedAdapterFuture, SealedRoute};
use axum::http::Method;

const CLASSIFIER: &str = "org-1/classifier";
/// The lane the test policy seals models on.
const SEALED_LANE: (&str, &str, &str) = REMOTE_LANE;

const SEQUENCE_CLASSIFIER: &str =
    "sie_server.adapters.sequence_classification.adapter:SequenceClassificationAdapter";

/// What the policy knows about its sealed models' adapter.
#[derive(Default)]
enum Lookup {
    #[default]
    Unknown,
    Adapter(&'static str, &'static [&'static str]),
    Failed,
}

/// Serves `org-1/` from a sealed lane and hides `org-9/`. Records every model
/// it is asked the adapter of.
#[derive(Default)]
struct SealingPolicy {
    lookup: Lookup,
    asked: Mutex<Vec<String>>,
}

impl SealingPolicy {
    fn new(lookup: Lookup) -> Arc<Self> {
        Arc::new(Self {
            lookup,
            asked: Mutex::default(),
        })
    }

    fn asked(&self) -> Vec<String> {
        self.asked.lock().unwrap().clone()
    }
}

impl ModelAccessPolicy for SealingPolicy {
    fn visible(&self, resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        !resolved_model.starts_with("org-9/")
    }

    fn sealed_route(
        &self,
        resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<SealedRoute> {
        let (pool, machine_profile, bundle) = SEALED_LANE;
        resolved_model.starts_with("org-1/").then(|| SealedRoute {
            engine: "sealed".to_string(),
            bundle: bundle.to_string(),
            pool: pool.to_string(),
            machine_profile: machine_profile.to_string(),
        })
    }

    fn sealed_adapter<'a>(
        &'a self,
        resolved_model: &'a str,
        _ext: &'a axum::http::Extensions,
    ) -> SealedAdapterFuture<'a> {
        self.asked.lock().unwrap().push(resolved_model.to_string());
        Box::pin(async move {
            match self.lookup {
                Lookup::Unknown => Ok(None),
                Lookup::Adapter(adapter_path, labels) => Ok(Some(SealedAdapter {
                    adapter_path: adapter_path.to_string(),
                    labels: labels.iter().map(|label| label.to_string()).collect(),
                })),
                Lookup::Failed => Err((
                    StatusCode::SERVICE_UNAVAILABLE,
                    [(header::RETRY_AFTER, "5")],
                    Json(json!({"error": {"message": "retry shortly", "code": "LOOKUP_FAILED"}})),
                )
                    .into_response()),
            }
        })
    }
}

async fn gateway(policy: Arc<SealingPolicy>) -> TestGateway {
    let mut gateway = TestGateway::new(&[LOCAL_DECISION_MODEL, LOCAL_ENCODE_MODEL]).await;
    gateway.install_policy(policy);
    gateway
        .add_verified_worker("sealed-1", SEALED_LANE, &[CLASSIFIER])
        .await;
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &["acme/decide"])
        .await;
    gateway
}

async fn ask(gateway: &TestGateway, model: &str, question: Value) -> (StatusCode, Value) {
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/decisions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({"model": model, "input": "We may end this at any time.", "questions": [question]})
                .to_string(),
        ))
        .unwrap();
    let response = proxy_decisions(State(Arc::clone(&gateway.state)), request).await;
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn a_sealed_model_whose_adapter_the_policy_does_not_name_answers_no_decisions() {
    let gateway = gateway(Arc::default()).await;

    let (status, body) = ask(
        &gateway,
        CLASSIFIER,
        json!({"type": "predicate", "name": "unsafe"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["param"], "questions[0].instructions");

    let (status, body) = ask(
        &gateway,
        CLASSIFIER,
        json!({"type": "predicate", "name": "unsafe", "instructions": "Is it unsafe?"}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(body["error"]["code"], "MODEL_NOT_FOUND");
    assert!(gateway.dispatcher.dispatched().is_empty());
}

fn classifier() -> Arc<SealingPolicy> {
    SealingPolicy::new(Lookup::Adapter(SEQUENCE_CLASSIFIER, &["unsafe", "safe"]))
}

#[tokio::test]
async fn a_sealed_classifier_answers_a_named_predicate_on_its_sealed_lane() {
    let gateway = gateway(classifier()).await;
    gateway
        .dispatcher
        .return_extract_data(json!({"question_0": {"type": "noul", "noul": 0.75}}));

    let (status, body) = ask(
        &gateway,
        CLASSIFIER,
        json!({"type": "predicate", "name": "unsafe"}),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["model"], CLASSIFIER);
    assert_eq!(
        body["answers"],
        json!([{"type": "predicate", "name": "unsafe", "probability": 0.75}])
    );
    let dispatched = gateway.dispatcher.dispatched();
    assert_eq!(dispatched.len(), 1);
    let work = &dispatched[0];
    assert_eq!(
        (
            work.pool.as_str(),
            work.machine_profile.as_str(),
            work.bundle.as_str()
        ),
        SEALED_LANE
    );
    assert_eq!(work.model, CLASSIFIER);
    assert_eq!(gateway.dispatcher.engines(), vec!["sealed"]);
}

#[tokio::test]
async fn a_sealed_classifier_refuses_an_unknown_class_and_lists_its_own() {
    let gateway = gateway(classifier()).await;

    let (status, body) = ask(
        &gateway,
        CLASSIFIER,
        json!({"type": "predicate", "name": "spam"}),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["param"], "questions[0].name");
    assert_eq!(
        body["error"]["message"],
        "unknown question name; this model answers [\"unsafe\", \"safe\"]"
    );
    assert!(gateway.dispatcher.dispatched().is_empty());
}

/// A hidden model is answered like an absent one, and its adapter is never
/// looked up, so neither the answer nor its timing shows that it exists.
#[tokio::test]
async fn a_hidden_model_is_absent_and_its_adapter_is_not_looked_up() {
    let policy = classifier();
    let gateway = gateway(Arc::clone(&policy)).await;
    for question in [
        json!({"type": "predicate", "name": "unsafe"}),
        json!({"type": "predicate", "name": "unsafe", "instructions": "Is it unsafe?"}),
    ] {
        let hidden = ask(&gateway, "org-9/classifier", question.clone()).await;
        let absent = ask(&gateway, "acme/classifier", question.clone()).await;
        assert_eq!(hidden.0, absent.0);
        assert_eq!(
            hidden.1.to_string().replace("org-9/", "acme/"),
            absent.1.to_string()
        );
        if question.get("instructions").is_some() {
            assert_eq!(hidden.0, StatusCode::NOT_FOUND, "{}", hidden.1);
            assert_eq!(hidden.1["error"]["code"], "MODEL_NOT_FOUND");
        }
    }
    assert!(policy.asked().is_empty());
    assert!(gateway.dispatcher.dispatched().is_empty());
}

#[tokio::test]
async fn a_catalog_model_answers_without_a_sealed_adapter_lookup() {
    let policy = classifier();
    let gateway = gateway(Arc::clone(&policy)).await;
    gateway
        .dispatcher
        .return_extract_data(json!({"question_0": {"type": "noul", "noul": 0.25}}));

    let (status, body) = ask(
        &gateway,
        "acme/decide",
        json!({"type": "predicate", "instructions": "Continue?"}),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["answers"][0]["probability"], 0.25);
    assert!(policy.asked().is_empty());
}

#[tokio::test]
async fn a_sealed_open_question_model_answers_the_callers_instructions() {
    let gateway = gateway(SealingPolicy::new(Lookup::Adapter(
        "sie_server.adapters.gliner2.decide:GLiNER2DecideAdapter",
        &[],
    )))
    .await;
    gateway
        .dispatcher
        .return_extract_data(json!({"question_0": {"type": "noul", "noul": 0.5}}));

    let (status, body) = ask(
        &gateway,
        CLASSIFIER,
        json!({"type": "predicate", "instructions": "Is it unsafe?"}),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(gateway.dispatcher.engines(), vec!["sealed"]);
}

#[tokio::test]
async fn a_sealed_model_on_an_adapter_without_decisions_is_refused() {
    let gateway = gateway(SealingPolicy::new(Lookup::Adapter(
        "sie_server.adapters.bert_flash:BertFlashAdapter",
        &[],
    )))
    .await;

    let (status, body) = ask(
        &gateway,
        CLASSIFIER,
        json!({"type": "predicate", "instructions": "Is it unsafe?"}),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["param"], "model");
    assert!(gateway.dispatcher.dispatched().is_empty());
}

#[tokio::test]
async fn a_failed_adapter_lookup_is_the_policys_response() {
    let gateway = gateway(SealingPolicy::new(Lookup::Failed)).await;

    let (status, body) = ask(
        &gateway,
        CLASSIFIER,
        json!({"type": "predicate", "name": "unsafe"}),
    )
    .await;

    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"]["code"], "LOOKUP_FAILED");
    assert!(gateway.dispatcher.dispatched().is_empty());
}
