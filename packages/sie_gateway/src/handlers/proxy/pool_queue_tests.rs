//! A model whose config sets no `pool` belongs to the pool `default`, and the
//! workers of a pool with a queue of its own do not load it. Pins what a call
//! for such a model answers when it names such a pool, and that a pool whose
//! workers do serve the model answers as it always did.

use super::*;
use crate::handlers::test_support::{
    Dispatched, TestGateway, HYBRID_GENERATE_MODEL, LOCAL_ENCODE_MODEL, LOCAL_LANE,
};
use axum::body::to_bytes;
use axum::http::Method;

/// The queue pool of the test gateway's second local lane.
const OWN_QUEUE: &str = "company-a";
const OWN_QUEUE_LANE: (&str, &str, &str) = (OWN_QUEUE, LOCAL_LANE.1, LOCAL_LANE.2);

/// An encode model assigned to [`OWN_QUEUE`].
const ASSIGNED_MODEL: &str = "\
sie_id: acme/assigned
hf_id: acme/assigned
pool: company-a
tasks:
  encode:
    dense:
      dim: 2
profiles:
  default:
    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter
    max_batch_tokens: 4096
";

async fn gateway(models: &[&str]) -> TestGateway {
    let mut gateway = TestGateway::with_local_queue_pool(models, OWN_QUEUE).await;
    gateway.set_request_timeout(0.2);
    gateway
}

/// Create the logical pool `name` over `queue_pool`, as `POST /v1/pools` does.
async fn create_logical_pool(gateway: &TestGateway, name: &str, queue_pool: &str) {
    gateway
        .state
        .pool_manager
        .create_pool_with_caps_on_queue(
            name,
            queue_pool,
            std::collections::HashMap::from([(LOCAL_LANE.1.to_string(), 1)]),
            std::collections::HashMap::new(),
            None,
            None,
            0,
            Vec::new(),
        )
        .await
        .expect("pool");
}

/// The status and body of one call that names a pool in `header`.
async fn call(gateway: &TestGateway, model: &str, header: (&str, &str)) -> (u16, Value) {
    let state = Arc::clone(&gateway.state);
    let chat = model == "acme/chat";
    let (uri, body) = if chat {
        (
            "/v1/chat/completions".to_string(),
            json!({
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
            }),
        )
    } else {
        (
            format!("/v1/encode/{model}"),
            json!({"items": [{"text": "hello"}]}),
        )
    };
    let request = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json")
        .header(header.0, header.1)
        .body(Body::from(serde_json::to_vec(&body).expect("body")))
        .expect("request");
    let response = if chat {
        proxy_chat(State(state), request).await
    } else {
        proxy_request(State(state), request, "encode")
            .await
            .into_response()
    };
    answer(response).await
}

async fn answer(response: Response) -> (u16, Value) {
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// The pools that wait for a worker.
fn waiting_pools(gateway: &TestGateway) -> Vec<String> {
    gateway
        .state
        .demand_tracker
        .active_lanes()
        .iter()
        .map(|lane| lane.pool().to_string())
        .collect()
}

fn dispatched_pools(gateway: &TestGateway) -> Vec<String> {
    gateway
        .dispatcher
        .dispatched()
        .into_iter()
        .map(|Dispatched { pool, .. }| pool)
        .collect()
}

fn refusal(pool: &str) -> String {
    format!(
        "Model is assigned to pool 'default', but request targeted pool '{pool}'. \
         The workers of its queue 'company-a' serve only models whose config sets \
         `pool: company-a`"
    )
}

#[tokio::test]
async fn a_pool_with_its_own_queue_refuses_a_model_of_the_default_pool() {
    for header in [
        ("X-SIE-Pool", "company-a"),
        ("X-SIE-Pool", "Company-A"),
        ("X-SIE-MACHINE-PROFILE", "company-a/l4"),
    ] {
        let gateway = gateway(&[LOCAL_ENCODE_MODEL, HYBRID_GENERATE_MODEL]).await;
        let (status, body) = call(&gateway, "acme/local", header).await;
        assert_eq!(status, 400, "{header:?}: {body}");
        assert_eq!(
            body,
            json!({"detail": {"code": "INVALID_REQUEST", "message": refusal("company-a")}}),
            "{header:?}"
        );
        let (status, body) = call(&gateway, "acme/chat", header).await;
        assert_eq!(status, 400, "{header:?}: {body}");
        assert_eq!(body["error"]["message"], refusal("company-a"), "{header:?}");
        assert_eq!(body["error"]["param"], "X-SIE-Pool", "{header:?}");
        assert_eq!(waiting_pools(&gateway), Vec::<String>::new(), "{header:?}");
    }
}

#[tokio::test]
async fn native_generation_refuses_the_model_too() {
    let gateway = gateway(&[HYBRID_GENERATE_MODEL]).await;
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/generate/acme/chat")
        .header("content-type", "application/json")
        .header("X-SIE-Pool", OWN_QUEUE)
        .body(Body::from(
            json!({"prompt": "hello", "max_new_tokens": 4}).to_string(),
        ))
        .expect("request");
    let (status, body) = answer(
        proxy_request(State(Arc::clone(&gateway.state)), request, "generate")
            .await
            .into_response(),
    )
    .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["message"], refusal(OWN_QUEUE));
    assert_eq!(body["error"]["param"], "pool");
}

/// The reported case: the worker is ready, and it serves other models.
#[tokio::test]
async fn a_ready_worker_of_that_queue_changes_nothing() {
    let gateway = gateway(&[LOCAL_ENCODE_MODEL, ASSIGNED_MODEL]).await;
    gateway.add_worker("own", OWN_QUEUE_LANE, &[]).await;
    let (status, body) = call(&gateway, "acme/local", ("X-SIE-Pool", OWN_QUEUE)).await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["detail"]["message"], refusal(OWN_QUEUE));
    assert_eq!(dispatched_pools(&gateway), Vec::<String>::new());
}

#[tokio::test]
async fn a_logical_pool_over_that_queue_refuses_the_model_too() {
    let gateway = gateway(&[LOCAL_ENCODE_MODEL]).await;
    create_logical_pool(&gateway, "tenant-a", OWN_QUEUE).await;
    let (status, body) = call(&gateway, "acme/local", ("X-SIE-Pool", "tenant-a")).await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["detail"]["message"], refusal("tenant-a"));
}

#[tokio::test]
async fn a_model_assigned_to_that_pool_waits_for_a_worker_and_is_served() {
    let gateway = gateway(&[LOCAL_ENCODE_MODEL, ASSIGNED_MODEL]).await;
    for header in [
        ("X-SIE-Pool", "company-a"),
        ("X-SIE-MACHINE-PROFILE", "company-a/l4"),
    ] {
        let (status, body) = call(&gateway, "acme/assigned", header).await;
        assert_eq!(status, 503, "{header:?}: {body}");
        assert_eq!(body["error"]["code"], "PROVISIONING", "{header:?}");
        assert_eq!(waiting_pools(&gateway), [OWN_QUEUE], "{header:?}");
    }
    gateway.add_worker("own", OWN_QUEUE_LANE, &[]).await;
    let (status, body) = call(&gateway, "acme/assigned", ("X-SIE-Pool", OWN_QUEUE)).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(dispatched_pools(&gateway), [OWN_QUEUE]);
}

#[tokio::test]
async fn a_logical_pool_over_the_shared_queue_waits_for_a_worker() {
    let gateway = gateway(&[LOCAL_ENCODE_MODEL]).await;
    create_logical_pool(&gateway, "tenant-b", LOCAL_LANE.0).await;
    for header in [
        ("X-SIE-Pool", "tenant-b"),
        ("X-SIE-Pool", "default"),
        ("X-SIE-MACHINE-PROFILE", "tenant-b/l4"),
        ("X-SIE-MACHINE-PROFILE", "l4"),
    ] {
        let (status, body) = call(&gateway, "acme/local", header).await;
        assert_eq!(status, 503, "{header:?}: {body}");
        assert_eq!(body["error"]["code"], "PROVISIONING", "{header:?}");
        assert_eq!(waiting_pools(&gateway), [LOCAL_LANE.0], "{header:?}");
    }
}

/// A deployment may run workers in a queue of its own that serve the complete
/// default catalog. They report the default pool's config hash.
#[tokio::test]
async fn a_worker_that_serves_the_default_catalog_in_that_queue_is_used() {
    let gateway = gateway(&[LOCAL_ENCODE_MODEL]).await;
    let (pool, machine_profile, bundle) = OWN_QUEUE_LANE;
    let status = crate::types::WorkerStatusMessage {
        name: "shared-catalog".to_string(),
        ready: true,
        gpu_count: 1,
        machine_profile: machine_profile.to_string(),
        pool_name: pool.to_string(),
        bundle: bundle.to_string(),
        bundle_config_hash: gateway
            .state
            .model_registry
            .compute_bundle_config_hash_for_pool(bundle, LOCAL_LANE.0),
        ..Default::default()
    };
    gateway
        .state
        .registry
        .update_worker("http://shared-catalog:8080", status)
        .await;
    let (status, body) = call(&gateway, "acme/local", ("X-SIE-Pool", OWN_QUEUE)).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(dispatched_pools(&gateway), [OWN_QUEUE]);
}

/// Governs generation of `acme/chat` on the lane of [`OWN_QUEUE`].
struct OnOwnQueue;

impl crate::server::GenerationRoutePolicy for OnOwnQueue {
    fn resolve(
        &self,
        customer_model: &str,
        _intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        let (pool, machine_profile, bundle) = OWN_QUEUE_LANE;
        (customer_model == "acme/chat").then(|| GovernedGenerationRoute {
            model: "acme/chat".to_string(),
            bundle: bundle.to_string(),
            pool: pool.to_string(),
            machine_profile: machine_profile.to_string(),
        })
    }
}

impl ModelAccessPolicy for OnOwnQueue {
    fn visible(&self, _resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        true
    }

    fn generation_route_policy(&self) -> Option<&dyn crate::server::GenerationRoutePolicy> {
        Some(self)
    }
}

/// The deployment chose the queue, so the caller cannot correct the pool.
#[tokio::test]
async fn a_governed_route_to_that_queue_waits_for_a_worker() {
    let mut gateway = gateway(&[HYBRID_GENERATE_MODEL]).await;
    gateway.install_policy(Arc::new(OnOwnQueue));
    let (status, body) = call(&gateway, "acme/chat", ("X-SIE-Pool", OWN_QUEUE)).await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(waiting_pools(&gateway), [OWN_QUEUE]);
}
