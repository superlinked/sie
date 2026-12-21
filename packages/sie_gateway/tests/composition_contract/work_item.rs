//! The work item a composition encodes through `sie_gateway::composition`,
//! checked against `wire-fixtures/work_item.json`, the message the gateway
//! publishes and the workers read.

use sie_gateway::composition::queue::{
    encode_work_items, GenerateInput, GenerateParams, WorkItemRef,
};
use sie_gateway::composition::types::FallbackTrigger;

const FIXTURE: &str = include_str!("../../../wire-fixtures/work_item.json");

fn fixture(case: &str) -> serde_json::Value {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("work_item.json parses");
    fixture[case].clone()
}

/// The keys of a JSON object, in order.
fn keys(value: &serde_json::Value) -> Vec<&String> {
    value.as_object().expect("a map").keys().collect()
}

/// The batch as a worker decodes it, read back as JSON.
fn encoded(items: &[WorkItemRef<'_>]) -> Vec<serde_json::Value> {
    let bytes = encode_work_items(items).expect("encode work items");
    let mut rest = bytes.as_slice();
    let decoded = rmpv::decode::read_value(&mut rest).expect("decode work items");
    assert!(rest.is_empty(), "one msgpack value and nothing after it");
    decoded
        .as_array()
        .expect("the batch is a msgpack array")
        .iter()
        .map(|item| {
            assert!(item.is_map(), "a work item is a msgpack map");
            serde_json::to_value(item).expect("work item as JSON")
        })
        .collect()
}

fn assert_matches(actual: &serde_json::Value, case: &str) {
    let expected = fixture(case);
    assert_eq!(keys(actual), keys(&expected), "{case}: the keys in order");
    assert_eq!(actual, &expected, "{case}: the work item");
}

/// The full item names every field and no `..`, so a new field fails to
/// compile here and is a visible change. The minimal item sets only what the
/// fixture sets and takes the rest from `Default`, as a composition may.
#[test]
fn a_composition_encodes_the_fixture_work_items() {
    let item = rmpv::Value::Map(vec![("text".into(), "hello".into())]);
    let query_item = rmpv::Value::Map(vec![("text".into(), "query".into())]);
    let score_items = [
        rmpv::Value::Map(vec![("text".into(), "first".into())]),
        rmpv::Value::Map(vec![("text".into(), "second".into())]),
    ];
    let output_types = ["dense".to_string(), "sparse".to_string()];
    let labels = ["person".to_string(), "place".to_string()];
    let options = serde_json::json!({"truncate": true});
    let output_schema = serde_json::json!({"type": "object"});
    let generate = GenerateParams {
        input: GenerateInput::Prompt {
            prompt: "Hello".to_string(),
        },
        max_new_tokens: 16,
        temperature: Some(0.5),
        ..Default::default()
    };
    let sha256 = "0".repeat(64);
    let full = WorkItemRef {
        work_item_id: "req-1.0",
        request_id: "req-1",
        item_index: 0,
        total_items: 2,
        operation: "encode",
        model_id: "acme/model:fast",
        profile_id: "fast",
        display_model: Some("acme/model"),
        engine: "pytorch",
        pool_name: "default",
        admission_pool: "tenant",
        machine_profile: "l4",
        item: Some(&item),
        payload_ref: Some("payloads/req-1/0"),
        output_types: Some(&output_types),
        instruction: Some("search_document"),
        is_query: true,
        options: Some(&options),
        query_item: Some(&query_item),
        query_payload_ref: Some("payloads/req-1/query"),
        score_items: Some(&score_items),
        labels: Some(&labels),
        output_schema: Some(&output_schema),
        generate: Some(&generate),
        routing_key: Some("session-1"),
        prompt_cache_key: Some("cache-1"),
        bundle_config_hash: "hash-1",
        router_id: "gateway-1",
        reply_subject: "_INBOX.gateway-1.req-1",
        timestamp: 1_700_000_000.5,
        deadline: Some(1_700_000_120.5),
        fallback_reason: Some(FallbackTrigger::Saturated),
        numerical_admission_sha256: Some(&sha256),
        accepts_result_chunks: true,
        traceparent: Some("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"),
        tracestate: Some("vendor=value"),
    };
    let minimal = WorkItemRef {
        work_item_id: "req-2.0",
        request_id: "req-2",
        total_items: 1,
        operation: "encode",
        model_id: "acme/model",
        profile_id: "default",
        pool_name: "default",
        machine_profile: "l4",
        router_id: "gateway-1",
        reply_subject: "_INBOX.gateway-1.req-2",
        timestamp: 1_700_000_000.5,
        ..Default::default()
    };

    let batch = encoded(&[full, minimal]);

    assert_eq!(batch.len(), 2);
    assert_matches(&batch[0], "full");
    assert_matches(&batch[1], "minimal");
}
