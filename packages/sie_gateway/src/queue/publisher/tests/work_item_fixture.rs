//! The work item the gateway publishes, checked against
//! `wire-fixtures/work_item.json`, the fixture the readers of the work queue
//! check too. A field renamed, dropped, retyped or moved in `WorkItemRef`
//! fails here.

use super::super::*;

const FIXTURE: &str = include_str!("../../../../../wire-fixtures/work_item.json");

fn fixture(case: &str) -> serde_json::Value {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("work_item.json parses");
    fixture[case].clone()
}

/// The keys of a JSON object, in order.
fn keys(value: &serde_json::Value) -> Vec<String> {
    value
        .as_object()
        .expect("an object")
        .keys()
        .cloned()
        .collect()
}

/// The item as a worker decodes it: the msgpack map `to_vec_named` writes,
/// read back as JSON.
fn published(item: &WorkItemRef<'_>) -> serde_json::Value {
    let bytes = rmp_serde::to_vec_named(item).expect("encode work item");
    let decoded: rmpv::Value =
        rmpv::decode::read_value(&mut bytes.as_slice()).expect("decode work item");
    assert!(decoded.is_map(), "the work item is a msgpack map");
    serde_json::to_value(&decoded).expect("work item as JSON")
}

fn assert_matches(item: &WorkItemRef<'_>, case: &str) {
    let expected = fixture(case);
    let actual = published(item);
    assert_eq!(
        keys(&actual),
        keys(&expected),
        "{case}: the keys of the work item and their order"
    );
    assert_eq!(actual, expected, "{case}: the work item");
}

#[test]
fn a_full_work_item_is_the_fixture() {
    let item = rmpv::Value::Map(vec![("text".into(), "hello".into())]);
    let query_item = rmpv::Value::Map(vec![("text".into(), "query".into())]);
    let score_items = vec![
        rmpv::Value::Map(vec![("text".into(), "first".into())]),
        rmpv::Value::Map(vec![("text".into(), "second".into())]),
    ];
    let output_types = vec!["dense".to_string(), "sparse".to_string()];
    let labels = vec!["person".to_string(), "place".to_string()];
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
        display_model: requested_model_on_wire("acme/model", "acme/model:fast"),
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
    assert_matches(&full, "full");
}

#[test]
fn a_minimal_work_item_is_the_fixture() {
    let minimal = WorkItemRef {
        work_item_id: "req-2.0",
        request_id: "req-2",
        item_index: 0,
        total_items: 1,
        operation: "encode",
        model_id: "acme/model",
        profile_id: "default",
        display_model: requested_model_on_wire("acme/model", "acme/model"),
        engine: "",
        pool_name: "default",
        admission_pool: "",
        machine_profile: "l4",
        item: None,
        payload_ref: None,
        output_types: None,
        instruction: None,
        is_query: false,
        options: None,
        query_item: None,
        query_payload_ref: None,
        score_items: None,
        labels: None,
        output_schema: None,
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: "",
        router_id: "gateway-1",
        reply_subject: "_INBOX.gateway-1.req-2",
        timestamp: 1_700_000_000.5,
        deadline: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
        accepts_result_chunks: false,
        traceparent: None,
        tracestate: None,
    };
    assert_matches(&minimal, "minimal");
}

#[test]
fn the_minimal_keys_are_the_full_keys_in_the_same_order() {
    let full = keys(&fixture("full"));
    let minimal = keys(&fixture("minimal"));
    let kept: Vec<&String> = full.iter().filter(|key| minimal.contains(key)).collect();
    assert_eq!(
        kept,
        minimal.iter().collect::<Vec<_>>(),
        "every minimal key is a full key, in the full order"
    );
}
