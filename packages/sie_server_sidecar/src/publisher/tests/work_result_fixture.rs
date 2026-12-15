//! The result the sidecar publishes, checked against
//! `wire-fixtures/work_result.json`, the fixture the gateway reads too. A
//! field renamed, dropped, retyped or moved in `WorkResultRef`, `WorkResult`
//! or `UnitCounts` fails here, and so does a result that is not a named map.

use super::super::*;

const FIXTURE: &str = include_str!("../../../../wire-fixtures/work_result.json");

fn fixture(case: &str) -> serde_json::Value {
    let fixture: serde_json::Value =
        serde_json::from_str(FIXTURE).expect("work_result.json parses");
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

/// Decoded msgpack bytes.
fn decode(bytes: &[u8]) -> rmpv::Value {
    rmpv::decode::read_value(&mut &bytes[..]).expect("decode msgpack")
}

/// One encoded result as the gateway reads it, written as JSON. The result
/// and its `units` must be msgpack maps: a positional array would bind each
/// value to the reader's field at the same index.
fn as_json(decoded: &rmpv::Value) -> serde_json::Value {
    assert!(decoded.is_map(), "the work result is a msgpack map");
    let units = decoded
        .as_map()
        .unwrap()
        .iter()
        .find(|(key, _)| key.as_str() == Some("units"))
        .map(|(_, value)| value);
    if let Some(units) = units {
        assert!(units.is_map(), "units is a msgpack map");
    }
    serde_json::to_value(decoded).expect("work result as JSON")
}

fn assert_is(actual: &serde_json::Value, expected: &serde_json::Value, what: &str) {
    assert_eq!(
        keys(actual),
        keys(expected),
        "{what}: the keys of the work result and their order"
    );
    if let Some(units) = expected.get("units") {
        assert_eq!(
            keys(&actual["units"]),
            keys(units),
            "{what}: the keys of units and their order"
        );
    }
    assert_eq!(actual, expected, "{what}: the work result");
}

/// Publish `outcome` through the result encoder of the work queue and the one
/// of local ingest, and check that each writes the fixture case.
fn assert_matches(
    outcome: &ItemOutcome,
    timings: Option<Timings>,
    worker_direct: bool,
    executed_bundle_config_hash: Option<&str>,
    case: &str,
) {
    let expected = fixture(case);
    let view = WorkResultRef::from_outcome(
        outcome,
        "worker-1",
        timings,
        worker_direct,
        executed_bundle_config_hash,
    );
    let EncodedWorkResult::Single {
        bytes,
        oversized_bytes: None,
        ..
    } = encode_work_result_delivery(view, 1024 * 1024, false).expect("encode work result")
    else {
        panic!("{case}: expected one result message");
    };
    let local = build_work_result(
        outcome,
        "worker-1",
        timings,
        worker_direct,
        executed_bundle_config_hash,
    );
    let local = crate::local_ingest::encode_local_results(&[local]).expect("encode local results");
    let local = decode(&local);
    let local = local
        .as_array()
        .expect("local ingest answers an array of results");
    assert_eq!(local.len(), 1, "{case}: one local result");
    assert_is(
        &as_json(&decode(&bytes)),
        &expected,
        &format!("{case}, queue"),
    );
    assert_is(
        &as_json(&local[0]),
        &expected,
        &format!("{case}, local ingest"),
    );
}

/// The units as the sidecar reads them from the engine: a named map.
fn units_from_the_engine(units: &serde_json::Value) -> crate::ipc_types::UnitCounts {
    let bytes = rmp_serde::to_vec_named(units).expect("encode units");
    rmp_serde::from_slice(&bytes).expect("the sidecar decodes the engine's units")
}

fn full_outcome() -> ItemOutcome {
    ItemOutcome {
        work_item_id: "req-1.0".into(),
        request_id: "req-1".into(),
        item_index: 0,
        disposition: Disposition::PublishErrorAndAck,
        nak_delay_ms: None,
        result_msgpack: vec![0x81, 0xa1, b'x', 0x01],
        error: Some("the worker queue is full".into()),
        error_code: Some("QUEUE_FULL".into()),
        inference_ms: Some(17.5),
        tokenization_ms: Some(1.5),
        postprocessing_ms: Some(0.25),
        raw_output: None,
        units: Some(units_from_the_engine(&fixture("full")["units"])),
        retry_after_s: Some(2),
    }
}

fn full_timings() -> Timings {
    Timings {
        queue_ms: 4.25,
        payload_fetch_ms: 2.5,
    }
}

#[test]
fn a_full_work_result_is_the_fixture() {
    assert_matches(
        &full_outcome(),
        Some(full_timings()),
        true,
        Some("hash-1"),
        "full",
    );
}

/// A result over the transport limit is replaced by a compact error that
/// keeps every other field, `units` included, and still is a named map.
#[test]
fn an_oversized_full_work_result_keeps_the_fixture_fields() {
    let full = fixture("full");
    let mut outcome = full_outcome();
    outcome.result_msgpack = vec![0; 4096];
    let view = WorkResultRef::from_outcome(
        &outcome,
        "worker-1",
        Some(full_timings()),
        true,
        Some("hash-1"),
    );
    let EncodedWorkResult::Single {
        bytes,
        oversized_bytes: Some(_),
        ..
    } = encode_work_result_delivery(view, 1024, false).expect("encode work result")
    else {
        panic!("expected one compact error message");
    };
    let actual = as_json(&decode(&bytes));
    let mut expected = full.clone();
    expected["result_msgpack"] = serde_json::json!([]);
    expected["error_code"] = serde_json::json!(RESULT_PAYLOAD_TOO_LARGE_ERROR_CODE);
    expected["error"] = actual["error"].clone();
    assert!(
        actual["error"]
            .as_str()
            .is_some_and(|error| error.starts_with("Encoded result exceeds the transport limit")),
        "the compact error says why"
    );
    assert_is(&actual, &expected, "oversized full, queue");
}

#[test]
fn a_minimal_work_result_is_the_fixture() {
    let outcome = ItemOutcome {
        work_item_id: "req-2.0".into(),
        request_id: "req-2".into(),
        item_index: 0,
        disposition: Disposition::PublishErrorAndAck,
        nak_delay_ms: None,
        result_msgpack: Vec::new(),
        error: Some("model failed to load".into()),
        error_code: Some("MODEL_LOAD_FAILED".into()),
        inference_ms: None,
        tokenization_ms: None,
        postprocessing_ms: None,
        raw_output: None,
        units: None,
        retry_after_s: None,
    };
    assert_matches(&outcome, None, false, None, "minimal");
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
