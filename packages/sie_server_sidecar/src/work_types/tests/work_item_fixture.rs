//! The sidecar reads the work item the gateway publishes, as pinned by
//! `wire-fixtures/work_item.json`. The gateway checks that it writes that
//! fixture, so a field the two sides disagree on fails one of them.

use super::super::*;

const FIXTURE: &str = include_str!("../../../../wire-fixtures/work_item.json");

/// Fields the gateway writes and the sidecar does not read, each with the
/// reason. Every other field of the fixture is read.
const NOT_READ: &[(&str, &str)] = &[(
    "display_model",
    "gateway-only: the model id the caller asked for, written when it differs from model_id; the worker runs model_id",
)];

fn fixture(case: &str) -> serde_json::Value {
    let fixture: serde_json::Value = serde_json::from_str(FIXTURE).expect("work_item.json parses");
    fixture[case].clone()
}

fn not_read(key: &str) -> bool {
    NOT_READ.iter().any(|(field, _)| *field == key)
}

/// The fixture case as msgpack bytes, read as a `WorkItem` and written back
/// as JSON, so each field the sidecar read can be compared with the fixture.
fn read(case: &serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
    let bytes = rmp_serde::to_vec_named(case).expect("encode the fixture");
    let item: WorkItem = rmp_serde::from_slice(&bytes).expect("the sidecar decodes the work item");
    match serde_json::to_value(&item).expect("work item as JSON") {
        serde_json::Value::Object(fields) => fields,
        other => panic!("a work item is an object, not {other}"),
    }
}

#[test]
fn every_field_of_a_full_work_item_is_read_or_listed_as_not_read() {
    let full = fixture("full");
    let read = read(&full);
    for (key, value) in full.as_object().expect("an object") {
        if not_read(key) {
            assert!(
                !read.contains_key(key),
                "{key} is read, so drop it from NOT_READ"
            );
        } else {
            assert_eq!(read.get(key), Some(value), "{key} as the sidecar reads it");
        }
    }
    let unknown: Vec<&String> = read
        .keys()
        .filter(|key| !full.as_object().unwrap().contains_key(*key))
        .collect();
    assert!(
        unknown.is_empty(),
        "the sidecar reads fields the gateway does not write: {unknown:?}"
    );
}

/// How each field a minimal work item omits reads: the exact value it
/// defaults to, or `None` for a field written back only when it is set.
fn minimal_defaults() -> Vec<(&'static str, Option<serde_json::Value>)> {
    vec![
        ("admission_pool", Some(serde_json::json!(""))),
        ("deadline", None),
        ("fallback_reason", None),
        ("generate", Some(serde_json::Value::Null)),
        ("numerical_admission_sha256", None),
        ("prompt_cache_key", Some(serde_json::Value::Null)),
        ("routing_key", Some(serde_json::Value::Null)),
        ("traceparent", Some(serde_json::Value::Null)),
        ("tracestate", Some(serde_json::Value::Null)),
    ]
}

#[test]
fn a_minimal_work_item_reads_its_fields_and_defaults_the_rest() {
    let minimal = fixture("minimal");
    let mut expected = minimal.as_object().expect("an object").clone();
    for (key, default) in minimal_defaults() {
        assert!(
            !expected.contains_key(key),
            "{key} is in the minimal item, so drop it from minimal_defaults"
        );
        if let Some(default) = default {
            expected.insert(key.to_string(), default);
        }
    }
    assert_eq!(
        read(&minimal),
        expected,
        "the minimal item as the sidecar reads it"
    );
}

#[test]
fn every_field_a_minimal_work_item_omits_has_an_exact_default() {
    let full = fixture("full");
    let minimal = fixture("minimal");
    let omitted: std::collections::BTreeSet<&str> = full
        .as_object()
        .expect("an object")
        .keys()
        .map(String::as_str)
        .filter(|key| minimal.get(*key).is_none() && !not_read(key))
        .collect();
    let listed: std::collections::BTreeSet<&str> =
        minimal_defaults().into_iter().map(|(key, _)| key).collect();
    assert_eq!(omitted, listed, "the fields minimal_defaults covers");
}

#[test]
fn the_fields_not_read_are_fields_of_the_fixture() {
    let full = fixture("full");
    for (field, reason) in NOT_READ {
        assert!(
            full.get(field).is_some(),
            "{field} is not a field of the work item"
        );
        assert!(!reason.is_empty(), "{field} states why it is not read");
    }
}
