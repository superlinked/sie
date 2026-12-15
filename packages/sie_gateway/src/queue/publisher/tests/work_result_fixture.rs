//! The gateway reads the result a worker publishes, as pinned by
//! `wire-fixtures/work_result.json`. The worker sidecar checks that it writes
//! that fixture, so a field the two sides disagree on fails one of them.

use super::super::*;

const FIXTURE: &str = include_str!("../../../../../wire-fixtures/work_result.json");

/// Fields the gateway reads and no worker encoder in this repository writes,
/// each with the reason. They are optional on the wire, so a result without
/// them reads them as `None`. A dotted name is a field of `units`.
const NOT_WRITTEN: &[(&str, &str)] = &[
    (
        "execution_identity_sha256",
        "an optional digest of the deployment that ran the item; the worker sidecar does not stamp it",
    ),
    (
        "execution_binding_sha256",
        "an optional digest of the release and route that ran the item; the worker sidecar does not stamp it",
    ),
    (
        "units.gpu_second",
        "set only by a dispatcher on sealed custom lanes; the engine and the worker sidecar never count it",
    ),
];

fn fixture(case: &str) -> serde_json::Value {
    let fixture: serde_json::Value =
        serde_json::from_str(FIXTURE).expect("work_result.json parses");
    fixture[case].clone()
}

/// A fixture value as the msgpack a worker writes: `result_msgpack` is a bin,
/// every object a map with its keys in fixture order.
fn wire(value: &serde_json::Value, key: Option<&str>) -> rmpv::Value {
    match value {
        serde_json::Value::Array(bytes) if key == Some("result_msgpack") => rmpv::Value::Binary(
            bytes
                .iter()
                .map(|byte| u8::try_from(byte.as_u64().expect("a byte")).expect("a byte"))
                .collect(),
        ),
        serde_json::Value::Object(fields) => rmpv::Value::Map(
            fields
                .iter()
                .map(|(name, field)| (name.as_str().into(), wire(field, Some(name))))
                .collect(),
        ),
        serde_json::Value::Array(items) => {
            rmpv::Value::Array(items.iter().map(|item| wire(item, None)).collect())
        }
        serde_json::Value::Null => rmpv::Value::Nil,
        serde_json::Value::Bool(flag) => (*flag).into(),
        serde_json::Value::String(text) => text.as_str().into(),
        serde_json::Value::Number(number) => match number.as_u64() {
            Some(integer) => integer.into(),
            None => number.as_f64().expect("a number").into(),
        },
    }
}

/// The result as the gateway's inbox decodes it, written back as JSON.
fn read(value: &rmpv::Value) -> serde_json::Value {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, value).expect("encode the fixture");
    let Some(InboxWork::Result(result)) = inbox_work_for_payload(&bytes, |_| true) else {
        panic!("the gateway decodes the work result");
    };
    serde_json::to_value(*result).expect("work result as JSON")
}

/// Remove each `NOT_WRITTEN` field from `read`, checking it read as `None`.
fn strip_not_written(read: &mut serde_json::Value) {
    for (path, _) in NOT_WRITTEN {
        let (parent, field) = match path.split_once('.') {
            Some((parent, field)) => (&mut read[parent], field),
            None => (&mut *read, *path),
        };
        if let Some(fields) = parent.as_object_mut() {
            assert_eq!(
                fields.remove(field),
                Some(serde_json::Value::Null),
                "{path} reads as None when the worker leaves it out"
            );
        }
    }
}

#[test]
fn every_field_of_a_full_work_result_is_read() {
    let full = fixture("full");
    let mut read = read(&wire(&full, None));
    assert!(
        read["units"].get("gpu_second").is_some(),
        "the gateway's units carry gpu_second"
    );
    strip_not_written(&mut read);
    assert_eq!(read, full, "the full result as the gateway reads it");
}

/// How each field a minimal work result omits reads.
fn minimal_defaults() -> Vec<(&'static str, serde_json::Value)> {
    vec![
        ("executed_bundle_config_hash", serde_json::Value::Null),
        ("retry_after_s", serde_json::Value::Null),
        ("units", serde_json::Value::Null),
    ]
}

#[test]
fn a_minimal_work_result_reads_its_fields_and_defaults_the_rest() {
    let minimal = fixture("minimal");
    let mut expected = minimal.as_object().expect("an object").clone();
    for (key, default) in minimal_defaults() {
        assert!(
            !expected.contains_key(key),
            "{key} is in the minimal result, so drop it from minimal_defaults"
        );
        expected.insert(key.to_string(), default);
    }
    let mut read = read(&wire(&minimal, None));
    strip_not_written(&mut read);
    assert_eq!(
        read,
        serde_json::Value::Object(expected),
        "the minimal result as the gateway reads it"
    );
}

#[test]
fn every_field_a_minimal_work_result_omits_has_an_exact_default() {
    let full = fixture("full");
    let minimal = fixture("minimal");
    let omitted: std::collections::BTreeSet<&str> = full
        .as_object()
        .expect("an object")
        .keys()
        .map(String::as_str)
        .filter(|key| minimal.get(*key).is_none())
        .collect();
    let listed: std::collections::BTreeSet<&str> =
        minimal_defaults().into_iter().map(|(key, _)| key).collect();
    assert_eq!(omitted, listed, "the fields minimal_defaults covers");
}

/// Units travel as a named map, so the gateway binds each count by its key.
/// The sidecar declares the tail of `UnitCounts` in another order than the
/// gateway, which is harmless only because no encoder writes it as an array.
#[test]
fn units_are_read_by_key_whatever_their_order() {
    let full = fixture("full");
    let mut reversed = wire(&full, None);
    if let rmpv::Value::Map(fields) = &mut reversed {
        for (key, value) in fields.iter_mut() {
            if let (Some("units"), rmpv::Value::Map(units)) = (key.as_str(), value) {
                units.reverse();
            }
        }
    }
    let mut read = read(&reversed);
    strip_not_written(&mut read);
    assert_eq!(read, full, "units read in reverse key order");
}

#[test]
fn the_fields_not_written_are_fields_the_gateway_reads() {
    let read = read(&wire(&fixture("full"), None));
    for (path, reason) in NOT_WRITTEN {
        let found = match path.split_once('.') {
            Some((parent, field)) => read[parent].get(field),
            None => read.get(*path),
        };
        assert!(found.is_some(), "{path} is not a field the gateway reads");
        assert!(!reason.is_empty(), "{path} states why it is not written");
    }
}
