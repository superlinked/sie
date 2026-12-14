//! Sorted-key JSON for hashes and generated artifacts.
//!
//! The gateway builds `serde_json` with `preserve_order`, so a
//! `serde_json::Value` object serialises its keys in insertion order. That
//! is what request forwarding needs: a caller's `json_schema` property
//! order decides the order a constrained decoder emits fields in, so it
//! must reach the worker untouched.
//!
//! Anything whose bytes are compared across processes or languages (a
//! content hash matched against another service, a checked-in generated
//! file) must not depend on insertion order. Those call sites run their
//! value through [`sorted`] before serialising, which reproduces the
//! sorted-key output of Python's `json.dumps(..., sort_keys=True)`: object
//! keys ordered by Unicode code point, recursively, arrays left in place.

use serde_json::{Map, Value};

/// Return `value` with every object's keys sorted, recursively.
///
/// Rust `String` ordering is byte-wise UTF-8, which orders the same as
/// Unicode code points, so the result matches Python's `sort_keys=True`.
pub fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_unstable_by_key(|(key, _)| *key);
            let mut out = Map::with_capacity(entries.len());
            for (key, child) in entries {
                out.insert(key.clone(), sorted(child));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

/// Serialise `value` as compact JSON with every object's keys sorted.
pub fn to_sorted_string(value: &Value) -> String {
    serde_json::to_string(&sorted(value)).expect("serde_json::Value always serialises")
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    /// The bytes every runtime hashes for `bundle_config_hash`. The Python
    /// encoder (`sie_sdk.canonical_json`) asserts the same vectors.
    #[test]
    fn shared_canonical_json_vectors_match_text_and_digest() {
        let vectors: Value = serde_json::from_str(include_str!(
            "../../../conformance/bundle_config_hash/canonical_json_vectors.json"
        ))
        .expect("valid shared canonical JSON vectors");
        let cases = vectors["cases"].as_array().expect("cases array");
        assert!(!cases.is_empty());
        for case in cases {
            let name = case["name"].as_str().expect("case name");
            let canonical = to_sorted_string(&case["items"]);
            assert_eq!(
                canonical,
                case["canonical"].as_str().expect("canonical text"),
                "{name}"
            );
            let digest = Sha256::digest(canonical.as_bytes());
            let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
            assert_eq!(hex, case["sha256"].as_str().expect("sha256"), "{name}");
        }
    }

    #[test]
    fn sorted_orders_keys_recursively_and_keeps_array_order() {
        let value: Value = serde_json::from_str(
            r#"{"zeta":{"b":1,"a":[{"y":1,"x":2},3]},"alpha":null,"Mid":true}"#,
        )
        .unwrap();
        assert_eq!(
            to_sorted_string(&value),
            r#"{"Mid":true,"alpha":null,"zeta":{"a":[{"x":2,"y":1},3],"b":1}}"#
        );
    }

    #[test]
    fn sorted_output_does_not_depend_on_input_order() {
        let a: Value = serde_json::from_str(r#"{"b":{"d":1,"c":2},"a":0}"#).unwrap();
        let b: Value = serde_json::from_str(r#"{"a":0,"b":{"c":2,"d":1}}"#).unwrap();
        assert_ne!(
            serde_json::to_string(&a).unwrap(),
            serde_json::to_string(&b).unwrap(),
            "preserve_order must keep the caller's key order in plain serialisation"
        );
        assert_eq!(to_sorted_string(&a), to_sorted_string(&b));
    }
}
