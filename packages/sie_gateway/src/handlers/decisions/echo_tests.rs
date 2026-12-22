//! The decision parsers refuse an unknown field and name it in `param`. A
//! name over 64 characters is cut to its first 64, counted in characters, so
//! a multibyte name is cut whole.

use super::*;
use serde_json::json;

/// The `param` of each refusal of an unknown field `name`.
fn refused_params(name: &str) -> Vec<(&'static str, String)> {
    let param = |result: Result<_, Invalid>| match result {
        Ok(_) => panic!("accepted"),
        Err(invalid) => invalid.param.unwrap_or_default(),
    };
    vec![
        (
            "a decisions field",
            param(normalize_request(&json!({ name: 1 })).map(|_| ())),
        ),
        (
            "a fixed decisions field",
            param(normalize_fixed_request(&json!({ name: 1 }), &[]).map(|_| ())),
        ),
    ]
}

#[test]
fn a_short_name_is_repeated_whole() {
    for (case, param) in refused_params("short_name") {
        assert_eq!(param, "short_name", "{case}");
    }
}

#[test]
fn a_long_name_is_cut_at_64_characters() {
    for unit in ["k", "é"] {
        let (long, cut) = (unit.repeat(10_000), unit.repeat(64));
        for (case, param) in refused_params(&long) {
            assert_eq!(param, cut, "{case} {unit}");
        }
    }
}
