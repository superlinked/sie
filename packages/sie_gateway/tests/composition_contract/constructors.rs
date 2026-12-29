//! How a composition builds the crate's types so that a new field does not
//! break it.
//!
//! A type with a constructor or a `Default` is built from that, with struct
//! update syntax for the rest. The tests pin the values the caller did not
//! set. A type whose every field is required has neither, and is built with
//! every field named.

use std::collections::HashMap;
use std::time::Duration;

use sie_gateway::composition::{observability, queue, server, state, types};

const ADAPTER: &str = "sie_server.adapters.bge_m3";

fn profile() -> types::ProfileConfig {
    types::ProfileConfig {
        adapter_path: Some(format!("{ADAPTER}:Adapter")),
        ..Default::default()
    }
}

fn model(profile: types::ProfileConfig) -> types::ModelConfig {
    types::ModelConfig::new(
        "test/model",
        Some("abc123".to_string()),
        HashMap::from([("default".to_string(), profile)]),
        Some("bench".to_string()),
    )
}

/// A registry with two bundles that serve the same adapter.
fn registry() -> state::ModelRegistry {
    let registry = state::ModelRegistry::new("/nonexistent", "/nonexistent", false);
    registry.install_bundles(vec![
        types::BundleInfo::new("alpha", 20, vec![ADAPTER.to_string()], "candle"),
        types::BundleInfo::new("beta", 10, vec![ADAPTER.to_string()], "pytorch"),
    ]);
    registry
}

#[test]
fn a_bundle_keeps_its_name_priority_adapters_and_engine() {
    let registry = registry();
    registry
        .add_model_config(model(profile()))
        .expect("a model");

    assert_eq!(registry.get_model_bundles("test/model"), ["beta", "alpha"]);
    assert_eq!(
        registry
            .resolve_bundle_with_engine("test/model", None, Some("candle"))
            .ok()
            .as_deref(),
        Some("alpha")
    );
}

#[test]
fn a_model_declares_only_what_the_caller_set() {
    let config = types::ModelConfig {
        max_sequence_length: Some(8192),
        ..model(profile())
    };

    // The same as decoding a model that omits every other key.
    let decoded: types::ModelConfig = serde_json::from_value(serde_json::json!({
        "name": "test/model",
        "hf_revision": "abc123",
        "pool": "bench",
        "max_sequence_length": 8192,
        "profiles": {"default": {"adapter_path": format!("{ADAPTER}:Adapter")}},
    }))
    .expect("a model config");
    assert_eq!(
        serde_json::to_value(&config).expect("json"),
        serde_json::to_value(&decoded).expect("json")
    );

    let registry = registry();
    registry.add_model_config(config).expect("a model");
    let entry = registry.get_model_info("test/model").expect("an entry");
    assert_eq!(entry.pool.as_deref(), Some("bench"));
    assert_eq!(entry.info_extras.revision.as_deref(), Some("abc123"));
}

#[test]
fn a_default_profile_is_empty_and_the_registry_refuses_it() {
    let empty: types::ProfileConfig =
        serde_json::from_value(serde_json::json!({})).expect("an empty profile");
    assert_eq!(
        serde_json::to_value(types::ProfileConfig::default()).expect("json"),
        serde_json::to_value(empty).expect("json")
    );

    let config = || model(types::ProfileConfig::default());
    let refusals = [
        registry().add_model_config(config()).err(),
        registry()
            .replace_model_configs_authoritative(vec![config()])
            .err(),
    ];
    for refusal in refusals {
        let refusal = refusal.expect("a refusal");
        assert!(refusal.contains("missing adapter_path"), "{refusal}");
    }
}

#[test]
fn a_model_entry_starts_with_no_bundle_to_serve_it() {
    let types::ModelEntry {
        name,
        canonical_base_model,
        canonical_profile,
        pool,
        bundles,
        adapter_modules,
        profile_names,
        profile_configs,
        info_extras,
    } = types::ModelEntry::new("test/model:long", "test/model", "long");

    assert_eq!(name, "test/model:long");
    assert_eq!(canonical_base_model, "test/model");
    assert_eq!(canonical_profile, "long");
    assert_eq!(pool, None);
    assert!(bundles.is_empty());
    assert!(adapter_modules.is_empty());
    assert!(profile_names.is_empty());
    assert!(profile_configs.is_empty());
    assert_eq!(info_extras.revision, None);
}

#[test]
fn a_pool_holds_no_capacity_the_caller_did_not_ask_for() {
    let spec = types::PoolSpec {
        gpus: HashMap::from([("l4".to_string(), 1)]),
        ..types::PoolSpec::new("team", "shared", Some("default".to_string()))
    };

    assert_eq!(
        spec,
        types::PoolSpec {
            name: "team".to_string(),
            queue_pool: "shared".to_string(),
            bundle: Some("default".to_string()),
            gpus: HashMap::from([("l4".to_string(), 1)]),
            gpu_caps: HashMap::new(),
            ttl_seconds: None,
            minimum_worker_count: 0,
            pinned_models: Vec::new(),
        }
    );
}

#[test]
fn a_chat_image_has_no_format_unless_the_caller_knows_it() {
    let image = queue::ChatImage::new("aGk=");
    assert_eq!(image.data, "aGk=");
    assert_eq!(image.format, None);

    let image = queue::ChatImage {
        format: Some("png".to_string()),
        ..queue::ChatImage::new("aGk=")
    };
    assert_eq!(image.format.as_deref(), Some("png"));
}

#[test]
fn a_pending_snapshot_totals_its_groups() {
    let empty = queue::PendingGenerationGroup::new("test/model:long", "test/model", "bench");
    assert_eq!(
        empty,
        queue::PendingGenerationGroup {
            model: "test/model:long".to_string(),
            display_model: "test/model".to_string(),
            pool: "bench".to_string(),
            count: 0,
            waiting_first_chunk: 0,
            active_streams: 0,
            republished: 0,
            oldest_request_age_ms: 0,
        }
    );

    let group = |count| queue::PendingGenerationGroup {
        count,
        ..empty.clone()
    };
    let snapshot = queue::PendingGenerationSnapshot::new(vec![group(2), group(3)]);
    assert_eq!(snapshot.total, 5);
    assert_eq!(snapshot.groups, [group(2), group(3)]);
    assert_eq!(
        queue::PendingGenerationSnapshot::new(Vec::new()),
        queue::PendingGenerationSnapshot::default()
    );
}

/// Every field of these is part of a route, a token count or a measurement,
/// so a field the caller left out must fail to compile. They have no
/// constructor on purpose.
#[test]
fn types_with_only_required_fields_are_built_field_by_field() {
    let _ = server::GovernedGenerationRoute {
        model: "test/model".to_string(),
        bundle: "default".to_string(),
        pool: "bench".to_string(),
        machine_profile: "l4".to_string(),
    };
    let _ = server::SealedAdapter {
        adapter_path: "module:Class".to_string(),
        labels: vec!["unsafe".to_string()],
    };
    let _ = server::SealedGeneration {
        grammar: vec!["json_schema".to_string()],
        tools: true,
    };
    let _ = server::SealedRoute {
        engine: "sealed".to_string(),
        bundle: "sealed".to_string(),
        pool: "sealed".to_string(),
        machine_profile: "sealed".to_string(),
    };
    let _ = queue::UpstreamTokenUsage {
        prompt_tokens: 7,
        completion_tokens: 3,
        cached_tokens: None,
    };
    let _ = observability::DispatchObservation {
        operation: "encode",
        path: observability::DispatchPath::I6pn,
        outcome: observability::DispatchOutcome::Success,
        fallback_reason: observability::FallbackReason::None,
        lane: "default|l4|default",
        duration: Duration::ZERO,
    };
    let _ = types::NumericalProcessInventory {
        observed_at_unix_ms: 1,
        children: vec![types::NumericalProcessObservation {
            child_index: 0,
            status: types::NumericalSnapshotStatus::Unavailable,
            snapshot: None,
        }],
    };
}
