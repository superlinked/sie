//! `sie_gateway::types`.

use sie_gateway::types::bundle::BundleInfo;
use sie_gateway::types::model::{
    CanonicalProfile, FallbackTrigger, ModelConfig, ModelEntry, ModelInfoExtras, ProfileConfig,
};
use sie_gateway::types::pool::PoolSpec;
use sie_gateway::types::worker::{
    NumericalProcessInventory, NumericalProcessObservation, NumericalProfileSnapshot,
    NumericalSnapshotStatus, WorkerStatusMessage, MAX_UNSUPPORTED_MODELS,
};

#[test]
fn paths_resolve() {
    let _: Option<CanonicalProfile> = None;
    let _: Option<FallbackTrigger> = None;
    let _: Option<ModelInfoExtras> = None;
    let _: Option<NumericalProfileSnapshot> = None;
    let _: Option<NumericalSnapshotStatus> = None;
    let _: Option<WorkerStatusMessage> = None;
    let _ = MAX_UNSUPPORTED_MODELS;
}

#[test]
fn literal_built_structs_keep_their_fields() {
    let _ = |value: BundleInfo| {
        let BundleInfo {
            name,
            priority,
            adapters,
            engine,
        } = value;
        BundleInfo {
            name,
            priority,
            adapters,
            engine,
        }
    };
    let _ = |value: ModelConfig| {
        let ModelConfig {
            name,
            hf_revision,
            description,
            release_date,
            routing,
            adapter_module,
            default_bundle,
            pool,
            profiles,
            inputs,
            max_sequence_length,
            tasks,
        } = value;
        ModelConfig {
            name,
            hf_revision,
            description,
            release_date,
            routing,
            adapter_module,
            default_bundle,
            pool,
            profiles,
            inputs,
            max_sequence_length,
            tasks,
        }
    };
    let _ = |value: ModelEntry| {
        let ModelEntry {
            name,
            canonical_base_model,
            canonical_profile,
            pool,
            bundles,
            adapter_modules,
            profile_names,
            profile_configs,
            info_extras,
        } = value;
        ModelEntry {
            name,
            canonical_base_model,
            canonical_profile,
            pool,
            bundles,
            adapter_modules,
            profile_names,
            profile_configs,
            info_extras,
        }
    };
    let _ = |value: ProfileConfig| {
        let ProfileConfig {
            kv_budget_tokens,
            adapter_path,
            max_batch_tokens,
            compute_precision,
            max_output_tokens,
            grammar_profile,
            chat_template_kwargs,
            reasoning_effort,
            adapter_options,
            extends,
        } = value;
        ProfileConfig {
            kv_budget_tokens,
            adapter_path,
            max_batch_tokens,
            compute_precision,
            max_output_tokens,
            grammar_profile,
            chat_template_kwargs,
            reasoning_effort,
            adapter_options,
            extends,
        }
    };
    let _ = |value: PoolSpec| {
        let PoolSpec {
            name,
            queue_pool,
            bundle,
            gpus,
            gpu_caps,
            ttl_seconds,
            minimum_worker_count,
            pinned_models,
        } = value;
        PoolSpec {
            name,
            queue_pool,
            bundle,
            gpus,
            gpu_caps,
            ttl_seconds,
            minimum_worker_count,
            pinned_models,
        }
    };
    let _ = |value: NumericalProcessInventory| {
        let NumericalProcessInventory {
            observed_at_unix_ms,
            children,
        } = value;
        NumericalProcessInventory {
            observed_at_unix_ms,
            children,
        }
    };
    let _ = |value: NumericalProcessObservation| {
        let NumericalProcessObservation {
            child_index,
            status,
            snapshot,
        } = value;
        NumericalProcessObservation {
            child_index,
            status,
            snapshot,
        }
    };
}
