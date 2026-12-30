//! The supported interface for compositions.
//!
//! A composition is any binary that embeds this crate: it builds the router
//! from [`server::create_router_core`], implements the extension traits
//! ([`queue::WorkDispatcher`], [`server::ModelAccessPolicy`] and
//! [`server::GenerationRoutePolicy`]) and adds its own routes and layers. It
//! imports what it needs from here.
//!
//! This module is the supported surface. It may change between minor
//! releases, with a changelog entry. The modules that define the items are
//! private, so no other path compiles outside the crate.
//!
//! A composition binds its own listener, so it decides whether an unset
//! `SIE_AUTH_MODE` may serve requests: `Config::load` reads it as `none`, and
//! only the `sie-gateway` command refuses to start. The core router refuses a
//! repeated `Authorization` header whose values disagree, but
//! [`middleware::extract_bearer_token`] reads the first value only.
//!
//! It only re-exports: each item is defined and documented in the module it
//! comes from. The submodules follow the areas of the crate. To support
//! another item, add it here and to `tests/composition_contract/composition.rs`,
//! with the types its signature and public fields name.
//!
//! Build a type that has a constructor or a `Default` from that, with struct
//! update syntax for the other fields, so that a new field does not break the
//! composition. A struct with neither is built with every field named, so
//! that a new field fails to compile until the composition sets it.

/// The gateway configuration and its parsing helpers.
pub mod config {
    pub use crate::config::{
        host_is_loopback, parse_https_origin, timeout_from_secs, AuditLevel, Config,
        ModalProxyToken, NatsCredentials, RetiredModel, StreamStorage, MAX_TIMEOUT,
    };
}

/// The HTTP handlers, and the request parsing and body limits they apply.
pub mod handlers {
    pub use crate::handlers::audio::{
        proxy_openai_transcription, MAX_FORM_FIELDS, MAX_MULTIPART_BYTES,
    };
    pub use crate::handlers::decisions::proxy_decisions;
    pub use crate::handlers::messages::{anthropic_error_envelope, messages_dispatch_inputs};
    pub use crate::handlers::models::{get_model, get_models};
    pub use crate::handlers::moderations::proxy_moderations;
    pub use crate::handlers::proxy::{
        chat_completions_dispatch_inputs, compat_request_body_limit, completions_dispatch_inputs,
        decode_model_path, generation_timeout_config, is_length_limit_error,
        native_request_body_limit, openai_embeddings_encode_body, parse_queue_request, proxy_chat,
        proxy_completions, proxy_encode, proxy_extract, proxy_generate, proxy_openai_embeddings,
        proxy_rerank, resolve_model_spec_with_aliases, responses_dispatch_inputs,
        route_grammar_to_profile, GenerationTimeoutConfig, GrammarProfileUnavailable,
        QueueParseError, ResolvedModelSpec, MAX_JSON_BODY_BYTES, MAX_NATIVE_REQUEST_BODY,
    };
    pub use crate::handlers::responses::proxy_responses;
    pub use crate::handlers::systemone::proxy_systemone;
    pub use crate::openapi::openapi_json;
}

/// The error bodies the gateway answers with, and their codes.
pub mod http_error {
    pub use crate::http_error::{
        code, json_detail, json_detail_merge, json_openai_error, openai_code,
        openai_error_envelope, openai_error_from_detail_code, openai_error_response, openai_type,
        GatewayOwnedFault,
    };
}

/// The layers a composition installs around the router, and the
/// authentication helpers.
pub mod middleware {
    pub use crate::middleware::audit::AuditLayer;
    pub use crate::middleware::auth::{extract_bearer_token, is_auth_enabled, PROBE_PATHS};
    pub use crate::middleware::metrics::apply_request_telemetry;
}

/// Tracing setup, trace context propagation and the metrics a composition
/// records.
pub mod observability {
    pub use crate::observability::metrics::{
        record_billing_fault, record_dispatch, record_item_errors, record_key_snapshot_poll,
        record_settlement_confirm, AdmissionOutcome, AdmissionOutcomeSlot, DispatchObservation,
        DispatchOutcome, DispatchPath, FallbackReason, KeySnapshotPollOutcome, RequestTraceContext,
        SettlementConfirmOutcome,
    };
    pub use crate::observability::propagation::inject_current_context;
    #[cfg(feature = "telemetry-benchmarks")]
    pub use crate::observability::tracing::install_metrics_benchmark_provider;
    pub use crate::observability::tracing::{
        init_tracing, metrics_exporter_enabled, shutdown_tracing,
    };
}

/// The dispatch seam, the work and result types that cross it, the work item
/// sent to workers with its encoder, and the payload store.
pub mod queue {
    pub use crate::queue::dispatch::{
        DispatchBackpressure, DispatchDurability, DispatchError, DispatchInvalidInput,
        DispatchPayloadTooLarge, PendingDispatchKind, WorkDispatcher,
    };
    pub use crate::queue::identity::canonical_work_item_id;
    pub use crate::queue::lane_admission::LaneKey;
    pub use crate::queue::payload_store::{create_payload_store, LocalPayloadStore, PayloadStore};
    pub use crate::queue::publisher::{
        encode_work_items, ChatImage, ChatMessage, ChatVideo, ContentPart, GenerateInput,
        GenerateParams, GrammarSpec, PendingGenerationGroup, PendingGenerationSnapshot,
        PublishTarget, UnitCounts, WorkItemRef, WorkParams, WorkResult,
    };
    pub use crate::queue::streaming::{
        AggregatedToolCall, CandidateData, ChunkApplied, ChunkEnvelope, ChunkError,
        CompletionTokensDetails, PromptTokensDetails, StreamCollector, StreamOutcome,
        StreamOutcomeOrigin, TerminalMeta, ToolCallDeltaWire, ToolCallFunctionWire,
        UpstreamTokenUsage, UsageBlock,
    };
}

/// The router, its state and the policies a composition implements.
///
/// [`AppState`]'s `lane_backlog_source` field is not an extension point: a
/// composition leaves it as the constructor sets it, so the backlog types are
/// not exported.
pub mod server {
    pub use crate::server::{
        create_router_core, spawn_keda_capacity_reconciler, AppState, AuditPlacement,
        GenerationRequestIntent, GenerationRoutePolicy, GovernedGenerationRoute, LaneBacklogMode,
        ModelAccessPolicy, RemoteRouteReason, SealedAdapter, SealedAdapterFuture, SealedGeneration,
        SealedGenerationFuture, SealedRoute,
    };
}

/// The registries the router reads, and the tasks that keep them current.
pub mod state {
    pub use crate::state::bundle_config_hashes_hash::BundleConfigHashesHash;
    pub use crate::state::bundles_hash::BundlesHash;
    pub use crate::state::config_bootstrap::spawn_bootstrap_retry;
    pub use crate::state::config_epoch::ConfigEpoch;
    pub use crate::state::demand_tracker::{DemandTracker, PhysicalLane, PhysicalLaneCatalog};
    pub use crate::state::model_registry::{
        BundleConflictError, ModelNotFoundError, ModelRegistry, ModelRegistryGeneration,
        ResolveError, MAX_MODEL_SEQUENCE_LENGTH,
    };
    pub use crate::state::pool_manager::{PoolManager, DEFAULT_POOL_NAME};
    pub use crate::state::worker_registry::{QueueRoute, QueueRouteLookup, WorkerRegistry};

    /// The task that polls the control plane's config epoch.
    pub mod config_poller {
        pub use crate::state::config_poller::{spawn, DEFAULT_POLL_INTERVAL};
    }
}

/// The model, bundle, pool and worker types the registries hold.
pub mod types {
    pub use crate::types::bundle::BundleInfo;
    pub use crate::types::model::{
        CanonicalProfile, FallbackTrigger, ModelConfig, ModelEntry, ModelInfoExtras, ProfileConfig,
        ReasoningEffortDecl, RoutingConfig, RoutingPolicy, ServedBy,
    };
    pub use crate::types::pool::PoolSpec;
    pub use crate::types::worker::{
        GpuStatus, ModelStatus, NumericalAdmissionObservation, NumericalProcessInventory,
        NumericalProcessObservation, NumericalProfileObservation, NumericalProfileSnapshot,
        NumericalSnapshotStatus, WorkerHealth, WorkerState, WorkerStatusMessage,
        MAX_UNSUPPORTED_MODELS,
    };
}
