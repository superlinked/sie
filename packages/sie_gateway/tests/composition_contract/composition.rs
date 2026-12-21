//! `sie_gateway::composition`: the supported surface for compositions.
//!
//! The other submodules name each item by the path that defines it. This one
//! names the same items through the re-export module, so an item that leaves
//! it fails to compile here.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use sie_gateway::composition::{
    config, handlers, http_error, middleware, observability, queue, server, state, types,
};
use tower::ServiceExt;

/// Compiles only when each pair names one type, so a composition can move an
/// import from the defining path to the module without a conversion.
macro_rules! same_types {
    ($($supported:ty = $defined:ty,)+) => {
        $(let _: fn(Box<$supported>) -> Box<$defined> = |value| value;)+
    };
}

#[test]
fn config_resolves() {
    same_types!(config::Config = sie_gateway::config::Config,);
    let _ = config::Config::load;
    let _ = config::MAX_TIMEOUT;
    let _ = config::host_is_loopback;
    let _ = config::parse_https_origin;
    let _ = config::timeout_from_secs;
}

#[test]
fn handlers_resolve() {
    same_types!(handlers::QueueParseError = sie_gateway::handlers::proxy::QueueParseError,);
    let _ = handlers::MAX_FORM_FIELDS;
    let _ = handlers::MAX_JSON_BODY_BYTES;
    let _ = handlers::MAX_MULTIPART_BYTES;
    let _ = handlers::MAX_NATIVE_REQUEST_BODY;
    let _ = handlers::anthropic_error_envelope;
    let _ = handlers::chat_completions_dispatch_inputs;
    let _ = handlers::compat_request_body_limit;
    let _ = handlers::completions_dispatch_inputs;
    let _ = handlers::decode_model_path;
    let _ = handlers::generation_timeout_config;
    let _ = handlers::get_model;
    let _ = handlers::get_models;
    let _ = handlers::is_length_limit_error;
    let _ = handlers::messages_dispatch_inputs;
    let _ = handlers::native_request_body_limit;
    let _ = handlers::openai_embeddings_encode_body;
    let _ = handlers::openapi_json;
    let _ = handlers::parse_queue_request;
    let _ = handlers::proxy_chat;
    let _ = handlers::proxy_completions;
    let _ = handlers::proxy_decisions;
    let _ = handlers::proxy_encode;
    let _ = handlers::proxy_extract;
    let _ = handlers::proxy_generate;
    let _ = handlers::proxy_moderations;
    let _ = handlers::proxy_openai_embeddings;
    let _ = handlers::proxy_openai_transcription;
    let _ = handlers::proxy_rerank;
    let _ = handlers::proxy_responses;
    let _ = handlers::proxy_systemone;
    let _ = |aliases: &HashMap<String, String>| {
        handlers::resolve_model_spec_with_aliases(aliases, "", |_| None)
    };
    let _ = handlers::responses_dispatch_inputs;
    let _ = handlers::route_grammar_to_profile;
}

#[test]
fn http_error_resolves() {
    same_types!(http_error::GatewayOwnedFault = sie_gateway::http_error::GatewayOwnedFault,);
    let _ = http_error::code::INVALID_REQUEST;
    let _ = |code: &str| http_error::json_detail(code, "");
    let _ = |code: &str| http_error::json_detail_merge(code, "", Default::default());
    let _ = |message: &str| http_error::json_openai_error(message, "", None, "");
    let _ = http_error::openai_code::INVALID_REQUEST;
    let _ = http_error::openai_error_envelope;
    let _ = http_error::openai_error_from_detail_code;
    let _ = http_error::openai_error_response;
    let _ = http_error::openai_type::INVALID_REQUEST;
}

#[test]
fn middleware_resolves() {
    same_types!(middleware::AuditLayer = sie_gateway::middleware::audit::AuditLayer,);
    let _ = middleware::PROBE_PATHS;
    let _ = middleware::apply_request_telemetry;
    let _ = middleware::extract_bearer_token;
    let _ = middleware::is_auth_enabled;
}

#[test]
fn observability_resolves() {
    use sie_gateway::observability::metrics;
    same_types!(
        observability::AdmissionOutcome = metrics::AdmissionOutcome,
        observability::AdmissionOutcomeSlot = metrics::AdmissionOutcomeSlot,
        observability::DispatchObservation<'static> = metrics::DispatchObservation<'static>,
        observability::DispatchOutcome = metrics::DispatchOutcome,
        observability::DispatchPath = metrics::DispatchPath,
        observability::FallbackReason = metrics::FallbackReason,
        observability::KeySnapshotPollOutcome = metrics::KeySnapshotPollOutcome,
        observability::RequestTraceContext = metrics::RequestTraceContext,
        observability::SettlementConfirmOutcome = metrics::SettlementConfirmOutcome,
    );
    let _ = observability::init_tracing;
    let _ = observability::inject_current_context;
    #[cfg(feature = "telemetry-benchmarks")]
    let _ = observability::install_metrics_benchmark_provider;
    let _ = observability::metrics_exporter_enabled;
    let _ = observability::record_dispatch;
    let _ = observability::record_key_snapshot_poll;
    let _ = observability::record_settlement_confirm;
    let _ = observability::shutdown_tracing;
}

#[test]
fn queue_resolves() {
    use sie_gateway::queue::{dispatch, lane_admission, payload_store, publisher, streaming};
    same_types!(
        queue::CandidateData = streaming::CandidateData,
        queue::ChatImage = publisher::ChatImage,
        queue::ChatMessage = publisher::ChatMessage,
        queue::ChunkApplied = streaming::ChunkApplied,
        queue::ChunkEnvelope = streaming::ChunkEnvelope,
        queue::ChunkError = streaming::ChunkError,
        queue::DispatchBackpressure = dispatch::DispatchBackpressure,
        queue::DispatchDurability = dispatch::DispatchDurability,
        queue::DispatchError = dispatch::DispatchError,
        queue::DispatchInvalidInput = dispatch::DispatchInvalidInput,
        queue::DispatchPayloadTooLarge = dispatch::DispatchPayloadTooLarge,
        queue::GenerateInput = publisher::GenerateInput,
        queue::GenerateParams = publisher::GenerateParams,
        queue::GrammarSpec = publisher::GrammarSpec,
        queue::LaneKey = lane_admission::LaneKey,
        queue::LocalPayloadStore = payload_store::LocalPayloadStore,
        dyn queue::PayloadStore = dyn payload_store::PayloadStore,
        queue::PendingDispatchKind = dispatch::PendingDispatchKind,
        queue::PendingGenerationGroup = publisher::PendingGenerationGroup,
        queue::PendingGenerationSnapshot = publisher::PendingGenerationSnapshot,
        queue::PublishTarget = publisher::PublishTarget,
        queue::StreamCollector = streaming::StreamCollector,
        queue::StreamOutcome = streaming::StreamOutcome,
        queue::StreamOutcomeOrigin = streaming::StreamOutcomeOrigin,
        queue::UnitCounts = publisher::UnitCounts,
        queue::UpstreamTokenUsage = streaming::UpstreamTokenUsage,
        queue::UsageBlock = streaming::UsageBlock,
        dyn queue::WorkDispatcher = dyn dispatch::WorkDispatcher,
        queue::WorkItemRef<'static> = publisher::WorkItemRef<'static>,
        queue::WorkParams = publisher::WorkParams,
        queue::WorkResult = publisher::WorkResult,
    );
    let _ = queue::canonical_work_item_id;
    let _ = queue::create_payload_store;
    let _ = queue::encode_work_items;
}

#[test]
fn server_resolves() {
    use sie_gateway::server as defined;
    same_types!(
        server::AppState = defined::AppState,
        server::AuditPlacement = defined::AuditPlacement,
        server::GenerationRequestIntent = defined::GenerationRequestIntent,
        dyn server::GenerationRoutePolicy = dyn defined::GenerationRoutePolicy,
        server::GovernedGenerationRoute = defined::GovernedGenerationRoute,
        server::LaneBacklogMode = defined::LaneBacklogMode,
        dyn server::ModelAccessPolicy = dyn defined::ModelAccessPolicy,
        server::RemoteRouteReason = defined::RemoteRouteReason,
        server::SealedRoute = defined::SealedRoute,
    );
    let _ = server::create_router_core;
    let _ = server::spawn_keda_capacity_reconciler;
}

#[test]
fn state_resolves() {
    use sie_gateway::state as defined;
    same_types!(
        state::BundleConfigHashesHash = defined::bundle_config_hashes_hash::BundleConfigHashesHash,
        state::BundlesHash = defined::bundles_hash::BundlesHash,
        state::ConfigEpoch = defined::config_epoch::ConfigEpoch,
        state::DemandTracker = defined::demand_tracker::DemandTracker,
        state::ModelRegistry = defined::model_registry::ModelRegistry,
        state::ModelRegistryGeneration = defined::model_registry::ModelRegistryGeneration,
        state::PhysicalLaneCatalog = defined::demand_tracker::PhysicalLaneCatalog,
        state::PoolManager = defined::pool_manager::PoolManager,
        state::WorkerRegistry = defined::worker_registry::WorkerRegistry,
    );
    let _ = state::DEFAULT_POOL_NAME;
    let _ = state::MAX_MODEL_SEQUENCE_LENGTH;
    let _ = state::config_poller::DEFAULT_POLL_INTERVAL;
    let _ = state::config_poller::spawn;
    let _ = state::spawn_bootstrap_retry;
}

#[test]
fn types_resolve() {
    use sie_gateway::types as defined;
    same_types!(
        types::BundleInfo = defined::bundle::BundleInfo,
        types::CanonicalProfile = defined::model::CanonicalProfile,
        types::FallbackTrigger = defined::model::FallbackTrigger,
        types::ModelConfig = defined::model::ModelConfig,
        types::ModelEntry = defined::model::ModelEntry,
        types::ModelInfoExtras = defined::model::ModelInfoExtras,
        types::NumericalProcessInventory = defined::worker::NumericalProcessInventory,
        types::NumericalProcessObservation = defined::worker::NumericalProcessObservation,
        types::NumericalProfileSnapshot = defined::worker::NumericalProfileSnapshot,
        types::NumericalSnapshotStatus = defined::worker::NumericalSnapshotStatus,
        types::PoolSpec = defined::pool::PoolSpec,
        types::ProfileConfig = defined::model::ProfileConfig,
        types::WorkerStatusMessage = defined::worker::WorkerStatusMessage,
    );
    let _ = types::MAX_UNSUPPORTED_MODELS;
}

/// A composition that imports nothing but the module builds the router and
/// serves a request through it.
#[tokio::test]
async fn a_composition_serves_the_router_through_the_module_alone() {
    let missing = Path::new("/nonexistent");
    let config = Arc::new(config::Config::load());
    let lanes = state::PhysicalLaneCatalog::try_from_raw(Vec::<(String, String, String)>::new())
        .expect("an empty lane catalog");
    let app_state = Arc::new(server::AppState::new(
        Arc::new(state::WorkerRegistry::new(Duration::from_secs(30), None)),
        Arc::clone(&config),
        Arc::new(state::ModelRegistry::new(missing, missing, false)),
        Arc::new(state::PoolManager::new(Vec::new())),
        Arc::new(state::DemandTracker::new(lanes)),
    ));
    let router = middleware::apply_request_telemetry(
        server::create_router_core(app_state, config, server::AuditPlacement::Composition)
            .layer(middleware::AuditLayer::new()),
    );

    let response = router
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .expect("a request"),
        )
        .await
        .expect("the router answers");

    assert_eq!(response.status(), StatusCode::OK);
}
