//! `sie_gateway::composition`: the supported surface for compositions.
//!
//! Names every item of the module, so an item that leaves it fails to compile
//! here.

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

/// Compiles only when each type can be named.
macro_rules! named_types {
    ($($supported:ty,)+) => {
        $(let _: Option<Box<$supported>> = None;)+
    };
}

/// The module's own doc test shows that one internal path does not compile.
/// This covers every item of the crate root, new ones included.
#[test]
fn the_crate_root_exports_nothing_else() {
    let exported: Vec<&str> = include_str!("../../src/lib.rs")
        .lines()
        .filter(|line| line.starts_with("pub"))
        .collect();
    assert_eq!(exported, ["pub mod composition;", "pub use run::run;"]);
}

/// A macro with this attribute is exported at the crate root from any module,
/// without `pub`.
#[test]
fn no_module_exports_a_macro() {
    let mut directories = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("src")];
    let mut files = 0;
    while let Some(directory) = directories.pop() {
        for entry in std::fs::read_dir(directory).expect("source directory") {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                directories.push(path);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                files += 1;
                let source = std::fs::read_to_string(&path).expect("source file");
                assert!(!source.contains("macro_export"), "{}", path.display());
            }
        }
    }
    assert!(files > 1);
}

#[test]
fn config_resolves() {
    named_types!(
        config::AuditLevel,
        config::Config,
        config::ModalProxyToken,
        config::NatsCredentials,
        config::RetiredModel,
        config::StreamStorage,
    );
    let _ = config::Config::load;
    let _ = config::MAX_TIMEOUT;
    let _ = config::host_is_loopback;
    let _ = config::parse_https_origin;
    let _ = config::timeout_from_secs;
}

#[test]
fn handlers_resolve() {
    named_types!(
        handlers::GenerationTimeoutConfig,
        handlers::GrammarProfileUnavailable,
        handlers::QueueParseError,
        handlers::ResolvedModelSpec,
    );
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
    named_types!(http_error::GatewayOwnedFault,);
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
    named_types!(middleware::AuditLayer,);
    let _ = middleware::PROBE_PATHS;
    let _ = middleware::apply_request_telemetry;
    let _ = middleware::extract_bearer_token;
    let _ = middleware::is_auth_enabled;
}

#[test]
fn observability_resolves() {
    named_types!(
        observability::AdmissionOutcome,
        observability::AdmissionOutcomeSlot,
        observability::DispatchObservation<'static>,
        observability::DispatchOutcome,
        observability::DispatchPath,
        observability::FallbackReason,
        observability::KeySnapshotPollOutcome,
        observability::RequestTraceContext,
        observability::SettlementConfirmOutcome,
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
    named_types!(
        queue::AggregatedToolCall,
        queue::CandidateData,
        queue::ChatImage,
        queue::ChatMessage,
        queue::ChatVideo,
        queue::ChunkApplied,
        queue::ChunkEnvelope,
        queue::ChunkError,
        queue::CompletionTokensDetails,
        queue::ContentPart,
        queue::DispatchBackpressure,
        queue::DispatchDurability,
        queue::DispatchError,
        queue::DispatchInvalidInput,
        queue::DispatchPayloadTooLarge,
        queue::GenerateInput,
        queue::GenerateParams,
        queue::GrammarSpec,
        queue::LaneKey,
        queue::LocalPayloadStore,
        dyn queue::PayloadStore,
        queue::PendingDispatchKind,
        queue::PendingGenerationGroup,
        queue::PendingGenerationSnapshot,
        queue::PromptTokensDetails,
        queue::PublishTarget,
        queue::StreamCollector,
        queue::StreamOutcome,
        queue::StreamOutcomeOrigin,
        queue::TerminalMeta,
        queue::ToolCallDeltaWire,
        queue::ToolCallFunctionWire,
        queue::UnitCounts,
        queue::UpstreamTokenUsage,
        queue::UsageBlock,
        dyn queue::WorkDispatcher,
        queue::WorkItemRef<'static>,
        queue::WorkParams,
        queue::WorkResult,
    );
    let _ = queue::canonical_work_item_id;
    let _ = queue::create_payload_store;
    let _ = queue::encode_work_items;
}

#[test]
fn server_resolves() {
    named_types!(
        server::AppState,
        server::AuditPlacement,
        server::GenerationRequestIntent,
        dyn server::GenerationRoutePolicy,
        server::GovernedGenerationRoute,
        server::LaneBacklogMode,
        dyn server::ModelAccessPolicy,
        server::RemoteRouteReason,
        server::SealedAdapter,
        server::SealedAdapterFuture<'static>,
        server::SealedGeneration,
        server::SealedGenerationFuture<'static>,
        server::SealedRoute,
    );
    let _ = server::create_router_core;
    let _ = server::spawn_keda_capacity_reconciler;
}

#[test]
fn state_resolves() {
    named_types!(
        state::BundleConfigHashesHash,
        state::BundleConflictError,
        state::BundlesHash,
        state::ConfigEpoch,
        state::DemandTracker,
        state::ModelNotFoundError,
        state::ModelRegistry,
        state::ModelRegistryGeneration,
        state::PhysicalLane,
        state::PhysicalLaneCatalog,
        state::PoolManager,
        state::QueueRoute,
        state::QueueRouteLookup,
        state::ResolveError,
        state::WorkerRegistry,
    );
    let _ = state::DEFAULT_POOL_NAME;
    let _ = state::MAX_MODEL_SEQUENCE_LENGTH;
    let _ = state::config_poller::DEFAULT_POLL_INTERVAL;
    let _ = state::config_poller::spawn;
    let _ = state::spawn_bootstrap_retry;
}

#[test]
fn types_resolve() {
    named_types!(
        types::BundleInfo,
        types::CanonicalProfile,
        types::FallbackTrigger,
        types::GpuStatus,
        types::ModelConfig,
        types::ModelEntry,
        types::ModelInfoExtras,
        types::ModelStatus,
        types::NumericalAdmissionObservation,
        types::NumericalProcessInventory,
        types::NumericalProcessObservation,
        types::NumericalProfileObservation,
        types::NumericalProfileSnapshot,
        types::NumericalSnapshotStatus,
        types::PoolSpec,
        types::ProfileConfig,
        types::ReasoningEffortDecl,
        types::RoutingConfig,
        types::RoutingPolicy,
        types::ServedBy,
        types::WorkerHealth,
        types::WorkerState,
        types::WorkerStatusMessage,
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
