use super::*;
use crate::handlers::reentry::is_openai_compat_inner_request_header;
use crate::handlers::responses::proxy_responses;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL, LOCAL_LANE, REMOTE_LANE};
use crate::http_error::GatewayOwnedFault;
use axum::http::Method;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::queue::dispatch::{
    ChunkEnvelope, PendingGenerationSnapshot, PublishTarget, StreamOutcome, WorkParams, WorkResult,
};
use tokio::sync::{broadcast, oneshot, Notify};

#[test]
fn spill_refusal_retry_hint_matches_local_capacity_class() {
    for (trigger, retry) in [
        (FallbackTrigger::Unhealthy, PROVISIONING_RETRY_AFTER),
        (FallbackTrigger::Saturated, BACKPRESSURE_RETRY_AFTER),
    ] {
        for endpoint in ["generate", "extract"] {
            let response = local_spill_refusal(endpoint, trigger);
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(response.headers()["retry-after"], retry);
        }
    }
}

#[tokio::test]
async fn cold_spill_trigger_ignores_unassigned_workers_and_unconfigured_bundle_lanes() {
    let gateway = TestGateway::new(&[HYBRID_GENERATE_MODEL]).await;
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &["acme/chat"])
        .await;
    gateway
        .state
        .registry
        .mark_unhealthy("http://local-1:8080")
        .await;
    let hash = gateway
        .state
        .model_registry
        .compute_bundle_config_hash_for_pool(LOCAL_LANE.2, LOCAL_LANE.0);
    let profiles = vec![LOCAL_LANE.1.to_string(), REMOTE_LANE.1.to_string()];
    assert_eq!(
        cold_fallback_trigger(
            &gateway.state,
            "acme/chat",
            LOCAL_LANE.0,
            &profiles,
            LOCAL_LANE.2,
            &hash,
            LOCAL_LANE.0
        )
        .await,
        FallbackTrigger::Unhealthy
    );
    gateway
        .state
        .pool_manager
        .sync_static_pools(&[crate::types::pool::PoolSpec {
            name: "bounded".to_string(),
            queue_pool: LOCAL_LANE.0.to_string(),
            bundle: None,
            gpus: std::collections::HashMap::from([(LOCAL_LANE.1.to_string(), 0)]),
            gpu_caps: std::collections::HashMap::from([(LOCAL_LANE.1.to_string(), 1)]),
            ttl_seconds: None,
            minimum_worker_count: 0,
            pinned_models: Vec::new(),
        }])
        .await
        .unwrap();
    assert_eq!(
        cold_fallback_trigger(
            &gateway.state,
            "acme/chat",
            LOCAL_LANE.0,
            &profiles,
            LOCAL_LANE.2,
            &hash,
            "bounded"
        )
        .await,
        FallbackTrigger::Provisioning
    );
}

#[derive(Default)]
struct AbandonmentProbe {
    claimed: AtomicBool,
    begin_calls: AtomicUsize,
    finish_calls: AtomicUsize,
    finished: Notify,
}

#[async_trait::async_trait]
impl WorkDispatcher for AbandonmentProbe {
    async fn publish_work(
        self: Arc<Self>,
        _target: PublishTarget,
        _admission_pool: &str,
        _endpoint: &str,
        _model: &str,
        _display_model: &str,
        _engine: &str,
        _bundle_config_hash: &str,
        _items: Vec<rmpv::Value>,
        _params: &WorkParams,
    ) -> Result<
        (
            String,
            oneshot::Receiver<Vec<WorkResult>>,
            DispatchDurability,
        ),
        DispatchError,
    > {
        unreachable!("abandonment guard test does not publish work")
    }

    async fn publish_generate_streaming(
        &self,
        _target: PublishTarget,
        _display_model: &str,
        _engine: &str,
        _bundle_config_hash: &str,
        _params: &WorkParams,
        _admission_pool: &str,
    ) -> Result<
        (
            String,
            oneshot::Receiver<StreamOutcome>,
            Arc<Notify>,
            DispatchDurability,
        ),
        String,
    > {
        unreachable!("abandonment guard test does not publish generation")
    }

    async fn publish_generate_streaming_sse(
        &self,
        _target: PublishTarget,
        _display_model: &str,
        _engine: &str,
        _bundle_config_hash: &str,
        _params: &WorkParams,
        _admission_pool: &str,
    ) -> Result<
        (
            String,
            oneshot::Receiver<StreamOutcome>,
            broadcast::Receiver<ChunkEnvelope>,
            DispatchDurability,
        ),
        String,
    > {
        unreachable!("abandonment guard test does not publish generation")
    }

    async fn publish_cancel(&self, _request_id: &str) {}

    fn begin_work_abandonment(&self, _request_id: &str) -> bool {
        self.begin_calls.fetch_add(1, Ordering::Relaxed);
        !self.claimed.swap(true, Ordering::AcqRel)
    }

    async fn finish_work_abandonment(&self, _request_id: &str) {
        self.finish_calls.fetch_add(1, Ordering::Relaxed);
        self.finished.notify_one();
    }

    async fn republish_to_pool(
        &self,
        _request_id: &str,
        _reason: &'static str,
    ) -> Result<bool, String> {
        unreachable!("abandonment guard test does not republish")
    }

    async fn republish_pending_result_to_pool(
        &self,
        _request_id: &str,
        _reason: &'static str,
    ) -> Result<bool, String> {
        unreachable!("abandonment guard test does not republish")
    }

    fn claim_first_chunk_pool_republish(&self, _request_id: &str) -> bool {
        !self.claimed.swap(true, Ordering::AcqRel)
    }

    fn drop_pending_stream(&self, _request_id: &str) {}

    fn pending_generation_snapshot(&self) -> PendingGenerationSnapshot {
        PendingGenerationSnapshot::default()
    }

    fn pending_generation_for_model(&self, _model_id: &str) -> PendingGenerationSnapshot {
        PendingGenerationSnapshot::default()
    }

    fn stream_observed_first_chunk(&self, _request_id: &str) -> bool {
        false
    }

    fn stream_chunk_timing(&self, _request_id: &str) -> Option<(Option<Instant>, Option<Instant>)> {
        None
    }
}

#[test]
fn dispatcher_defaults_to_no_first_chunk_pool_republish() {
    let dispatcher = AbandonmentProbe::default();
    assert!(!dispatcher.supports_first_chunk_pool_republish());
    assert!(!dispatcher.supports_execution_authority_v1());
}

/// The action when a fallback is not possible, which must not take the claim:
/// it would stop unacknowledged work from being sent again.
fn action_without_claim(
    supports_pool_republish: bool,
    was_direct_dispatched: bool,
    republish_already_attempted: bool,
    single_consumer_lane_at_dispatch: bool,
) -> FirstChunkDeadlineAction {
    let probe = AbandonmentProbe::default();
    let action = first_chunk_deadline_action(
        supports_pool_republish,
        was_direct_dispatched,
        republish_already_attempted,
        single_consumer_lane_at_dispatch,
        &probe,
        "r",
    );
    assert!(!probe.claimed.load(Ordering::Relaxed), "claimed");
    action
}

#[test]
fn enabled_first_chunk_capability_preserves_initial_republish_and_pool_timeout_decisions() {
    assert_eq!(
        first_chunk_deadline_action(true, true, false, false, &AbandonmentProbe::default(), "r"),
        FirstChunkDeadlineAction::RepublishToPool
    );
    assert_eq!(
        action_without_claim(true, false, false, false),
        FirstChunkDeadlineAction::SurfaceTimeout
    );
}

#[test]
fn enabled_first_chunk_capability_waits_for_overall_on_single_consumer_lane() {
    assert_eq!(
        action_without_claim(true, true, false, true),
        FirstChunkDeadlineAction::WaitForOverall
    );
}

#[test]
fn a_generation_that_cannot_be_claimed_waits_for_overall_without_cancel() {
    let claimed = AbandonmentProbe::default();
    claimed.claimed.store(true, Ordering::Relaxed);
    assert_eq!(
        first_chunk_deadline_action(true, true, false, false, &claimed, "r"),
        FirstChunkDeadlineAction::WaitForOverall
    );
}

#[test]
fn enabled_first_chunk_capability_surfaces_after_republish_was_already_attempted() {
    assert_eq!(
        action_without_claim(true, true, true, false),
        FirstChunkDeadlineAction::SurfaceTimeout
    );
}

#[test]
fn no_republish_capability_waits_for_overall_without_cancel_or_first_chunk_timeout() {
    for was_direct_dispatched in [false, true] {
        assert_eq!(
            action_without_claim(false, was_direct_dispatched, false, false),
            FirstChunkDeadlineAction::WaitForOverall
        );
    }
}

#[tokio::test]
async fn pending_work_guard_drop_claims_and_finishes_once() {
    let probe = Arc::new(AbandonmentProbe::default());
    let publisher: Arc<dyn WorkDispatcher> = probe.clone();
    let finished = probe.finished.notified();
    drop(PendingWorkAbandonGuard::new(
        Arc::clone(&publisher),
        "req-1".to_string(),
    ));
    tokio::time::timeout(Duration::from_secs(1), finished)
        .await
        .expect("abandonment cleanup finished");

    drop(PendingWorkAbandonGuard::new(publisher, "req-1".to_string()));
    tokio::task::yield_now().await;
    assert_eq!(probe.begin_calls.load(Ordering::Relaxed), 2);
    assert_eq!(probe.finish_calls.load(Ordering::Relaxed), 1);
}

// ── parse_model_spec ───────────────────────────────────────────

#[test]
fn test_parse_model_spec_no_bundle() {
    let (bundle, model) = parse_model_spec("BAAI/bge-m3");
    assert_eq!(bundle, "");
    assert_eq!(model, "BAAI/bge-m3");
}

// ── resolve_path_model_id ──────────────────────────────────────

/// Build a `canonicalize`-style closure from a single canonical name:
/// any case-insensitive match returns the canonical spelling, else
/// `None` (mirrors `ModelRegistry::resolve_canonical_model_name`).
fn canon_of(canonical: &'static str) -> impl Fn(&str) -> Option<String> {
    move |id: &str| {
        if id.eq_ignore_ascii_case(canonical) {
            Some(canonical.to_string())
        } else {
            None
        }
    }
}

#[test]
fn test_resolve_path_model_id_passthrough_when_registry_has_path_form() {
    // If the registry happens to store the id with `__` (unusual but
    // possible — e.g. a fake-id fixture in a test config), the resolver
    // must not rewrite it, otherwise it would shadow a real model.
    let registry = canon_of("weird__path__model");
    assert_eq!(
        resolve_path_model_id("weird__path__model", registry),
        "weird__path__model"
    );
}

#[test]
fn test_resolve_path_model_id_rewrites_double_underscore_to_slash() {
    // Common case: SDK encodes `Qwen/Qwen3-4B-Instruct-2507` as
    // `Qwen__Qwen3-4B-Instruct-2507` in the URL path; resolver hands
    // back the registry-canonical slash form.
    let registry = canon_of("Qwen/Qwen3-4B-Instruct-2507");
    assert_eq!(
        resolve_path_model_id("Qwen__Qwen3-4B-Instruct-2507", registry),
        "Qwen/Qwen3-4B-Instruct-2507"
    );
}

#[test]
fn test_resolve_model_spec_passes_through_real_model() {
    // A real model id resolves directly; aliases are not consulted.
    let aliases = std::collections::HashMap::new();
    let out =
        resolve_model_spec_with_aliases(&aliases, "Qwen/Qwen3.5-4B", canon_of("Qwen/Qwen3.5-4B"));
    assert_eq!(out.model, "Qwen/Qwen3.5-4B");
}

#[test]
fn test_resolve_model_spec_resolves_alias_to_target() {
    // "code" → target, case-insensitive on the alias key; the target is
    // then canonicalised through the registry.
    let mut aliases = std::collections::HashMap::new();
    aliases.insert("code".to_string(), "Qwen/Qwen3.5-4B".to_string());
    let canon = canon_of("Qwen/Qwen3.5-4B");
    assert_eq!(
        resolve_model_spec_with_aliases(&aliases, "code", &canon).model,
        "Qwen/Qwen3.5-4B"
    );
    assert_eq!(
        resolve_model_spec_with_aliases(&aliases, "CODE", &canon).model,
        "Qwen/Qwen3.5-4B"
    );
}

#[test]
fn test_resolve_model_spec_target_verbatim_when_registry_empty() {
    // Alias target not in the registry → return the target verbatim so the
    // 404 references the resolved model, not the alias.
    let mut aliases = std::collections::HashMap::new();
    aliases.insert("code".to_string(), "Qwen/Qwen3.5-4B".to_string());
    assert_eq!(
        resolve_model_spec_with_aliases(&aliases, "code", |_| None).model,
        "Qwen/Qwen3.5-4B"
    );
}

#[test]
fn test_resolve_model_spec_resolves_sie_safe_target() {
    // An alias target stored in the SIE-safe "__" form resolves to the
    // slash form via resolve_path_model_id, not just bare canonicalize.
    let mut aliases = std::collections::HashMap::new();
    aliases.insert("code".to_string(), "Qwen__Qwen3.5-4B".to_string());
    assert_eq!(
        resolve_model_spec_with_aliases(&aliases, "code", canon_of("Qwen/Qwen3.5-4B")).model,
        "Qwen/Qwen3.5-4B"
    );
}

#[test]
fn test_resolve_model_spec_real_model_no_bundle() {
    // A real model id resolves directly; aliases not consulted, no bundle.
    let aliases = std::collections::HashMap::new();
    let ResolvedModelSpec { bundle, model, .. } =
        resolve_model_spec_with_aliases(&aliases, "Qwen/Qwen3.5-4B", canon_of("Qwen/Qwen3.5-4B"));
    assert_eq!(bundle, "");
    assert_eq!(model, "Qwen/Qwen3.5-4B");
}

#[test]
fn test_resolve_model_spec_caller_bundle_preserved() {
    // An explicit `bundle:/model` request keeps its bundle.
    let aliases = std::collections::HashMap::new();
    let ResolvedModelSpec { bundle, model, .. } = resolve_model_spec_with_aliases(
        &aliases,
        "bf16:/Qwen/Qwen3.5-4B",
        canon_of("Qwen/Qwen3.5-4B"),
    );
    assert_eq!(bundle, "bf16");
    assert_eq!(model, "Qwen/Qwen3.5-4B");
}

#[test]
fn test_resolve_model_spec_alias_carries_bundle() {
    // The headline feature: a `sql` alias whose target carries a bundle
    // routes to that (BF16) bundle while resolving the base model.
    let mut aliases = std::collections::HashMap::new();
    aliases.insert("sql".to_string(), "bf16:/Qwen/Qwen3.6-27B".to_string());
    let ResolvedModelSpec { bundle, model, .. } =
        resolve_model_spec_with_aliases(&aliases, "sql", canon_of("Qwen/Qwen3.6-27B"));
    assert_eq!(bundle, "bf16");
    assert_eq!(model, "Qwen/Qwen3.6-27B");
}

#[test]
fn test_resolve_model_spec_alias_with_profile_suffix_still_routes() {
    // A profile-suffixed alias request (`sql:rtx-pro-6000`) must still hit
    // the `sql` alias and adopt its BF16 bundle. The suffix applies to
    // the alias target unless the target already names a concrete profile.
    let mut aliases = std::collections::HashMap::new();
    aliases.insert("sql".to_string(), "bf16:/Qwen/Qwen3.6-27B".to_string());
    let ResolvedModelSpec { bundle, model, .. } = resolve_model_spec_with_aliases(
        &aliases,
        "sql:rtx-pro-6000",
        canon_of("Qwen/Qwen3.6-27B:rtx-pro-6000"),
    );
    assert_eq!(bundle, "bf16");
    assert_eq!(model, "Qwen/Qwen3.6-27B:rtx-pro-6000");
}

#[test]
fn test_resolve_model_spec_empty_alias_profile_suffix_does_not_fallback() {
    let mut aliases = std::collections::HashMap::new();
    aliases.insert("sql".to_string(), "bf16:/Qwen/Qwen3.6-27B".to_string());
    let ResolvedModelSpec { bundle, model, .. } =
        resolve_model_spec_with_aliases(&aliases, "sql:", canon_of("Qwen/Qwen3.6-27B"));
    assert_eq!(bundle, "");
    assert_eq!(model, "sql:");
}

#[test]
fn test_resolve_model_spec_alias_target_profile_wins_over_request_suffix() {
    let mut aliases = std::collections::HashMap::new();
    aliases.insert(
        "sql".to_string(),
        "bf16:/Qwen/Qwen3.6-27B:bf16-sql".to_string(),
    );
    let ResolvedModelSpec { bundle, model, .. } = resolve_model_spec_with_aliases(
        &aliases,
        "sql:rtx-pro-6000",
        canon_of("Qwen/Qwen3.6-27B:bf16-sql"),
    );
    assert_eq!(bundle, "bf16");
    assert_eq!(model, "Qwen/Qwen3.6-27B:bf16-sql");
}

#[test]
fn test_resolve_model_spec_alias_bare_target_has_no_bundle() {
    // An alias with a plain (bundle-less) target resolves the model and
    // leaves the bundle empty — unchanged from the pre-feature behavior.
    let mut aliases = std::collections::HashMap::new();
    aliases.insert(
        "code".to_string(),
        "Qwen/Qwen3-4B-Instruct-2507".to_string(),
    );
    let ResolvedModelSpec { bundle, model, .. } =
        resolve_model_spec_with_aliases(&aliases, "CODE", canon_of("Qwen/Qwen3-4B-Instruct-2507"));
    assert_eq!(bundle, "");
    assert_eq!(model, "Qwen/Qwen3-4B-Instruct-2507");
}

#[test]
fn test_resolve_model_spec_caller_bundle_wins_over_alias_bundle() {
    // An explicit caller bundle on an aliased request overrides the alias's
    // bundle (the model still resolves through the alias).
    let mut aliases = std::collections::HashMap::new();
    aliases.insert("sql".to_string(), "bf16:/Qwen/Qwen3.6-27B".to_string());
    let ResolvedModelSpec { bundle, model, .. } =
        resolve_model_spec_with_aliases(&aliases, "fp8:/sql", canon_of("Qwen/Qwen3.6-27B"));
    assert_eq!(bundle, "fp8");
    assert_eq!(model, "Qwen/Qwen3.6-27B");
}

#[test]
fn test_resolve_model_spec_alias_bundle_with_sie_safe_target() {
    // The alias target's model portion may use the SIE-safe `__` form.
    let mut aliases = std::collections::HashMap::new();
    aliases.insert("sql".to_string(), "bf16:/Qwen__Qwen3.6-27B".to_string());
    let ResolvedModelSpec { bundle, model, .. } =
        resolve_model_spec_with_aliases(&aliases, "sql", canon_of("Qwen/Qwen3.6-27B"));
    assert_eq!(bundle, "bf16");
    assert_eq!(model, "Qwen/Qwen3.6-27B");
}

#[test]
fn test_resolve_model_spec_unknown_passthrough_no_bundle() {
    // Neither a real model nor an alias → verbatim model, no bundle (404 path).
    let aliases = std::collections::HashMap::new();
    let ResolvedModelSpec { bundle, model, .. } =
        resolve_model_spec_with_aliases(&aliases, "nope", |_| None);
    assert_eq!(bundle, "");
    assert_eq!(model, "nope");
}

#[test]
fn test_resolve_path_model_id_returns_original_when_unknown() {
    // Neither the path id nor the `/`-substituted variant is in the
    // registry — return the original so the 404 path references what
    // the caller actually sent rather than a guess.
    let registry = |_id: &str| None;
    assert_eq!(
        resolve_path_model_id("Org__missing-model", registry),
        "Org__missing-model"
    );
}

#[test]
fn test_resolve_path_model_id_no_double_underscore_returns_original() {
    // Path ids without `__` skip the rewrite branch entirely — even if
    // the registry would happen to match something else.
    let registry = canon_of("my-model");
    assert_eq!(resolve_path_model_id("my-model", registry), "my-model");
}

#[test]
fn test_resolve_path_model_id_folds_case_to_canonical() {
    // H1: case-variant ids must collapse to the single canonical
    // spelling so downstream labels / dispatch keys don't fan out.
    let registry = canon_of("Org/Model");
    assert_eq!(resolve_path_model_id("org/model", &registry), "Org/Model");
    assert_eq!(resolve_path_model_id("ORG/MODEL", &registry), "Org/Model");
    assert_eq!(resolve_path_model_id("Org/Model", &registry), "Org/Model");
    // `__`-encoded case variant also folds via the slash rewrite.
    assert_eq!(resolve_path_model_id("org__model", &registry), "Org/Model");
}

#[test]
fn test_proxy_request_tracing_is_generation_only() {
    assert!(should_trace_proxy_request("generate"));
    for endpoint in crate::endpoint::InferenceEndpoint::NON_GENERATION_QUEUE_LABELS {
        assert!(
            !should_trace_proxy_request(endpoint),
            "{endpoint} must keep the pre-generation proxy hot path"
        );
    }
    assert!(
        !should_trace_proxy_request("unknown"),
        "unknown endpoints must fail closed to the non-generation hot path"
    );
}

/// Handler spans must be entered around each future poll, never by a guard
/// whose lifetime crosses an await. A cross-await guard can be created on
/// one Tokio worker and dropped on another, leaving the OpenTelemetry
/// context guard in the first worker's TLS until thread teardown.
#[test]
fn async_proxy_spans_are_poll_scoped() {
    let source = include_str!("../proxy.rs");
    let forbidden_enter = [".en", "ter()"].concat();

    for (handler_start, handler_end, span_name, guard_parts) in [
        (
            "pub(crate) async fn proxy_request(",
            "\nasync fn proxy_request_inner(",
            "proxy_span",
            ["_proxy_span_", "guard"],
        ),
        (
            "pub async fn proxy_chat(",
            "\nasync fn proxy_chat_inner(",
            "chat_span",
            ["_chat_span_", "guard"],
        ),
    ] {
        let start = source
            .find(handler_start)
            .unwrap_or_else(|| panic!("handler start not found: {handler_start}"));
        let end = source[start..]
            .find(handler_end)
            .map(|offset| start + offset)
            .unwrap_or_else(|| panic!("handler end not found: {handler_end}"));
        let handler = &source[start..end];
        let compact = handler.split_whitespace().collect::<Vec<_>>().join(" ");
        let expected_tail = format!("}} .instrument({span_name}) .await }}");
        let forbidden_guard = guard_parts.concat();

        assert!(
            compact.ends_with(&expected_tail),
            "{handler_start} must instrument the complete handler remainder with {span_name}"
        );
        assert!(
            !handler.contains(&forbidden_enter),
            "{handler_start} must not hold a span entry guard across awaits"
        );
        assert!(
            !handler.contains(&forbidden_guard),
            "{handler_start} retained the old cross-await span guard"
        );
    }
}

#[test]
fn test_resolve_bundle_for_request_empty_registry_falls_back_to_caller() {
    // With an empty registry (no models), the resolver falls back to the
    // caller's bundle override, or "default" when none is given — the same
    // branch the inline `proxy_request` block took before #1543.
    let bundles_dir = tempfile::TempDir::new().unwrap();
    let models_dir = tempfile::TempDir::new().unwrap();
    let registry = ModelRegistry::new(bundles_dir.path(), models_dir.path(), true);
    assert!(!registry.has_any_models());

    let default = resolve_bundle_for_request(
        &registry,
        "org/model",
        "org/model",
        "",
        None,
        "encode",
        &|_| NotFoundHint::Suggestions(Vec::new()),
    )
    .expect("empty registry + no override resolves");
    assert_eq!(default, "default");

    let overridden = resolve_bundle_for_request(
        &registry,
        "org/model",
        "org/model",
        "custom-bundle",
        None,
        "encode",
        &|_| NotFoundHint::Suggestions(Vec::new()),
    )
    .expect("empty registry preserves caller bundle");
    assert_eq!(overridden, "custom-bundle");
}

#[test]
fn test_model_revision_header_requires_matching_worker_execution_hash() {
    let revision = "0123456789abcdef0123456789abcdef01234567";
    let execution_hash = "a".repeat(64);
    let matching: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-1",
        "success": true,
        "executed_bundle_config_hash": execution_hash.clone()
    }))
    .unwrap();
    let mut headers = HeaderMap::new();

    insert_model_revision_header(
        &mut headers,
        Some(revision),
        execution_hash.as_str(),
        &[&matching],
    );

    assert_eq!(
        headers
            .get("x-sie-model-revision")
            .and_then(|value| value.to_str().ok()),
        Some(execution_hash.as_str())
    );

    headers.clear();
    insert_model_revision_header(&mut headers, None, execution_hash.as_str(), &[&matching]);
    assert!(headers.get("x-sie-model-revision").is_none());

    let mismatching: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-2",
        "success": true,
        "executed_bundle_config_hash": "b".repeat(64)
    }))
    .unwrap();
    insert_model_revision_header(
        &mut headers,
        Some(revision),
        execution_hash.as_str(),
        &[&matching, &mismatching],
    );
    assert!(headers.get("x-sie-model-revision").is_none());

    insert_model_revision_header(&mut headers, Some(revision), &"b".repeat(64), &[&matching]);
    assert!(headers.get("x-sie-model-revision").is_none());

    let legacy: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-1",
        "success": true
    }))
    .unwrap();
    insert_model_revision_header(
        &mut headers,
        Some(revision),
        execution_hash.as_str(),
        &[&legacy],
    );
    assert!(headers.get("x-sie-model-revision").is_none());

    let mut stream_outcome = crate::queue::streaming::StreamOutcome {
        text: "ok".to_string(),
        finish_reason: "stop".to_string(),
        usage: None,
        attempt_id: "attempt-1".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: Some(execution_hash.clone()),
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    insert_buffered_generation_model_revision_header(
        &mut headers,
        Some(revision),
        execution_hash.as_str(),
        &stream_outcome,
    );
    assert_eq!(
        headers
            .get("x-sie-model-revision")
            .and_then(|value| value.to_str().ok()),
        Some(execution_hash.as_str())
    );

    headers.clear();
    stream_outcome.executed_bundle_config_hash = Some("b".repeat(64));
    insert_buffered_generation_model_revision_header(
        &mut headers,
        Some(revision),
        execution_hash.as_str(),
        &stream_outcome,
    );
    assert!(headers.get("x-sie-model-revision").is_none());

    stream_outcome.executed_bundle_config_hash = None;
    insert_buffered_generation_model_revision_header(
        &mut headers,
        Some(revision),
        execution_hash.as_str(),
        &stream_outcome,
    );
    assert!(headers.get("x-sie-model-revision").is_none());
}

#[test]
fn test_catalog_execution_hash_is_fail_closed_for_every_known_model() {
    assert!(!catalog_execution_hash_is_ready("", true));
    assert!(catalog_execution_hash_is_ready(&"a".repeat(64), true));
    assert!(catalog_execution_hash_is_ready("", false));
}

#[test]
fn test_execution_identity_header_requires_valid_unanimous_worker_proof() {
    let identity = "c".repeat(64);
    let matching: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-1",
        "success": true,
        "execution_identity_sha256": identity.clone()
    }))
    .unwrap();
    let same: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-2",
        "success": true,
        "execution_identity_sha256": identity.clone()
    }))
    .unwrap();
    let mismatching: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-3",
        "success": true,
        "execution_identity_sha256": "d".repeat(64)
    }))
    .unwrap();
    let missing: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-4",
        "success": true
    }))
    .unwrap();
    let malformed: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-5",
        "success": true,
        "execution_identity_sha256": "C".repeat(64)
    }))
    .unwrap();

    let mut headers = HeaderMap::new();
    insert_execution_identity_header(&mut headers, &[&matching, &same]);
    assert_eq!(
        headers
            .get("x-sie-execution-identity-sha256")
            .and_then(|value| value.to_str().ok()),
        Some(identity.as_str())
    );

    for results in [
        vec![&matching, &mismatching],
        vec![&matching, &missing],
        vec![&malformed],
        Vec::new(),
    ] {
        headers.clear();
        insert_execution_identity_header(&mut headers, &results);
        assert!(headers.get("x-sie-execution-identity-sha256").is_none());
    }

    let mut outcome = crate::queue::streaming::StreamOutcome {
        text: "ok".to_string(),
        finish_reason: "stop".to_string(),
        usage: None,
        attempt_id: "attempt-1".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: Some(identity.clone()),
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    insert_stream_execution_identity_header(&mut headers, &outcome);
    assert_eq!(
        headers
            .get("x-sie-execution-identity-sha256")
            .and_then(|value| value.to_str().ok()),
        Some(identity.as_str())
    );

    headers.clear();
    outcome.execution_identity_sha256 = Some("bad".to_string());
    insert_stream_execution_identity_header(&mut headers, &outcome);
    assert!(headers.get("x-sie-execution-identity-sha256").is_none());
}

#[tokio::test]
async fn buffered_generation_preserves_terminal_images_and_validated_binding() {
    use crate::queue::streaming::{ChunkEnvelope, StreamCollector};
    for (identity, binding) in [
        (Some("a".repeat(64)), Some("b".repeat(64))),
        (Some("a".repeat(64)), None),
        (None, Some("b".repeat(64))),
        (Some("bad".to_string()), Some("b".repeat(64))),
        (Some("a".repeat(64)), Some("invalid".to_string())),
        (Some("a".repeat(64)), Some("c".repeat(64))),
    ] {
        let (sender, _receiver) = tokio::sync::oneshot::channel();
        let mut collector = StreamCollector::new(sender, "test/model".into(), "default".into());
        for seq in 0..=1 {
            let chunk: ChunkEnvelope = serde_json::from_value(json!({
                "kind": "chunk", "request_id": "request-1", "attempt_id": "attempt-1",
                "seq": seq, "text_delta": "", "done": seq == 1,
                "execution_identity_sha256": if seq == 0 { identity.clone() } else { Some("a".repeat(64)) },
                "execution_binding_sha256": if seq == 0 { binding.clone() } else { Some("b".repeat(64)) },
                "finish_reason": if seq == 1 { Some("stop") } else { None },
                "usage": if seq == 1 { Some(json!({
                    "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7, "images": 1
                })) } else { None },
            })).unwrap();
            collector.apply(chunk);
        }
        let outcome = collector.build_outcome().unwrap();
        let mut headers = HeaderMap::new();
        insert_stream_execution_binding_header(&mut headers, &outcome);
        insert_stream_execution_identity_header(&mut headers, &outcome);
        assert_eq!(
            headers.contains_key("x-sie-execution-binding-sha256"),
            identity.as_deref() == Some(&"a".repeat(64))
                && binding.as_deref() == Some(&"b".repeat(64))
        );
        assert_eq!(
            headers.contains_key("x-sie-execution-identity-sha256"),
            headers.contains_key("x-sie-execution-binding-sha256")
        );
        for msgpack in [false, true] {
            let bytes = build_generate_success_body_v2("test/model", &outcome, msgpack);
            let body: serde_json::Value = if msgpack {
                rmp_serde::from_slice(&bytes).unwrap()
            } else {
                serde_json::from_slice(&bytes).unwrap()
            };
            assert_eq!(body["usage"]["images"], 1);
            assert_eq!(body["usage"]["total_tokens"], 7);
        }
    }
}

#[test]
fn test_execution_binding_header_requires_valid_unanimous_worker_proof() {
    let binding = "e".repeat(64);
    let matching: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-1",
        "success": true,
        "execution_binding_sha256": binding.clone()
    }))
    .unwrap();
    let same: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-2",
        "success": true,
        "execution_binding_sha256": binding.clone()
    }))
    .unwrap();
    let mismatching: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-3",
        "success": true,
        "execution_binding_sha256": "f".repeat(64)
    }))
    .unwrap();
    let missing: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-4",
        "success": true
    }))
    .unwrap();
    let malformed: publisher::WorkResult = serde_json::from_value(json!({
        "request_id": "request-5",
        "success": true,
        "execution_binding_sha256": "E".repeat(64)
    }))
    .unwrap();

    let mut headers = HeaderMap::new();
    insert_execution_binding_header(&mut headers, &[&matching, &same]);
    assert_eq!(
        headers
            .get("x-sie-execution-binding-sha256")
            .and_then(|value| value.to_str().ok()),
        Some(binding.as_str())
    );

    for results in [
        vec![&matching, &mismatching],
        vec![&matching, &missing],
        vec![&malformed],
        Vec::new(),
    ] {
        headers.clear();
        insert_execution_binding_header(&mut headers, &results);
        assert!(headers.get("x-sie-execution-binding-sha256").is_none());
    }

    let mut outcome = crate::queue::streaming::StreamOutcome {
        text: "ok".to_string(),
        finish_reason: "stop".to_string(),
        usage: None,
        attempt_id: "attempt-1".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: Some(binding.clone()),
        reasoning: Default::default(),
    };
    insert_stream_execution_binding_header(&mut headers, &outcome);
    assert_eq!(
        headers
            .get("x-sie-execution-binding-sha256")
            .and_then(|value| value.to_str().ok()),
        Some(binding.as_str())
    );

    headers.clear();
    outcome.execution_binding_sha256 = Some("bad".to_string());
    insert_stream_execution_binding_header(&mut headers, &outcome);
    assert!(headers.get("x-sie-execution-binding-sha256").is_none());
}

#[tokio::test]
async fn test_endpoint_error_response_envelope_matches_endpoint() {
    // generate/chat use the OpenAI `{error:{...}}` envelope; native endpoints
    // keep `{detail:{...}}`. The engine-pin errors now route through this
    // helper so a bad X-SIE-Engine on /v1/generate gets the OpenAI shape
    // rather than the native one. See #1567.
    let openai = endpoint_error_response(
        "generate",
        StatusCode::BAD_REQUEST,
        err_code::INVALID_REQUEST,
        oai_type::INVALID_REQUEST,
        oai_code::INVALID_REQUEST,
        None,
        "bad engine",
    );
    let native = endpoint_error_response(
        "encode",
        StatusCode::BAD_REQUEST,
        err_code::INVALID_REQUEST,
        oai_type::INVALID_REQUEST,
        oai_code::INVALID_REQUEST,
        None,
        "bad engine",
    );
    let openai_body: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(openai.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    let native_body: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(native.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(
        openai_body.get("error").is_some(),
        "generate must use the OpenAI envelope"
    );
    assert!(
        native_body.get("detail").is_some(),
        "encode must use the native envelope"
    );
}

#[tokio::test]
async fn dispatch_size_marker_maps_to_typed_payload_too_large() {
    use crate::queue::dispatch::DispatchPayloadTooLarge;

    let error = DispatchPayloadTooLarge::from("managed dispatch frame exceeds 67108864 bytes");
    let response = dispatch_rejection_response("extract", &error.into()).expect("known marker");
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let body: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(body["detail"]["code"], err_code::PAYLOAD_TOO_LARGE);
    assert_eq!(
        body["detail"]["message"],
        "managed dispatch frame exceeds 67108864 bytes"
    );
    assert!(
        dispatch_rejection_response(
            "extract",
            &DispatchError::Other("transport failed".to_string()),
        )
        .is_none(),
        "untyped transport failures must remain retryable service errors"
    );
}

#[tokio::test]
async fn dispatch_invalid_input_and_backpressure_have_typed_responses() {
    use crate::queue::dispatch::{DispatchBackpressure, DispatchInvalidInput};

    let invalid = dispatch_rejection_response(
        "extract",
        &DispatchInvalidInput::from("malformed audio").into(),
    )
    .expect("typed invalid input");
    assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);

    let saturated = dispatch_rejection_response(
        "extract",
        &DispatchBackpressure::from("audio preflight busy").into(),
    )
    .expect("typed backpressure");
    assert_eq!(saturated.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        saturated
            .headers()
            .get("retry-after")
            .and_then(|value| value.to_str().ok()),
        Some(BACKPRESSURE_RETRY_AFTER),
    );
}

#[test]
fn test_retry_after_defaults_pin_wire_values() {
    // These Retry-After wire strings are part of the capacity contract
    // clients/SDKs honor; pin them. See #1574.
    assert_eq!(RetryAfter::DEFAULT.provisioning, "60");
    assert_eq!(RetryAfter::DEFAULT.backpressure, "5");
    assert_eq!(RetryAfter::DEFAULT.gateway_timeout, "5");
    assert_eq!(RetryAfter::DEFAULT.model_loading, "5");
    assert_eq!(RetryAfter::DEFAULT.resource_exhausted, "5");
    assert_eq!(RetryAfter::DEFAULT.lora_loading, "5");
    assert_eq!(RetryAfter::DEFAULT.queue_full, "5");
    // The named constants alias the typed home — pin each against its wire
    // literal (not against `RetryAfter::DEFAULT.*`, which would be a
    // tautological `x == x`), so a broken alias is actually caught.
    assert_eq!(PROVISIONING_RETRY_AFTER, "60");
    assert_eq!(PROVISIONING_RETRY_AFTER_DEFAULT_S, 60);
    assert_eq!(BACKPRESSURE_RETRY_AFTER, "5");
    assert_eq!(GATEWAY_TIMEOUT_RETRY_AFTER, "5");
    assert_eq!(MODEL_LOADING_RETRY_AFTER, "5");
    assert_eq!(RESOURCE_EXHAUSTED_RETRY_AFTER, "5");
    assert_eq!(LORA_LOADING_RETRY_AFTER, "5");
    assert_eq!(QUEUE_FULL_RETRY_AFTER, "5");
}

fn admission_test_state(pool_manager: Arc<PoolManager>) -> AppState {
    let bundles_dir = tempfile::TempDir::new().unwrap();
    let models_dir = tempfile::TempDir::new().unwrap();
    std::fs::write(
        bundles_dir.path().join("default.yaml"),
        "name: default\nadapters:\n  - module\ndefault: true\n",
    )
    .unwrap();
    let mut gpu_profile_map = std::collections::HashMap::new();
    gpu_profile_map.insert("l4".to_string(), "l4".to_string());
    let configured_physical_lanes = crate::state::demand_tracker::PhysicalLaneCatalog::try_new(
        [
            ("default", "l4", "default"),
            (
                "test-zero-assigned-native",
                "l4",
                "test-zero-assigned-native-bundle",
            ),
            (
                "test-zero-assigned-openai",
                "l4",
                "test-zero-assigned-openai-bundle",
            ),
            ("test-bp-demand-pool", "l4", "test-bp-demand-bundle"),
        ]
        .into_iter()
        .map(|(pool, profile, bundle)| {
            crate::state::demand_tracker::PhysicalLane::try_new(pool, profile, bundle).unwrap()
        }),
    )
    .unwrap();
    let config = crate::config::Config {
        host: "127.0.0.1".to_string(),
        port: 0,
        worker_urls: Vec::new(),
        use_kubernetes: false,
        k8s_namespace: "default".to_string(),
        k8s_service: String::new(),
        k8s_port: 0,
        health_mode: "http".to_string(),
        nats_url: String::new(),
        nats_user: String::new(),
        nats_password: String::new(),
        nats_config_trusted_producers: Vec::new(),
        auth_mode: "none".to_string(),
        auth_tokens: Vec::new(),
        admin_token: String::new(),
        auth_exempt_operational: false,
        log_level: "info".to_string(),
        json_logs: false,
        enable_pools: true,
        hot_reload: false,
        watch_polling: false,
        multi_router: false,
        request_timeout: 30.0,
        max_item_text_bytes: 2 * 1024 * 1024,
        max_stream_pending: 1024,
        max_lane_in_flight_items: crate::queue::lane_admission::DEFAULT_MAX_LANE_IN_FLIGHT_ITEMS,
        lane_backpressure_enforce: false,
        stream_max_age_s: 300,
        stream_storage: crate::config::StreamStorage::Memory,
        stream_num_replicas: 1,
        configured_gpus: vec!["l4".to_string()],
        gpu_profile_map,
        configured_physical_lanes: configured_physical_lanes.clone(),
        static_queue_pools: Vec::new(),
        model_aliases: std::collections::HashMap::new(),
        published_model_aliases: Default::default(),
        retired_models: Default::default(),
        bundles_dir: bundles_dir.path().to_string_lossy().to_string(),
        models_dir: models_dir.path().to_string_lossy().to_string(),
        config_service_url: None,
        config_service_token: None,
        config_modal_proxy_token: None,
        payload_store_url: String::new(),
        public_base_url: None,
    };
    AppState {
        registry: Arc::new(WorkerRegistry::new(Duration::from_secs(30), None)),
        config: Arc::new(config),
        model_registry: Arc::new(crate::state::model_registry::ModelRegistry::new(
            bundles_dir.path(),
            models_dir.path(),
            true,
        )),
        pool_manager,
        work_publisher: None,
        lane_backlog_source: None,
        demand_tracker: Arc::new(crate::state::demand_tracker::DemandTracker::new(
            configured_physical_lanes,
        )),
        config_epoch: crate::state::config_epoch::ConfigEpoch::new(),
        model_access_policy: None,
    }
}

struct FixedGenerationRoutePolicy {
    customer_model: &'static str,
    intent: GenerationRequestIntent,
    route: GovernedGenerationRoute,
}

struct PermissiveModelAccessPolicy {
    generation: Arc<dyn crate::server::GenerationRoutePolicy>,
}

impl crate::server::ModelAccessPolicy for PermissiveModelAccessPolicy {
    fn visible(&self, _resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        true
    }

    fn generation_route_policy(&self) -> Option<&dyn crate::server::GenerationRoutePolicy> {
        Some(self.generation.as_ref())
    }
}

fn install_generation_policy(
    state: &mut AppState,
    policy: Arc<dyn crate::server::GenerationRoutePolicy>,
) {
    state.model_access_policy = Some(Arc::new(PermissiveModelAccessPolicy { generation: policy }));
}

impl crate::server::GenerationRoutePolicy for FixedGenerationRoutePolicy {
    fn resolve(
        &self,
        customer_model: &str,
        intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        (customer_model == self.customer_model && intent == self.intent).then(|| self.route.clone())
    }
}

fn fixed_generation_route(
    model: &str,
    intent: GenerationRequestIntent,
) -> FixedGenerationRoutePolicy {
    FixedGenerationRoutePolicy {
        customer_model: "vendor/model",
        intent,
        route: GovernedGenerationRoute {
            model: model.to_string(),
            bundle: "default".to_string(),
            pool: "default".to_string(),
            machine_profile: "l4".to_string(),
        },
    }
}

#[derive(Default)]
struct RecordingGenerationRoutePolicy {
    calls: std::sync::Mutex<Vec<(String, GenerationRequestIntent)>>,
}

impl RecordingGenerationRoutePolicy {
    fn take_calls(&self) -> Vec<(String, GenerationRequestIntent)> {
        std::mem::take(&mut *self.calls.lock().expect("route-policy call lock"))
    }
}

impl crate::server::GenerationRoutePolicy for RecordingGenerationRoutePolicy {
    fn resolve(
        &self,
        customer_model: &str,
        intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        self.calls
            .lock()
            .expect("route-policy call lock")
            .push((customer_model.to_string(), intent));
        let model = match intent {
            GenerationRequestIntent::Default => customer_model.to_string(),
            GenerationRequestIntent::Grammar => format!("{customer_model}:no-spec"),
        };
        Some(GovernedGenerationRoute {
            model,
            bundle: "default".to_string(),
            pool: "default".to_string(),
            machine_profile: "l4".to_string(),
        })
    }
}

async fn recording_generation_state() -> (Arc<AppState>, Arc<RecordingGenerationRoutePolicy>) {
    let pool_manager = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    pool_manager.create_default_pool().await;
    let mut state = admission_test_state(pool_manager);
    state.model_registry = Arc::new(grammar_routed_registry());
    let policy = Arc::new(RecordingGenerationRoutePolicy::default());
    install_generation_policy(&mut state, policy.clone());
    (Arc::new(state), policy)
}

/// A policy that is installed but compiles no route at all, and records every
/// id it was asked about. The recording is what makes the #3441 ordering
/// observable: an unknown model must 404 without the policy ever being
/// consulted, and "was consulted" is not visible in the status code alone.
#[derive(Default)]
struct EmptyGenerationRoutePolicy {
    asked: std::sync::Mutex<Vec<String>>,
}

impl EmptyGenerationRoutePolicy {
    fn asked(&self) -> Vec<String> {
        self.asked.lock().expect("asked lock").clone()
    }
}

impl crate::server::GenerationRoutePolicy for EmptyGenerationRoutePolicy {
    fn resolve(
        &self,
        customer_model: &str,
        _intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        self.asked
            .lock()
            .expect("asked lock")
            .push(customer_model.to_string());
        None
    }
}

struct MappedGenerationRoutePolicy {
    routes: std::collections::HashMap<(String, GenerationRequestIntent), GovernedGenerationRoute>,
}

impl crate::server::GenerationRoutePolicy for MappedGenerationRoutePolicy {
    fn resolve(
        &self,
        customer_model: &str,
        intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        self.routes
            .get(&(customer_model.to_string(), intent))
            .cloned()
    }
}

#[derive(Default)]
struct GenerationTargetProbe {
    targets: std::sync::Mutex<Vec<(String, PublishTarget)>>,
    params: std::sync::Mutex<Vec<WorkParams>>,
    worker_chunks: std::sync::Mutex<Vec<serde_json::Value>>,
}

impl GenerationTargetProbe {
    fn collect_worker_chunks(
        &self,
        display_model: &str,
    ) -> Option<(
        oneshot::Receiver<StreamOutcome>,
        broadcast::Receiver<ChunkEnvelope>,
    )> {
        let chunks = self.worker_chunks.lock().expect("chunk probe lock").clone();
        if chunks.is_empty() {
            return None;
        }
        let (tx, rx) = oneshot::channel();
        let mut collector = crate::queue::streaming::StreamCollector::new(
            tx,
            display_model.to_string(),
            "default".to_string(),
        );
        let tap = collector.install_chunk_tap();
        for chunk in chunks {
            collector.apply(serde_json::from_value(chunk).expect("worker chunk"));
        }
        let outcome = collector.build_outcome().expect("worker terminal");
        collector.sender.take().unwrap().send(outcome).unwrap();
        Some((rx, tap))
    }

    fn take_params(&self) -> WorkParams {
        self.params
            .lock()
            .expect("params probe lock")
            .pop()
            .expect("generation publish params")
    }

    fn take_target(&self) -> (String, PublishTarget) {
        self.targets
            .lock()
            .expect("target probe lock")
            .pop()
            .expect("generation publish target")
    }

    fn target_count(&self) -> usize {
        self.targets.lock().expect("target probe lock").len()
    }
}

#[async_trait::async_trait]
impl WorkDispatcher for GenerationTargetProbe {
    fn supports_execution_authority_v1(&self) -> bool {
        true
    }

    async fn publish_work(
        self: Arc<Self>,
        target: PublishTarget,
        _admission_pool: &str,
        _endpoint: &str,
        _model: &str,
        display_model: &str,
        _engine: &str,
        _bundle_config_hash: &str,
        _items: Vec<rmpv::Value>,
        params: &WorkParams,
    ) -> Result<
        (
            String,
            oneshot::Receiver<Vec<WorkResult>>,
            DispatchDurability,
        ),
        DispatchError,
    > {
        self.params.lock().unwrap().push(params.clone());
        self.targets
            .lock()
            .unwrap()
            .push((display_model.to_string(), target));
        Err(DispatchError::Other(
            "numeric probe refusal after target capture".into(),
        ))
    }

    async fn publish_generate_streaming(
        &self,
        target: PublishTarget,
        display_model: &str,
        _engine: &str,
        _bundle_config_hash: &str,
        params: &WorkParams,
        _admission_pool: &str,
    ) -> Result<
        (
            String,
            oneshot::Receiver<StreamOutcome>,
            Arc<Notify>,
            DispatchDurability,
        ),
        String,
    > {
        self.params
            .lock()
            .expect("params probe lock")
            .push(params.clone());
        self.targets
            .lock()
            .expect("target probe lock")
            .push((display_model.to_string(), target));
        if let Some((rx, _tap)) = self.collect_worker_chunks(display_model) {
            return Ok((
                "request-1".to_string(),
                rx,
                Arc::new(Notify::new()),
                DispatchDurability::accepted(),
            ));
        }
        let (tx, rx) = oneshot::channel();
        tx.send(StreamOutcome {
            text: "ok".to_string(),
            finish_reason: "stop".to_string(),
            usage: Some(crate::queue::streaming::UsageBlock {
                upstream_usage: None,
                gpu_second: None,
                images: None,
                prompt_tokens_details: None,
                completion_tokens_details: None,
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            }),
            attempt_id: "attempt-1".to_string(),
            ttft_ms: None,
            tpot_ms: None,
            error: None,
            origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
            tool_calls: None,
            logprobs: None,
            candidates: Vec::new(),
            executed_bundle_config_hash: None,
            execution_identity_sha256: None,
            execution_binding_sha256: None,
            reasoning: Default::default(),
        })
        .expect("target probe outcome receiver");
        Ok((
            "request-1".to_string(),
            rx,
            Arc::new(Notify::new()),
            DispatchDurability::accepted(),
        ))
    }

    async fn publish_generate_streaming_sse(
        &self,
        target: PublishTarget,
        display_model: &str,
        _engine: &str,
        bundle_config_hash: &str,
        params: &WorkParams,
        _admission_pool: &str,
    ) -> Result<
        (
            String,
            oneshot::Receiver<StreamOutcome>,
            broadcast::Receiver<ChunkEnvelope>,
            DispatchDurability,
        ),
        String,
    > {
        self.params
            .lock()
            .expect("params probe lock")
            .push(params.clone());
        self.targets
            .lock()
            .expect("target probe lock")
            .push((display_model.to_string(), target));
        if let Some((rx, tap)) = self.collect_worker_chunks(display_model) {
            return Ok((
                "request-1".to_string(),
                rx,
                tap,
                DispatchDurability::accepted(),
            ));
        }
        let (tx, rx) = oneshot::channel();
        let mut collector = crate::queue::streaming::StreamCollector::new(
            tx,
            display_model.to_string(),
            "default".to_string(),
        );
        let tap = collector.install_chunk_tap();
        let terminal = serde_json::from_value(json!({
            "kind": "chunk", "request_id": "request-1", "attempt_id": "attempt-1",
            "seq": 0, "text_delta": "ok", "done": true, "is_first": true,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "executed_bundle_config_hash": bundle_config_hash,
            "execution_identity_sha256": "c".repeat(64),
            "execution_binding_sha256": "d".repeat(64)
        }))
        .unwrap();
        assert_eq!(
            collector.apply(terminal),
            crate::queue::streaming::ChunkApplied::Terminal
        );
        let outcome = collector.build_outcome().unwrap();
        collector.sender.take().unwrap().send(outcome).unwrap();
        Ok((
            "request-1".to_string(),
            rx,
            tap,
            DispatchDurability::accepted(),
        ))
    }

    async fn publish_cancel(&self, _request_id: &str) {}

    fn begin_work_abandonment(&self, _request_id: &str) -> bool {
        true
    }

    async fn finish_work_abandonment(&self, _request_id: &str) {}

    async fn republish_to_pool(
        &self,
        _request_id: &str,
        _reason: &'static str,
    ) -> Result<bool, String> {
        Ok(false)
    }

    async fn republish_pending_result_to_pool(
        &self,
        _request_id: &str,
        _reason: &'static str,
    ) -> Result<bool, String> {
        Ok(false)
    }

    fn drop_pending_stream(&self, _request_id: &str) {}

    fn pending_generation_snapshot(&self) -> PendingGenerationSnapshot {
        PendingGenerationSnapshot::default()
    }

    fn pending_generation_for_model(&self, _model_id: &str) -> PendingGenerationSnapshot {
        PendingGenerationSnapshot::default()
    }

    fn stream_observed_first_chunk(&self, _request_id: &str) -> bool {
        false
    }

    fn stream_chunk_timing(&self, _request_id: &str) -> Option<(Option<Instant>, Option<Instant>)> {
        None
    }
}

fn mixed_governed_registry() -> crate::state::model_registry::ModelRegistry {
    use crate::types::model::{ModelConfig, ProfileConfig};

    let registry = grammar_routed_registry();
    let mut profiles = std::collections::HashMap::new();
    profiles.insert(
        "default".to_string(),
        ProfileConfig {
            kv_budget_tokens: None,
            max_output_tokens: None,
            grammar_profile: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            adapter_path: Some("sie_server.adapters.sentence_transformer:Adapter".to_string()),
            max_batch_tokens: Some(4096),
            compute_precision: None,
            adapter_options: None,
            extends: None,
        },
    );
    let tasks: serde_json::Value = serde_saphyr::from_str(
        "generate:\n  capabilities:\n    grammar: [json_schema]\n    streaming: false\n",
    )
    .expect("generation task");
    registry
        .add_model_config(ModelConfig {
            name: "org/h".to_string(),
            hf_revision: None,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool: None,
            profiles,
            inputs: None,
            max_sequence_length: None,
            tasks: Some(tasks),
        })
        .expect("h100 test model");
    registry
}

async fn mixed_governed_generation_state(
    reverse_insertion: bool,
) -> (Arc<AppState>, Arc<GenerationTargetProbe>) {
    let profiles = vec![
        "l4".to_string(),
        "a100-80gb".to_string(),
        "h100".to_string(),
    ];
    let pool_manager = Arc::new(PoolManager::new(profiles.clone()));
    pool_manager.create_default_pool().await;
    let mut state = admission_test_state(pool_manager);
    state.model_registry = Arc::new(mixed_governed_registry());

    let physical_lanes = crate::state::demand_tracker::PhysicalLaneCatalog::try_from_raw(
        profiles.iter().map(|profile| {
            (
                "default".to_string(),
                profile.clone(),
                "default".to_string(),
            )
        }),
    )
    .expect("mixed physical lanes");
    let config = Arc::make_mut(&mut state.config);
    config.configured_gpus = profiles.clone();
    config.gpu_profile_map = profiles
        .iter()
        .map(|profile| (profile.clone(), profile.clone()))
        .collect();
    config.configured_physical_lanes = physical_lanes.clone();
    state.demand_tracker = Arc::new(crate::state::demand_tracker::DemandTracker::new(
        physical_lanes,
    ));

    let mut routes = vec![
        (
            ("org/g".to_string(), GenerationRequestIntent::Default),
            GovernedGenerationRoute {
                model: "org/g".to_string(),
                bundle: "default".to_string(),
                pool: "default".to_string(),
                machine_profile: "l4".to_string(),
            },
        ),
        (
            ("org/g".to_string(), GenerationRequestIntent::Grammar),
            GovernedGenerationRoute {
                model: "org/g:no-spec".to_string(),
                bundle: "default".to_string(),
                pool: "default".to_string(),
                machine_profile: "a100-80gb".to_string(),
            },
        ),
        (
            ("org/h".to_string(), GenerationRequestIntent::Default),
            GovernedGenerationRoute {
                model: "org/h".to_string(),
                bundle: "default".to_string(),
                pool: "default".to_string(),
                machine_profile: "h100".to_string(),
            },
        ),
    ];
    if reverse_insertion {
        routes.reverse();
    }
    install_generation_policy(
        &mut state,
        Arc::new(MappedGenerationRoutePolicy {
            routes: routes.into_iter().collect(),
        }),
    );

    let (bundle_hash, _, _) = state
        .model_registry
        .bundle_execution_evidence("default", "default", "org/g");
    let mut worker_profiles = profiles;
    if reverse_insertion {
        worker_profiles.reverse();
    }
    for profile in worker_profiles {
        let mut status = worker_msg("default", &profile, "default");
        status.name = format!("worker-{profile}");
        status.bundle_config_hash = bundle_hash.clone();
        state
            .registry
            .update_worker(&format!("http://worker-{profile}:8080"), status)
            .await;
    }

    let probe = Arc::new(GenerationTargetProbe::default());
    state.work_publisher = Some(probe.clone());
    (Arc::new(state), probe)
}

fn assert_generation_target(
    target: (String, PublishTarget),
    display_model: &str,
    model: &str,
    profile: &str,
) {
    assert_eq!(target.0, display_model);
    let (pool, machine_profile, bundle, dispatch_model) = match target.1 {
        PublishTarget::Worker {
            pool,
            machine_profile,
            bundle,
            model,
            ..
        }
        | PublishTarget::VerifiedWorker {
            pool,
            machine_profile,
            bundle,
            model,
            ..
        }
        | PublishTarget::Pool {
            pool,
            machine_profile,
            bundle,
            model,
        } => (pool, machine_profile, bundle, model),
    };
    assert_eq!(
        (
            pool.as_str(),
            machine_profile.as_str(),
            bundle.as_str(),
            dispatch_model.as_str()
        ),
        ("default", profile, "default", model)
    );
}

fn json_request(uri: &str, body: serde_json::Value) -> Request {
    Request::builder()
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).expect("request JSON")))
        .expect("request")
}

fn broken_request_body() -> Body {
    Body::from_stream(futures_util::stream::iter([
        Ok::<_, std::io::Error>(vec![b' '; 8]),
        Err(std::io::Error::other("sensitive transport detail")),
    ]))
}

#[tokio::test]
async fn request_body_error_distinguishes_limits_from_read_failures() {
    let limit = 16;
    for streamed in [false, true] {
        for size in [limit, limit + 1, limit * 2] {
            let body = if streamed {
                Body::from_stream(futures_util::stream::iter([Ok::<_, std::io::Error>(
                    vec![b'x'; size],
                )]))
            } else {
                Body::from(vec![b'x'; size])
            };
            let result = to_bytes(body, limit).await;
            if size == limit {
                assert_eq!(result.unwrap().len(), limit);
            } else {
                let (status, code, message) = request_body_error(&result.unwrap_err(), limit);
                assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
                assert_eq!(code, err_code::PAYLOAD_TOO_LARGE);
                assert_eq!(message, "Request body too large (max 16 bytes)");
            }
        }
    }
    let error = to_bytes(broken_request_body(), limit).await.unwrap_err();
    let (status, code, message) = request_body_error(&error, limit);
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(code, err_code::INVALID_REQUEST);
    assert_eq!(message, "Failed to read request body");
    let misleading = axum::Error::new(std::io::Error::other("length limit exceeded"));
    assert_eq!(
        request_body_error(&misleading, limit).0,
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn request_body_error_compat_handlers_preserve_envelopes() {
    let state = Arc::new(admission_test_state(Arc::new(PoolManager::new(vec![
        "l4".to_string()
    ]))));
    for route in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/embeddings",
        "/v1/rerank",
        "/v2/rerank",
    ] {
        for oversized in [false, true] {
            let body = if oversized {
                Body::from(vec![b'x'; MAX_NATIVE_REQUEST_BODY + 1])
            } else {
                broken_request_body()
            };
            let req = Request::builder().uri(route).body(body).unwrap();
            let response = match route {
                "/v1/chat/completions" => proxy_chat(State(state.clone()), req).await,
                "/v1/completions" => proxy_completions(State(state.clone()), req).await,
                "/v1/responses" => proxy_responses(State(state.clone()), req).await,
                "/v1/embeddings" => proxy_openai_embeddings(State(state.clone()), req).await,
                "/v1/rerank" => proxy_rerank(State(state.clone()), req).await,
                _ => proxy_rerank_v2(State(state.clone()), req).await,
            };
            assert_eq!(
                response.status(),
                if oversized {
                    StatusCode::PAYLOAD_TOO_LARGE
                } else {
                    StatusCode::BAD_REQUEST
                },
                "{route}"
            );
            assert!(response.headers().get("retry-after").is_none());
            let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            let message = if route.ends_with("rerank") {
                value["message"].as_str().unwrap()
            } else {
                assert!(value["error"]["code"].is_string());
                value["error"]["message"].as_str().unwrap()
            };
            assert!(!message.contains("sensitive transport detail"));
            if oversized {
                assert!(message.contains("Request body too large"));
            } else {
                assert_eq!(message, "Failed to read request body");
            }
        }
    }
}

async fn truncation_gateway() -> TestGateway {
    let gateway = TestGateway::new(&[crate::handlers::test_support::LOCAL_ENCODE_MODEL]).await;
    gateway
        .add_verified_worker("local-1", LOCAL_LANE, &["acme/local"])
        .await;
    gateway
}

#[tokio::test]
async fn native_encode_passes_through_the_truncated_item_flag() {
    let gateway = truncation_gateway().await;
    gateway.dispatcher.return_encode_items(vec![
        json!({"dense": [0.5, 0.25]}),
        json!({"dense": [0.5, 0.25], "truncated": true}),
    ]);
    let response = proxy_encode(
        State(Arc::clone(&gateway.state)),
        json_request(
            "/v1/encode/acme/local",
            json!({"items": [{"text": "short"}, {"text": "long"}]}),
        ),
    )
    .await
    .into_response();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(body["items"][0].get("truncated").is_none());
    assert_eq!(body["items"][1]["truncated"], true);

    let mut request = json_request(
        "/v1/encode/acme/local",
        json!({"items": [{"text": "short"}, {"text": "long"}]}),
    );
    request.headers_mut().insert(
        axum::http::header::ACCEPT,
        HeaderValue::from_static("application/msgpack"),
    );
    let response = proxy_encode(State(Arc::clone(&gateway.state)), request)
        .await
        .into_response();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    let body: Value = rmp_serde::from_slice(&bytes).unwrap();
    assert!(body["items"][0].get("truncated").is_none());
    assert_eq!(body["items"][1]["truncated"], true);
}

#[tokio::test]
async fn embeddings_report_a_truncated_input_in_a_header_only() {
    let gateway = truncation_gateway().await;
    gateway.dispatcher.return_encode_items(vec![
        json!({"dense": [0.5, 0.25]}),
        json!({"dense": [0.5, 0.25], "truncated": true}),
    ]);
    let response = proxy_openai_embeddings(
        State(Arc::clone(&gateway.state)),
        json_request(
            "/v1/embeddings",
            json!({"model": "acme/local", "input": ["short", "long"]}),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers().get("x-sie-input-truncated").unwrap(),
        "true"
    );
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    for item in body["data"].as_array().unwrap() {
        let mut keys: Vec<_> = item.as_object().unwrap().keys().cloned().collect();
        keys.sort();
        assert_eq!(keys, ["embedding", "index", "object"]);
    }
}

#[tokio::test]
async fn embeddings_without_truncation_carry_no_truncation_header() {
    let gateway = truncation_gateway().await;
    let response = proxy_openai_embeddings(
        State(Arc::clone(&gateway.state)),
        json_request(
            "/v1/embeddings",
            json!({"model": "acme/local", "input": ["short", "also short"]}),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.headers().get("x-sie-input-truncated").is_none());
}

#[test]
fn encode_items_report_truncation_only_for_a_true_flag() {
    assert!(!encode_items_report_truncation(&[]));
    assert!(!encode_items_report_truncation(&[json!({"dense": [1.0]})]));
    assert!(!encode_items_report_truncation(&[
        json!({"truncated": false}),
        json!({"truncated": "true"}),
    ]));
    assert!(encode_items_report_truncation(&[
        json!({}),
        json!({"truncated": true}),
    ]));
}

#[tokio::test]
async fn request_body_error_native_handlers_reject_before_dispatch() {
    let pool_manager = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    pool_manager.create_default_pool().await;
    let mut state = admission_test_state(pool_manager);
    let probe = Arc::new(GenerationTargetProbe::default());
    state.work_publisher = Some(probe.clone());
    let (hash, _, _) =
        state
            .model_registry
            .bundle_execution_evidence("default", "default", "test-model");
    let mut worker = worker_msg("default", "l4", "default");
    worker.bundle_config_hash = hash;
    state
        .registry
        .update_worker("http://worker:8080", worker)
        .await;
    let state = Arc::new(state);
    for endpoint in ["encode", "score", "extract", "generate"] {
        for oversized in [false, true] {
            let body = if oversized {
                Body::from(vec![b'x'; native_request_body_limit(endpoint) + 1])
            } else {
                broken_request_body()
            };
            let req = Request::builder()
                .uri(format!("/v1/{endpoint}/test-model"))
                .header("x-sie-machine-profile", "l4")
                .body(body)
                .unwrap();
            let response = proxy_request(State(state.clone()), req, endpoint).await;
            assert_eq!(
                response.status(),
                if oversized {
                    StatusCode::PAYLOAD_TOO_LARGE
                } else {
                    StatusCode::BAD_REQUEST
                },
                "{endpoint}"
            );
            assert!(response.headers().get("retry-after").is_none());
            let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            let error = if endpoint == "generate" {
                &value["error"]
            } else {
                &value["detail"]
            };
            assert_eq!(
                error["code"],
                if endpoint == "generate" {
                    oai_code::INVALID_REQUEST
                } else if oversized {
                    err_code::PAYLOAD_TOO_LARGE
                } else {
                    err_code::INVALID_REQUEST
                }
            );
            let message = error["message"].as_str().unwrap();
            assert!(!message.contains("sensitive transport detail"));
            if !oversized {
                assert_eq!(message, "Failed to read request body");
            }
            assert_eq!(probe.target_count(), 0);
        }
    }
}

#[tokio::test]
async fn governed_native_generate_routes_default_and_grammar_before_worker_lookup() {
    for (body, expected_intent) in [
        (
            serde_json::json!({"prompt": "hello", "max_new_tokens": 4}),
            GenerationRequestIntent::Default,
        ),
        (
            serde_json::json!({
                "prompt": "hello",
                "max_new_tokens": 4,
                "grammar": {"json_schema": {"type": "object"}}
            }),
            GenerationRequestIntent::Grammar,
        ),
    ] {
        let (state, policy) = recording_generation_state().await;
        let response = proxy_request(
            State(state),
            json_request("/v1/generate/org%2Fg", body),
            "generate",
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            policy.take_calls(),
            vec![("org/g".to_string(), expected_intent)]
        );
    }
}

#[tokio::test]
async fn governed_openai_generation_routes_chat_completions_and_responses() {
    let cases = [
        (
            "/v1/chat/completions",
            serde_json::json!({
                "model": "org/g",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4
            }),
            GenerationRequestIntent::Default,
        ),
        (
            "/v1/chat/completions",
            serde_json::json!({
                "model": "org/g",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "schema": {"type": "object"}
                    }
                }
            }),
            GenerationRequestIntent::Grammar,
        ),
        (
            "/v1/completions",
            serde_json::json!({
                "model": "org/g",
                "prompt": "hello",
                "max_tokens": 4
            }),
            GenerationRequestIntent::Default,
        ),
        (
            "/v1/responses",
            serde_json::json!({
                "model": "org/g",
                "input": "hello",
                "max_output_tokens": 4
            }),
            GenerationRequestIntent::Default,
        ),
    ];

    for (uri, body, expected_intent) in cases {
        let (state, policy) = recording_generation_state().await;
        let request = json_request(uri, body);
        let response = match uri {
            "/v1/chat/completions" => proxy_chat(State(state), request).await,
            "/v1/completions" => proxy_completions(State(state), request).await,
            "/v1/responses" => proxy_responses(State(state), request).await,
            _ => unreachable!("bounded OpenAI generation test surface"),
        };
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            policy.take_calls(),
            vec![("org/g".to_string(), expected_intent)],
            "governed route lookup for {uri}"
        );
    }
}

#[tokio::test]
async fn chat_tool_names_outside_the_openai_pattern_are_refused_before_routing() {
    let chat = |name: &str| {
        serde_json::json!({
            "model": "org/g",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "tools": [
                {"type": "function", "function": {"name": "get_weather"}},
                {"type": "function", "function": {"name": name}}
            ]
        })
    };
    let too_long = "a".repeat(65);
    let longest = "A".repeat(64);
    for (name, valid) in [
        ("math.factorial", false),
        ("two words", false),
        ("caf\u{e9}", false),
        ("a/b", false),
        (too_long.as_str(), false),
        ("get-weather_2", true),
        (longest.as_str(), true),
    ] {
        let (state, policy) = recording_generation_state().await;
        let response = proxy_chat(
            State(state),
            json_request("/v1/chat/completions", chat(name)),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{name}");
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .expect("read body");
        let error: serde_json::Value = serde_json::from_slice(&body).expect("body is JSON");
        assert!(policy.take_calls().is_empty(), "{name} reached routing");
        if valid {
            // The fixture model declares no tool support, so a request
            // that passed validation is refused by the capability gate.
            assert_eq!(error["error"]["code"], "unsupported_field", "{name}");
            assert_eq!(error["error"]["param"], "tools", "{name}");
        } else {
            assert_eq!(error["error"]["code"], "invalid_request", "{name}");
            assert_eq!(error["error"]["param"], "tools[1].function.name", "{name}");
        }
    }
}

#[tokio::test]
async fn governed_generation_dispatch_targets_are_exact_and_order_independent() {
    for reverse_insertion in [false, true] {
        let (state, probe) = mixed_governed_generation_state(reverse_insertion).await;

        let response = proxy_request(
            State(Arc::clone(&state)),
            json_request(
                "/v1/generate/org%2Fg",
                serde_json::json!({"prompt": "hello", "max_new_tokens": 4}),
            ),
            "generate",
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_generation_target(probe.take_target(), "org/g", "org/g", "l4");

        let response = proxy_request(
            State(Arc::clone(&state)),
            json_request(
                "/v1/generate/org%2Fg",
                serde_json::json!({
                    "prompt": "hello",
                    "max_new_tokens": 4,
                    "grammar": {"json_schema": {"type": "object"}}
                }),
            ),
            "generate",
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_generation_target(probe.take_target(), "org/g", "org/g:no-spec", "a100-80gb");

        let response = proxy_chat(
            State(Arc::clone(&state)),
            json_request(
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "org/h",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 4
                }),
            ),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_generation_target(probe.take_target(), "org/h", "org/h", "h100");

        let response = proxy_chat(
            State(Arc::clone(&state)),
            json_request(
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "org/g",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 4,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "answer",
                            "schema": {"type": "object"}
                        }
                    }
                }),
            ),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_generation_target(probe.take_target(), "org/g", "org/g:no-spec", "a100-80gb");

        let response = proxy_completions(
            State(Arc::clone(&state)),
            json_request(
                "/v1/completions",
                serde_json::json!({
                    "model": "org/g",
                    "prompt": "hello",
                    "max_tokens": 4
                }),
            ),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_generation_target(probe.take_target(), "org/g", "org/g", "l4");

        let response = proxy_responses(
            State(Arc::clone(&state)),
            json_request(
                "/v1/responses",
                serde_json::json!({
                    "model": "org/h",
                    "input": "hello",
                    "max_output_tokens": 4
                }),
            ),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_generation_target(probe.take_target(), "org/h", "org/h", "h100");
    }
}

#[tokio::test]
async fn remote_forbid_generation_surfaces_dispatch_a_model_without_a_remote_route_normally() {
    for (surface, stream) in [
        ("generate", false),
        ("generate", true),
        ("chat", false),
        ("chat", true),
        ("completions", false),
        ("completions", true),
        ("responses", false),
    ] {
        let (state, probe) = mixed_governed_generation_state(false).await;
        let (uri, body) = match surface {
            "generate" => (
                "/v1/generate/org%2Fg",
                json!({"prompt":"hello","max_new_tokens":4,"stream":stream}),
            ),
            "chat" => (
                "/v1/chat/completions",
                json!({"model":"org/g","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"stream":stream}),
            ),
            "completions" => (
                "/v1/completions",
                json!({"model":"org/g","prompt":"hello","max_tokens":4,"stream":stream}),
            ),
            _ => (
                "/v1/responses",
                json!({"model":"org/g","input":"hello","max_output_tokens":4}),
            ),
        };
        for capable in [false, true] {
            let mut worker = worker_msg("default", "l4", "default");
            worker.name = "worker-l4".into();
            worker.bundle_config_hash = state
                .model_registry
                .compute_bundle_config_hash_for_pool("default", "default");
            worker.supports_execution_authority_v1 = capable;
            state
                .registry
                .update_worker("http://worker-l4:8080", worker)
                .await;
            let mut request = json_request(uri, body.clone());
            request
                .headers_mut()
                .insert("x-sie-remote", HeaderValue::from_static("forbid"));
            let response = match surface {
                "generate" => proxy_request(State(state.clone()), request, "generate").await,
                "chat" => proxy_chat(State(state.clone()), request).await,
                "completions" => proxy_completions(State(state.clone()), request).await,
                _ => proxy_responses(State(state.clone()), request).await,
            };
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{surface}/{stream}/{capable}"
            );
            assert!(!matches!(
                probe.take_target().1,
                PublishTarget::VerifiedWorker { .. }
            ));
            assert!(!probe.take_params().require_execution_authority_v1);
            let _ = axum::body::to_bytes(response.into_body(), 16384)
                .await
                .unwrap();
        }
    }
}

fn reasoning_worker_chunk(seq: u32, fields: serde_json::Value) -> serde_json::Value {
    let mut chunk = json!({
        "kind": "chunk", "request_id": "request-1", "attempt_id": "attempt-1",
        "seq": seq, "text_delta": "", "done": false,
    });
    chunk
        .as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    chunk
}

fn reasoning_worker_terminal(seq: u32, fields: serde_json::Value) -> serde_json::Value {
    let mut terminal = json!({
        "done": true, "finish_reason": "stop",
        "usage": {"prompt_tokens": 1, "completion_tokens": 3, "total_tokens": 4},
    });
    terminal
        .as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    reasoning_worker_chunk(seq, terminal)
}

#[tokio::test]
async fn chat_include_reasoning_reaches_the_worker_and_the_answer_only_when_set() {
    for include_reasoning in [None, Some(false), Some(true)] {
        for stream in [false, true] {
            let (state, probe) = mixed_governed_generation_state(false).await;
            *probe.worker_chunks.lock().unwrap() = vec![
                reasoning_worker_chunk(0, json!({"reasoning_delta": "why "})),
                reasoning_worker_chunk(1, json!({"text_delta": "Hi", "is_first": true})),
                reasoning_worker_terminal(2, json!({})),
            ];
            let mut body = json!({
                "model": "org/g",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "stream": stream,
            });
            if let Some(value) = include_reasoning {
                body["include_reasoning"] = json!(value);
            }
            let response = proxy_chat(
                State(Arc::clone(&state)),
                json_request("/v1/chat/completions", body),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                probe
                    .take_params()
                    .generate
                    .expect("generate")
                    .include_reasoning,
                include_reasoning
            );
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
                .await
                .unwrap();
            let expected = (include_reasoning == Some(true)).then_some("why ");
            if stream {
                let text = String::from_utf8(bytes.to_vec()).unwrap();
                let deltas: Vec<serde_json::Value> = text
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|data| *data != "[DONE]")
                    .map(|data| serde_json::from_str::<serde_json::Value>(data).unwrap())
                    .filter_map(|event| event["choices"].get(0).map(|c| c["delta"].clone()))
                    .collect();
                let reasoning: String = deltas
                    .iter()
                    .filter_map(|delta| delta["reasoning_content"].as_str())
                    .collect();
                let content: String = deltas
                    .iter()
                    .filter_map(|delta| delta["content"].as_str())
                    .collect();
                assert_eq!(content, "Hi");
                assert_eq!(
                    (!reasoning.is_empty()).then_some(reasoning.as_str()),
                    expected
                );
            } else {
                let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                let message = &value["choices"][0]["message"];
                assert_eq!(message["content"], "Hi");
                assert_eq!(
                    message.get("reasoning_content").and_then(|v| v.as_str()),
                    expected
                );
            }
        }
    }
}

#[tokio::test]
async fn chat_reasoning_effort_is_refused_before_publication_or_reaches_the_worker() {
    use crate::types::model::{ModelConfig, ProfileConfig};

    let (state, probe) = mixed_governed_generation_state(false).await;
    let body = |value: &str| {
        json!({
            "model": "org/g",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "reasoning_effort": value,
        })
    };
    let refused = proxy_chat(
        State(Arc::clone(&state)),
        json_request("/v1/chat/completions", body("low")),
    )
    .await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    let error: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(refused.into_body(), 1 << 16)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(error["error"]["param"], "reasoning_effort");
    assert_eq!(error["error"]["code"], "unsupported_field");
    assert_eq!(
        error["error"]["message"],
        "Model 'org/g' does not support reasoning_effort; send the request without it"
    );

    let profile = ProfileConfig {
        kv_budget_tokens: None,
        max_output_tokens: None,
        grammar_profile: None,
        chat_template_kwargs: None,
        reasoning_effort: None,
        adapter_path: Some("sie_server.adapters.sentence_transformer:Adapter".to_string()),
        max_batch_tokens: Some(4096),
        compute_precision: None,
        adapter_options: None,
        extends: None,
    };
    let mut no_spec = profile.clone();
    no_spec.adapter_options = Some(json!({"loadtime": {"speculative": {"enabled": false}}}));
    let tasks: serde_json::Value = serde_saphyr::from_str(
        "generate:\n  grammar_profile: no-spec\n  capabilities:\n    grammar: [json_schema]\n  reasoning_effort:\n    values:\n      low:\n        chat_template_kwargs:\n          reasoning_effort: low\n",
    )
    .unwrap();
    state
        .model_registry
        .add_model_config_authoritative(ModelConfig {
            name: "org/g".to_string(),
            hf_revision: None,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool: None,
            profiles: [
                ("default".to_string(), profile),
                ("no-spec".to_string(), no_spec),
            ]
            .into_iter()
            .collect(),
            inputs: None,
            max_sequence_length: None,
            tasks: Some(tasks),
        })
        .expect("declared model");

    let undeclared = proxy_chat(
        State(Arc::clone(&state)),
        json_request("/v1/chat/completions", body("high")),
    )
    .await;
    assert_eq!(undeclared.status(), StatusCode::BAD_REQUEST);

    *probe.worker_chunks.lock().unwrap() = vec![
        reasoning_worker_chunk(0, json!({"text_delta": "Hi", "is_first": true})),
        reasoning_worker_terminal(1, json!({})),
    ];
    let accepted = proxy_chat(
        State(Arc::clone(&state)),
        json_request("/v1/chat/completions", body("low")),
    )
    .await;
    let status = accepted.status();
    let text = String::from_utf8(
        axum::body::to_bytes(accepted.into_body(), 1 << 16)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        probe
            .take_params()
            .generate
            .expect("generate")
            .reasoning_effort
            .as_deref(),
        Some("low")
    );
}

#[tokio::test]
async fn chat_response_format_forwards_a_named_effort_beside_the_grammar_effort() {
    use crate::types::model::{ModelConfig, ProfileConfig};

    let (state, probe) = mixed_governed_generation_state(false).await;
    let profile = ProfileConfig {
        kv_budget_tokens: None,
        max_output_tokens: None,
        grammar_profile: None,
        chat_template_kwargs: None,
        reasoning_effort: None,
        adapter_path: Some("sie_server.adapters.sentence_transformer:Adapter".to_string()),
        max_batch_tokens: Some(4096),
        compute_precision: None,
        adapter_options: None,
        extends: None,
    };
    let mut no_spec = profile.clone();
    no_spec.adapter_options = Some(json!({"loadtime": {"speculative": {"enabled": false}}}));
    let tasks: serde_json::Value = serde_saphyr::from_str(
        "generate:\n  grammar_profile: no-spec\n  capabilities:\n    grammar: [json_schema]\n  reasoning_effort:\n    default: high\n    grammar: none\n    values:\n      none:\n        chat_template_kwargs:\n          reasoning_effort: none\n      high: {}\n",
    )
    .unwrap();
    state
        .model_registry
        .add_model_config_authoritative(ModelConfig {
            name: "org/g".to_string(),
            hf_revision: None,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool: None,
            profiles: [
                ("default".to_string(), profile),
                ("no-spec".to_string(), no_spec),
            ]
            .into_iter()
            .collect(),
            inputs: None,
            max_sequence_length: None,
            tasks: Some(tasks),
        })
        .expect("declared model");
    let body = |value: Option<&str>| {
        let mut body = json!({
            "model": "org/g",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "response_format": {"type": "json_object"},
        });
        if let Some(value) = value {
            body["reasoning_effort"] = json!(value);
        }
        body
    };

    for value in [Some("high"), Some("none"), None] {
        *probe.worker_chunks.lock().unwrap() = vec![
            reasoning_worker_chunk(0, json!({"text_delta": "{}", "is_first": true})),
            reasoning_worker_terminal(1, json!({})),
        ];
        let accepted = proxy_chat(
            State(Arc::clone(&state)),
            json_request("/v1/chat/completions", body(value)),
        )
        .await;
        let status = accepted.status();
        let text = String::from_utf8(
            axum::body::to_bytes(accepted.into_body(), 1 << 16)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert_eq!(status, StatusCode::OK, "{value:?}: {text}");
        let generate = probe.take_params().generate.expect("generate");
        assert!(generate.grammar.is_some(), "{value:?}");
        assert_eq!(generate.reasoning_effort.as_deref(), value);
    }
}

#[tokio::test]
async fn chat_include_reasoning_keeps_each_candidate_reasoning_on_its_choice() {
    let (state, probe) = mixed_governed_generation_state(false).await;
    *probe.worker_chunks.lock().unwrap() = vec![
        reasoning_worker_chunk(0, json!({"reasoning_delta": "R0"})),
        reasoning_worker_chunk(1, json!({"reasoning_delta": "R1", "choice_index": 1})),
        reasoning_worker_terminal(
            2,
            json!({"candidates": [
                {"text": "A", "finish_reason": "stop"},
                {"text": "B", "finish_reason": "length"},
            ]}),
        ),
    ];
    let response = proxy_chat(
        State(state),
        json_request(
            "/v1/chat/completions",
            json!({
                "model": "org/g",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "n": 2,
                "include_reasoning": true,
            }),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let choices = value["choices"].as_array().expect("choices");
    let answered: Vec<(&str, &str)> = choices
        .iter()
        .map(|choice| {
            (
                choice["message"]["content"].as_str().unwrap(),
                choice["message"]["reasoning_content"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(answered, vec![("A", "R0"), ("B", "R1")]);
}

#[tokio::test]
async fn remote_forbid_numeric_surfaces_publish_a_routed_model_only_to_verified_workers() {
    for (surface, routed) in [
        "encode",
        "score",
        "extract",
        "embeddings",
        "rerank",
        "rerank-v2",
    ]
    .into_iter()
    .flat_map(|surface| [(surface, true), (surface, false)])
    {
        let (mut state, _bundles, _models) = embeddings_dimensions_state();
        let path = _models.path().join("embedder.yaml");
        let mut raw = std::fs::read_to_string(&path).unwrap();
        if surface == "extract" {
            // This transport authority test needs a valid extraction task.
            raw = raw.replace("tasks:\n", "tasks:\n  extract: {}\n");
        }
        if matches!(surface, "score" | "rerank" | "rerank-v2") {
            // Likewise a valid score task for the score surfaces.
            raw = raw.replace("tasks:\n", "tasks:\n  score: {}\n");
        }
        if routed {
            std::fs::write(
                _bundles.path().join("remote.yaml"),
                "name: remote\npriority: 1\ndefault: false\nadapters:\n  - sie_server.adapters.remote.sie\n",
            )
            .unwrap();
            raw.push_str(
                "  remote:\n    adapter_path: sie_server.adapters.remote.sie:SieUpstreamAdapter\n    adapter_options:\n      loadtime:\n        upstream: team-sie\n        upstream_model: known/embedder\nrouting:\n  policy: fallback\n  fallback_profile: remote\n",
            );
        }
        std::fs::write(path, raw).unwrap();
        state.model_registry.reload();
        assert_eq!(
            state.model_registry.has_remote_route("known/embedder"),
            routed
        );
        state.pool_manager.create_default_pool().await;
        let probe = Arc::new(GenerationTargetProbe::default());
        state.work_publisher = Some(probe.clone());
        let state = Arc::new(state);
        let (uri, body) = match surface {
            "encode" => (
                "/v1/encode/known%2Fembedder",
                json!({"items":[{"text":"hello"}]}),
            ),
            "score" => (
                "/v1/score/known%2Fembedder",
                json!({"query":{"text":"hello"},"items":[{"text":"world"}]}),
            ),
            "extract" => (
                "/v1/extract/known%2Fembedder",
                json!({"items":[{"text":"hello"}],"labels":["topic"]}),
            ),
            "embeddings" => (
                "/v1/embeddings",
                json!({"model":"known/embedder","input":"hello"}),
            ),
            "rerank" => (
                "/v1/rerank",
                json!({"model":"known/embedder","query":"hello","documents":["world"]}),
            ),
            _ => (
                "/v2/rerank",
                json!({"model":"known/embedder","query":"hello","documents":["world"]}),
            ),
        };
        for capable in [false, true] {
            let mut worker = worker_msg("default", "l4", "default");
            worker.name = "verified-worker".into();
            worker.bundle_config_hash = state
                .model_registry
                .compute_bundle_config_hash_for_pool("default", "default");
            worker.supports_execution_authority_v1 = capable;
            state
                .registry
                .update_worker("http://verified-worker:8080", worker)
                .await;
            let mut request = json_request(uri, body.clone());
            request
                .headers_mut()
                .insert("x-sie-remote", HeaderValue::from_static("forbid"));
            let response = match surface {
                "embeddings" => proxy_openai_embeddings(State(state.clone()), request).await,
                "rerank" => proxy_rerank(State(state.clone()), request).await,
                "rerank-v2" => proxy_rerank_v2(State(state.clone()), request).await,
                _ => proxy_request(State(state.clone()), request, surface).await,
            };
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{surface}/{routed}/{capable}"
            );
            if !routed {
                assert!(!matches!(
                    probe.take_target().1,
                    PublishTarget::VerifiedWorker { .. }
                ));
                assert!(!probe.take_params().require_execution_authority_v1);
            } else if capable {
                assert!(
                    matches!(probe.take_target().1, PublishTarget::VerifiedWorker { worker_id, .. } if worker_id == "verified-worker")
                );
                assert!(probe.take_params().require_execution_authority_v1);
            } else {
                assert_eq!(response.headers()["retry-after"], "5");
                assert_eq!(probe.target_count(), 0);
            }
        }
    }
}

#[test]
fn remote_forbid_requires_local_snapshot_with_nonempty_hash() {
    let mut headers = HeaderMap::new();
    headers.insert("x-sie-remote", HeaderValue::from_static("forbid"));
    let local = crate::types::model::ServedBy::Local;
    assert!(remote_control_response("encode", &headers, Some(&local), "hash").is_none());
    for side in [None, Some(&local)] {
        let response = remote_control_response("encode", &headers, side, "").unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.headers()["retry-after"], "5");
    }
    let remote = crate::types::model::ServedBy::Remote {
        upstream: Some("private".into()),
    };
    assert_eq!(
        remote_control_response("encode", &headers, Some(&remote), "hash")
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn native_sse_revision_contract_distinguishes_catalog_and_execution_evidence() {
    let (state, _) = mixed_governed_generation_state(false).await;
    let weights_revision = "0123456789abcdef0123456789abcdef01234567";
    state
        .model_registry
        .add_model_config(
            serde_json::from_value(json!({
                "sie_id": "org/g",
                "hf_revision": weights_revision,
                "profiles": {"default": {
                    "adapter_path": "sie_server.adapters.sentence_transformer:Adapter",
                    "max_batch_tokens": 4096
                }}
            }))
            .unwrap(),
        )
        .unwrap();
    let (execution_hash, catalog_revision, _) = state
        .model_registry
        .bundle_execution_evidence("default", "default", "org/g");
    assert_eq!(catalog_revision.as_deref(), Some(weights_revision));
    assert_eq!(execution_hash.len(), 64);
    assert_ne!(execution_hash, weights_revision);
    let mut worker = worker_msg("default", "l4", "default");
    worker.bundle_config_hash = execution_hash;
    state
        .registry
        .update_worker("http://worker-l4:8080", worker)
        .await;

    let response = proxy_request(
        State(state),
        json_request(
            "/v1/generate/org%2Fg",
            json!({
                "prompt": "hello", "max_new_tokens": 4, "stream": true
            }),
        ),
        "generate",
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    for header in [
        "x-sie-model-revision",
        "x-sie-execution-identity-sha256",
        "x-sie-execution-binding-sha256",
    ] {
        assert!(!response.headers().contains_key(header));
    }
    let bytes = tokio::time::timeout(
        Duration::from_secs(5),
        axum::body::to_bytes(response.into_body(), 16384),
    )
    .await
    .unwrap()
    .unwrap();
    let body = std::str::from_utf8(&bytes).unwrap();
    let events: Vec<serde_json::Value> = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect();
    let terminal = events.iter().find(|event| event["done"] == true).unwrap();
    assert_eq!(terminal["execution_identity_sha256"], "c".repeat(64));
    assert_eq!(terminal["execution_binding_sha256"], "d".repeat(64));
    assert!(body.contains("data: [DONE]"));
    assert!(!body.contains(weights_revision));
}

#[tokio::test]
async fn non_streaming_model_rejects_all_streaming_ingresses_before_publish() {
    let (state, probe) = mixed_governed_generation_state(false).await;
    let cases = [
        (
            "/v1/generate/org%2Fh",
            serde_json::json!({
                "prompt": "hello",
                "max_new_tokens": 4,
                "stream": true
            }),
            "generate",
        ),
        (
            "/v1/chat/completions",
            serde_json::json!({
                "model": "org/h",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "stream": true
            }),
            "chat",
        ),
        (
            "/v1/completions",
            serde_json::json!({
                "model": "org/h",
                "prompt": "hello",
                "max_tokens": 4,
                "stream": true
            }),
            "completions",
        ),
    ];

    for (uri, body, endpoint) in cases {
        let response = match endpoint {
            "generate" => {
                proxy_request(State(Arc::clone(&state)), json_request(uri, body), endpoint).await
            }
            "chat" => proxy_chat(State(Arc::clone(&state)), json_request(uri, body)).await,
            "completions" => {
                proxy_completions(State(Arc::clone(&state)), json_request(uri, body)).await
            }
            _ => unreachable!("bounded streaming ingress"),
        };
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{endpoint}");
        let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
            .await
            .expect("error response body");
        let value: serde_json::Value = serde_json::from_slice(&body).expect("error response JSON");
        assert_eq!(
            value["error"]["code"],
            oai_code::UNSUPPORTED_FIELD,
            "{endpoint}"
        );
        assert_eq!(value["error"]["param"], "stream", "{endpoint}");
        assert_eq!(probe.target_count(), 0, "{endpoint} published queue work");
    }
}

#[tokio::test]
async fn non_streaming_native_generate_rejects_before_cold_lane_demand() {
    let (state, probe) = mixed_governed_generation_state(false).await;
    let mut state = Arc::try_unwrap(state).unwrap_or_else(|_| panic!("unique test state"));
    state.registry = Arc::new(WorkerRegistry::new(Duration::from_secs(30), None));
    let state = Arc::new(state);

    let response = proxy_request(
        State(Arc::clone(&state)),
        json_request(
            "/v1/generate/org%2Fh",
            serde_json::json!({
                "prompt": "hello",
                "max_new_tokens": 4,
                "stream": true
            }),
        ),
        "generate",
    )
    .await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(state.demand_tracker.active_lanes().is_empty());
    assert_eq!(probe.target_count(), 0);
}

#[tokio::test]
async fn non_streaming_native_generate_rejects_before_zero_cap_admission() {
    let pool_manager = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    pool_manager.create_default_pool().await;
    pool_manager
        .create_pool_with_caps(
            "tenant",
            std::collections::HashMap::from([("l4".to_string(), 0)]),
            std::collections::HashMap::from([("l4".to_string(), 0)]),
            None,
            None,
            0,
            vec![],
        )
        .await
        .expect("zero-cap test pool");
    let mut state = admission_test_state(pool_manager);
    state.model_registry = Arc::new(mixed_governed_registry());
    install_generation_policy(
        &mut state,
        Arc::new(MappedGenerationRoutePolicy {
            routes: [(
                ("org/h".to_string(), GenerationRequestIntent::Default),
                GovernedGenerationRoute {
                    model: "org/h".to_string(),
                    bundle: "default".to_string(),
                    pool: "tenant".to_string(),
                    machine_profile: "l4".to_string(),
                },
            )]
            .into_iter()
            .collect(),
        }),
    );
    let probe = Arc::new(GenerationTargetProbe::default());
    state.work_publisher = Some(probe.clone());
    let state = Arc::new(state);

    let response = proxy_request(
        State(Arc::clone(&state)),
        json_request(
            "/v1/generate/org%2Fh",
            serde_json::json!({
                "prompt": "hello",
                "max_new_tokens": 4,
                "stream": true
            }),
        ),
        "generate",
    )
    .await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(state.demand_tracker.active_lanes().is_empty());
    assert_eq!(probe.target_count(), 0);
}

#[tokio::test]
async fn self_hosted_native_grammar_dispatches_profile_variant_after_one_parse() {
    let (state, probe) = mixed_governed_generation_state(false).await;
    let mut state = Arc::try_unwrap(state).unwrap_or_else(|_| panic!("unique test state"));
    state.model_access_policy = None;
    let state = Arc::new(state);
    let mut request = json_request(
        "/v1/generate/org%2Fg",
        serde_json::json!({
            "prompt": "hello",
            "max_new_tokens": 4,
            "grammar": {"json_schema": {"type": "object"}}
        }),
    );
    request.headers_mut().insert(
        "x-sie-machine-profile",
        HeaderValue::from_static("a100-80gb"),
    );

    let response = proxy_request(State(state), request, "generate").await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_generation_target(probe.take_target(), "org/g", "org/g:no-spec", "a100-80gb");
}

/// A reason-first schema: property and keyword order deliberately
/// non-alphabetical at every level, so a sorted re-serialisation
/// anywhere between the request body and the queue payload shows up.
const REASON_FIRST_SCHEMA: &str = r#"{
        "type": "object",
        "properties": {
            "zeta_reasoning": {"type": "string"},
            "answer": {
                "type": "object",
                "properties": {"value": {"type": "string"}, "confidence": {"type": "number"}},
                "required": ["value", "confidence"]
            }
        },
        "required": ["zeta_reasoning", "answer"]
    }"#;

/// Build a request from literal body text so the test controls the
/// exact key order on the wire (a `json!` value would not).
fn raw_json_request(uri: &str, body: String) -> Request {
    Request::builder()
        .uri(uri)
        .header("content-type", "application/json")
        .header("x-sie-machine-profile", "a100-80gb")
        .body(Body::from(body))
        .expect("request")
}

fn msgpack_field(value: &rmpv::Value, key: &str) -> rmpv::Value {
    value
        .as_map()
        .expect("msgpack map")
        .iter()
        .find(|(k, _)| k.as_str() == Some(key))
        .map(|(_, v)| v.clone())
        .unwrap_or_else(|| panic!("missing {key:?} in {value}"))
}

fn msgpack_keys(value: &rmpv::Value) -> Vec<String> {
    value
        .as_map()
        .expect("msgpack map")
        .iter()
        .map(|(k, _)| k.as_str().expect("string key").to_string())
        .collect()
}

/// Encode the captured generate params exactly as the queue publisher
/// does (`rmp_serde::to_vec_named`) and return `grammar.value` decoded
/// from those bytes.
fn queued_json_schema(params: &WorkParams) -> rmpv::Value {
    let generate = params.generate.as_ref().expect("generate params");
    let bytes = rmp_serde::to_vec_named(generate).expect("encode generate payload");
    let decoded = rmpv::decode::read_value(&mut bytes.as_slice()).expect("decode payload");
    let grammar = msgpack_field(&decoded, "grammar");
    assert_eq!(
        msgpack_field(&grammar, "kind").as_str(),
        Some("json_schema")
    );
    msgpack_field(&grammar, "value")
}

fn assert_reason_first_order(schema: &rmpv::Value) {
    assert_eq!(msgpack_keys(schema), ["type", "properties", "required"]);
    let properties = msgpack_field(schema, "properties");
    assert_eq!(msgpack_keys(&properties), ["zeta_reasoning", "answer"]);
    let answer = msgpack_field(&properties, "answer");
    assert_eq!(msgpack_keys(&answer), ["type", "properties", "required"]);
    assert_eq!(
        msgpack_keys(&msgpack_field(&answer, "properties")),
        ["value", "confidence"]
    );
}

async fn reason_first_state() -> (Arc<AppState>, Arc<GenerationTargetProbe>) {
    let (state, probe) = mixed_governed_generation_state(false).await;
    let mut state = Arc::try_unwrap(state).unwrap_or_else(|_| panic!("unique test state"));
    state.model_access_policy = None;
    (Arc::new(state), probe)
}

#[tokio::test]
async fn chat_response_format_json_schema_reaches_queue_in_caller_property_order() {
    let (state, probe) = reason_first_state().await;
    let body = format!(
        r#"{{"model": "org/g",
                "messages": [{{"role": "user", "content": "hello"}}],
                "max_tokens": 4,
                "response_format": {{
                    "type": "json_schema",
                    "json_schema": {{"name": "reason_first", "schema": {REASON_FIRST_SCHEMA}}}
                }}}}"#
    );

    let response = proxy_chat(State(state), raw_json_request("/v1/chat/completions", body)).await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_generation_target(probe.take_target(), "org/g", "org/g:no-spec", "a100-80gb");
    assert_reason_first_order(&queued_json_schema(&probe.take_params()));
}

#[tokio::test]
async fn native_json_schema_grammar_reaches_queue_in_caller_property_order() {
    let (state, probe) = reason_first_state().await;
    let body = format!(
        r#"{{"prompt": "hello", "max_new_tokens": 4,
                "grammar": {{"json_schema": {REASON_FIRST_SCHEMA}}}}}"#
    );

    let response = proxy_request(
        State(state),
        raw_json_request("/v1/generate/org%2Fg", body),
        "generate",
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_generation_target(probe.take_target(), "org/g", "org/g:no-spec", "a100-80gb");
    assert_reason_first_order(&queued_json_schema(&probe.take_params()));
}

#[test]
fn msgpack_json_schema_grammar_keeps_caller_property_order() {
    // Decode straight into rmpv so the msgpack map keeps the text's
    // key order without going through serde_json::Value.
    let schema_msgpack: rmpv::Value =
        serde_json::from_str(REASON_FIRST_SCHEMA).expect("schema as msgpack value");
    let body = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (
            rmpv::Value::from("grammar"),
            rmpv::Value::Map(vec![(rmpv::Value::from("json_schema"), schema_msgpack)]),
        ),
    ];
    let generate = generate_params_from_rmpv(&body)
        .expect("rmpv ok")
        .expect("some params");
    let params = WorkParams {
        generate: Some(generate),
        ..Default::default()
    };
    assert_reason_first_order(&queued_json_schema(&params));
}

/// An extract request's `output_schema` and `options`, keys deliberately
/// not alphabetical: an adapter that reads a mapping of options in order
/// answers differently when they arrive sorted.
const CALLER_ORDER_EXTRACT_PARAMS: &str = r#"{
        "output_schema": {
            "priority": "string",
            "intent": {"choice": {"refund": "asks for money back", "cancel": "wants to stop", "billing": "asks about a charge"}},
            "frustration": "number"
        },
        "options": {"threshold": 0.5, "label_criteria": {"refund": "r", "cancel": "c", "billing": "b"}, "multi_label": false}
    }"#;

fn assert_caller_order_extract_params(params: &WorkParams) {
    let queued = |value: &serde_json::Value| -> rmpv::Value {
        let bytes = rmp_serde::to_vec_named(value).expect("encode queue field");
        rmpv::decode::read_value(&mut bytes.as_slice()).expect("decode queue field")
    };
    let schema = queued(params.output_schema.as_ref().expect("output_schema"));
    assert_eq!(msgpack_keys(&schema), ["priority", "intent", "frustration"]);
    assert_eq!(
        msgpack_keys(&msgpack_field(&msgpack_field(&schema, "intent"), "choice")),
        ["refund", "cancel", "billing"]
    );
    let options = queued(params.options.as_ref().expect("options"));
    assert_eq!(
        msgpack_keys(&options),
        ["threshold", "label_criteria", "multi_label"]
    );
    assert_eq!(
        msgpack_keys(&msgpack_field(&options, "label_criteria")),
        ["refund", "cancel", "billing"]
    );
}

#[test]
fn extract_output_schema_and_options_reach_queue_in_caller_key_order() {
    let json_body =
        format!(r#"{{"items": [{{"text": "hi"}}], "params": {CALLER_ORDER_EXTRACT_PARAMS}}}"#);
    let (_, params) =
        parse_queue_request(json_body.as_bytes(), false, "extract").expect("json body");
    assert_caller_order_extract_params(&params);

    // Decode the params straight into rmpv so the msgpack body keeps the
    // text's key order without going through serde_json::Value.
    let params_msgpack: rmpv::Value =
        serde_json::from_str(CALLER_ORDER_EXTRACT_PARAMS).expect("params as msgpack value");
    let body = rmpv::Value::Map(vec![
        (
            rmpv::Value::from("items"),
            rmpv::Value::Array(vec![rmpv::Value::Map(vec![(
                rmpv::Value::from("text"),
                rmpv::Value::from("hi"),
            )])]),
        ),
        (rmpv::Value::from("params"), params_msgpack),
    ]);
    let mut msgpack_body = Vec::new();
    rmpv::encode::write_value(&mut msgpack_body, &body).expect("encode msgpack body");
    let (_, params) = parse_queue_request(&msgpack_body, true, "extract").expect("msgpack body");
    assert_caller_order_extract_params(&params);
}

#[tokio::test]
async fn installed_empty_generation_policy_fails_native_and_openai_closed() {
    let pool_manager = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    pool_manager.create_default_pool().await;
    let mut state = admission_test_state(pool_manager);
    state.model_registry = Arc::new(grammar_routed_registry());
    install_generation_policy(&mut state, Arc::new(EmptyGenerationRoutePolicy::default()));
    let state = Arc::new(state);

    let native = proxy_request(
        State(Arc::clone(&state)),
        json_request(
            "/v1/generate/org%2Fg",
            serde_json::json!({"prompt": "hello", "max_new_tokens": 4}),
        ),
        "generate",
    )
    .await;
    assert_eq!(native.status(), StatusCode::SERVICE_UNAVAILABLE);

    let chat = proxy_chat(
        State(state),
        json_request(
            "/v1/chat/completions",
            serde_json::json!({
                "model": "org/g",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4
            }),
        ),
    )
    .await;
    assert_eq!(chat.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[test]
fn governed_generation_route_is_exact_and_missing_keys_fail_closed() {
    let pool_manager = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut state = admission_test_state(pool_manager);
    install_generation_policy(
        &mut state,
        Arc::new(fixed_generation_route(
            "vendor/model:no-spec",
            GenerationRequestIntent::Grammar,
        )),
    );

    let route = governed_generation_route(
        &state,
        "vendor/model",
        "vendor/model:no-spec",
        GenerationRequestIntent::Grammar,
    )
    .expect("matching governed route")
    .expect("installed policy route");
    assert_eq!(route.machine_profile, "l4");
    assert_eq!(route.model, "vendor/model:no-spec");

    let missing = governed_generation_route(
        &state,
        "vendor/model",
        "vendor/model",
        GenerationRequestIntent::Default,
    )
    .expect_err("a governed mapping miss must not fall back");
    assert_eq!(missing.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[test]
fn governed_generation_route_adopts_omitted_headers_and_rejects_wrong_gpu() {
    let pool_manager = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let state = admission_test_state(pool_manager);
    let route = fixed_generation_route("vendor/model", GenerationRequestIntent::Default).route;

    let adopted = governed_profile_and_pool(&state, &HeaderMap::new(), &route)
        .expect("omitted overrides adopt the compiled route");
    assert_eq!(adopted.gpu, "l4");
    assert_eq!(adopted.pool_name, "default");

    let mut headers = HeaderMap::new();
    headers.insert("x-sie-machine-profile", HeaderValue::from_static("h100"));
    let rejected = match governed_profile_and_pool(&state, &headers, &route) {
        Err(response) => response,
        Ok(_) => panic!("a conflicting GPU pin must not select a sibling lane"),
    };
    assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);

    let mut conflicting_pool_headers = HeaderMap::new();
    conflicting_pool_headers.insert(
        "x-sie-machine-profile",
        HeaderValue::from_static("default/l4"),
    );
    conflicting_pool_headers.insert("x-sie-pool", HeaderValue::from_static("other"));
    let rejected = match governed_profile_and_pool(&state, &conflicting_pool_headers, &route) {
        Err(response) => response,
        Ok(_) => panic!("conflicting inline and explicit pool pins must fail"),
    };
    assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);

    for header in ["x-sie-machine-profile", "x-sie-pool"] {
        let mut invalid_utf8 = HeaderMap::new();
        invalid_utf8.insert(
            header,
            HeaderValue::from_bytes(b"\xff").expect("opaque header"),
        );
        let rejected = match governed_profile_and_pool(&state, &invalid_utf8, &route) {
            Err(response) => response,
            Ok(_) => panic!("invalid UTF-8 routing headers must fail"),
        };
        assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);
    }
}

#[tokio::test]
async fn governed_native_route_rejects_incompatible_compiled_bundle() {
    let pool_manager = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut state = admission_test_state(pool_manager);
    let mut policy = fixed_generation_route("vendor/model", GenerationRequestIntent::Default);
    policy.route.bundle = "missing-bundle".to_string();
    install_generation_policy(&mut state, Arc::new(policy));

    let result = resolve_routing(
        &state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        "/v1/generate/vendor%2Fmodel",
        "generate",
        Some(GenerationRequestIntent::Default),
    )
    .await;

    match result {
        Ok(_) => panic!("incompatible compiled bundle must fail closed"),
        Err(response) => assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE),
    }
}

/// A governed managed deployment whose registry holds exactly one generation
/// model (`org/g`, with its `:no-spec` grammar variant) and whose installed
/// policy compiles no route at all — so every governed lookup that runs is a
/// miss, and a miss is a 503. Also carries an operator alias onto a model the
/// data plane does not have, so the alias spelling can be exercised too.
async fn governed_deployment_with_no_compiled_routes(
) -> (Arc<AppState>, Arc<EmptyGenerationRoutePolicy>) {
    let pool_manager = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    pool_manager.create_default_pool().await;
    let mut state = admission_test_state(pool_manager);
    state.model_registry = Arc::new(grammar_routed_registry());
    let mut config = (*state.config).clone();
    config
        .model_aliases
        .insert("retired".to_string(), "vendor/missing".to_string());
    state.config = Arc::new(config);
    let policy = Arc::new(EmptyGenerationRoutePolicy::default());
    install_generation_policy(&mut state, policy.clone());
    (Arc::new(state), policy)
}

fn openai_error(body: &serde_json::Value, path: &str) -> (String, String, String) {
    let error = &body["error"];
    for field in ["type", "code", "param"] {
        assert!(
            error[field].is_string(),
            "{path}: OpenAI error envelope is missing `{field}`: {body}"
        );
    }
    (
        error["type"].as_str().expect("type").to_string(),
        error["code"].as_str().expect("code").to_string(),
        error["param"].as_str().expect("param").to_string(),
    )
}

/// #3441 ordering lock on the NATIVE PUBLIC ROUTE: a model that does not
/// resolve in this data plane is answered `404 MODEL_NOT_FOUND` before the
/// governed `(customer_model, intent)` lookup can report its miss as a 503.
///
/// Driven through `proxy_request`, not `governed_generation_route`: the
/// helper-level test proves a miss fails closed, which is precisely the
/// verdict that used to leak onto this route, so it cannot observe the
/// ordering. `policy.asked()` is the ordering evidence — the status code alone
/// cannot distinguish "404 first" from "asked, missed, then 404 anyway".
///
/// The spellings cover the ways one absent id can reach the route: the SDK
/// `__` form (the prod-US 2026-08-14 report), percent-encoded and literal
/// slashes, case folding, a `:profile` suffix, an explicit `bundle:/` pin, and
/// an operator alias whose target is absent. Each runs with and without a
/// grammar block, because grammar is the other intent the governed key carries.
#[tokio::test]
async fn native_generate_unknown_model_404s_before_the_governed_lookup() {
    let (state, policy) = governed_deployment_with_no_compiled_routes().await;
    let bodies = [
        serde_json::json!({"prompt": "hello", "max_new_tokens": 4}),
        serde_json::json!({
            "prompt": "hello",
            "max_new_tokens": 4,
            "grammar": {"json_schema": {"type": "object"}}
        }),
    ];

    for path in [
        "/v1/generate/Qwen__Qwen3-4B-Instruct-2507",
        "/v1/generate/vendor%2Fmissing",
        "/v1/generate/vendor/missing",
        "/v1/generate/VENDOR__MISSING",
        "/v1/generate/vendor%2Fmissing%3Ano-spec",
        "/v1/generate/default%3A%2Fvendor%2Fmissing",
        "/v1/generate/retired",
    ] {
        for body in &bodies {
            let response = proxy_request(
                State(Arc::clone(&state)),
                json_request(path, body.clone()),
                "generate",
            )
            .await;
            assert_eq!(
                response.status(),
                StatusCode::NOT_FOUND,
                "{path} must be terminally not-found, not a retryable 503"
            );
            let body = to_bytes(response.into_body(), 64 * 1024)
                .await
                .expect("body");
            let body: serde_json::Value = serde_json::from_slice(&body).expect("error JSON");
            assert_eq!(
                openai_error(&body, path),
                (
                    "model_not_found".to_string(),
                    "model_not_found".to_string(),
                    "model".to_string()
                ),
                "{path}"
            );
        }
    }
    assert!(
        policy.asked().is_empty(),
        "governed lookup ran for models this deployment does not have: {:?}",
        policy.asked()
    );

    // The control, and the half of the contract this fix must NOT widen: a
    // model the registry DOES have, whose governed route was never compiled,
    // is deployment drift. It still fails closed as 503 — and the policy is
    // consulted, which is what proves the 404 above is about absence and not
    // about the governed step having been skipped wholesale.
    let known = proxy_request(
        State(Arc::clone(&state)),
        json_request(
            "/v1/generate/org%2Fg",
            serde_json::json!({"prompt": "hello", "max_new_tokens": 4}),
        ),
        "generate",
    )
    .await;
    assert_eq!(known.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(policy.asked(), vec!["org/g".to_string()]);
}

/// #2542 no-oracle rendering, carried onto the #3441 path: the governed
/// deployment's unknown-model 404 must be **byte-identical** to the one the
/// same registry gives with no policy installed. If the governed surface grew
/// its own wording, the response would tell a caller whether this deployment
/// governs generation at all.
#[tokio::test]
async fn governed_unknown_model_404_is_byte_identical_to_the_ungoverned_one() {
    let path = "/v1/generate/Qwen__Qwen3-4B-Instruct-2507";
    let body = serde_json::json!({"prompt": "hello", "max_new_tokens": 4});

    let (governed_state, _policy) = governed_deployment_with_no_compiled_routes().await;
    let governed = proxy_request(
        State(governed_state),
        json_request(path, body.clone()),
        "generate",
    )
    .await;
    assert_eq!(governed.status(), StatusCode::NOT_FOUND);

    let (ungoverned_state, _) = governed_deployment_with_no_compiled_routes().await;
    let mut ungoverned_state =
        Arc::try_unwrap(ungoverned_state).unwrap_or_else(|_| panic!("unique test state"));
    ungoverned_state.model_access_policy = None;
    let ungoverned = proxy_request(
        State(Arc::new(ungoverned_state)),
        json_request(path, body),
        "generate",
    )
    .await;
    assert_eq!(ungoverned.status(), StatusCode::NOT_FOUND);

    let governed = to_bytes(governed.into_body(), 64 * 1024)
        .await
        .expect("body");
    let ungoverned = to_bytes(ungoverned.into_body(), 64 * 1024)
        .await
        .expect("body");
    assert_eq!(
        String::from_utf8(governed.to_vec()).expect("utf8"),
        String::from_utf8(ungoverned.to_vec()).expect("utf8"),
        "governed and ungoverned not-found must be one response"
    );
}

/// The OpenAI body-model route was already correct (`resolve_model_and_bundle`
/// runs before `resolve_generation_route`); this pins that the shared
/// `unknown_model_response` refactor kept it that way, on the same deployment
/// that exercises the native path above.
#[tokio::test]
async fn openai_body_model_keeps_model_not_found_under_a_governed_policy() {
    let (state, policy) = governed_deployment_with_no_compiled_routes().await;
    let chat = proxy_chat(
        State(Arc::clone(&state)),
        json_request(
            "/v1/chat/completions",
            serde_json::json!({
                "model": "Qwen__Qwen3-4B-Instruct-2507",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4
            }),
        ),
    )
    .await;
    assert_eq!(chat.status(), StatusCode::NOT_FOUND);
    let body = to_bytes(chat.into_body(), 64 * 1024).await.expect("body");
    let body: serde_json::Value = serde_json::from_slice(&body).expect("error JSON");
    assert_eq!(
        openai_error(&body, "/v1/chat/completions"),
        (
            "model_not_found".to_string(),
            "model_not_found".to_string(),
            "model".to_string()
        )
    );
    assert!(
        policy.asked().is_empty(),
        "governed lookup ran for an unknown OpenAI body model: {:?}",
        policy.asked()
    );
}

/// A #1841 test policy: reports `visible` per the flag and marks any
/// `org-`-prefixed id as sealed. Lets the native resolve path's sealed branch be
/// exercised (and its ordering behind the visibility gate be locked) without the
/// managed crate.
struct SealedTestPolicy {
    visible: bool,
}
impl crate::server::ModelAccessPolicy for SealedTestPolicy {
    fn visible(&self, _resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        self.visible
    }
    fn sealed_route(
        &self,
        resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<crate::server::SealedRoute> {
        resolved_model
            .starts_with("org-")
            .then(|| crate::server::SealedRoute {
                engine: "sealed".to_string(),
                bundle: "sealed".to_string(),
                pool: "sealed".to_string(),
                machine_profile: "sealed".to_string(),
            })
    }
}

/// A #2542 test policy: refuses one model outright and records every id it
/// was asked about, so a test can prove WHICH string the seam consults —
/// the caller's, or the one the registry resolved.
struct RefusingTestPolicy {
    refuse: &'static str,
    visible: bool,
    asked: Arc<std::sync::Mutex<Vec<String>>>,
}
impl RefusingTestPolicy {
    fn new(refuse: &'static str) -> Self {
        Self {
            refuse,
            visible: true,
            asked: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }
    fn asked(&self) -> Vec<String> {
        self.asked.lock().expect("asked lock").clone()
    }
}
impl crate::server::ModelAccessPolicy for RefusingTestPolicy {
    fn visible(&self, _resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        self.visible
    }
    fn serving_refusal(
        &self,
        resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<Response> {
        self.asked
            .lock()
            .expect("asked lock")
            .push(resolved_model.to_string());
        (resolved_model == self.refuse).then(|| (StatusCode::FORBIDDEN, "refused").into_response())
    }
    /// Seals every `org-` id, exactly like [`SealedTestPolicy`], so ONE
    /// stub can both refuse and seal the same model — the only way to
    /// observe which of the two branches `resolve_routing` reaches first.
    fn sealed_route(
        &self,
        resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<crate::server::SealedRoute> {
        resolved_model
            .starts_with("org-")
            .then(|| crate::server::SealedRoute {
                engine: "sealed".to_string(),
                bundle: "sealed".to_string(),
                pool: "sealed".to_string(),
                machine_profile: "sealed".to_string(),
            })
    }
}

fn state_with_alias(alias: &str, target: &str) -> AppState {
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut state = admission_test_state(pm);
    let mut config = (*state.config).clone();
    config
        .model_aliases
        .insert(alias.to_string(), target.to_string());
    state.config = Arc::new(config);
    state
}

/// A registry holding exactly one real model, in temp dirs the CALLER owns.
///
/// `admission_test_state`'s dirs are dropped with it, so its registry is
/// permanently empty — which silently routes an unknown model to the
/// empty-registry bundle fallback instead of the `has_any_models` 404. The
/// #2542 no-oracle tests compare against that 404, so they need a registry
/// that is populated and stays on disk.
fn populated_registry() -> (Arc<ModelRegistry>, tempfile::TempDir, tempfile::TempDir) {
    let bundles_dir = tempfile::TempDir::new().unwrap();
    let models_dir = tempfile::TempDir::new().unwrap();
    std::fs::write(
        bundles_dir.path().join("default.yaml"),
        "name: default\nadapters:\n  - module\ndefault: true\n",
    )
    .unwrap();
    std::fs::write(
        models_dir.path().join("known.yaml"),
        "sie_id: known/model\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n",
    )
    .unwrap();
    let registry = Arc::new(ModelRegistry::new(
        bundles_dir.path(),
        models_dir.path(),
        true,
    ));
    assert!(registry.has_any_models());
    (registry, bundles_dir, models_dir)
}

fn hiding_policy() -> Arc<RefusingTestPolicy> {
    Arc::new(RefusingTestPolicy {
        refuse: "nothing-is-refused-here",
        visible: false,
        asked: Arc::new(std::sync::Mutex::new(Vec::new())),
    })
}

/// #2542: the seam asks about the model the ALIAS resolves to, not the string
/// the caller sent. An edge gate can only ever see `fast`, so this is the
/// vantage point that makes the refusal authoritative.
#[tokio::test]
async fn resolve_routing_refuses_a_model_the_policy_will_not_serve() {
    let mut state = state_with_alias("fast", "vendor/refused");
    let policy = Arc::new(RefusingTestPolicy::new("vendor/refused"));
    state.model_access_policy =
        Some(Arc::clone(&policy) as Arc<dyn crate::server::ModelAccessPolicy>);
    let result = resolve_routing(
        &state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        "/v1/encode/fast",
        "encode",
        None,
    )
    .await;
    match result {
        Ok(_) => panic!("a refused model must never reach a lane"),
        Err(resp) => assert_eq!(resp.status(), StatusCode::FORBIDDEN),
    }
    assert_eq!(policy.asked(), vec!["vendor/refused".to_string()]);
}

/// The other direction: an alias onto a model the policy serves resolves and
/// routes normally, so the verdict is a decision and not a blanket deny.
#[tokio::test]
async fn resolve_routing_serves_an_alias_the_policy_allows() {
    let mut state = state_with_alias("quick", "vendor/served");
    let policy = Arc::new(RefusingTestPolicy::new("vendor/refused"));
    state.model_access_policy =
        Some(Arc::clone(&policy) as Arc<dyn crate::server::ModelAccessPolicy>);
    let routing = resolve_routing(
        &state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        "/v1/encode/quick",
        "encode",
        None,
    )
    .await
    .expect("an allowed alias must route");
    assert_eq!(routing.model_name, "vendor/served");
    assert_eq!(policy.asked(), vec!["vendor/served".to_string()]);
}

/// Ordering lock (#1841 × #2542): a caller who may not SEE the model is
/// answered the flat 404 and the serving verdict is never consulted, so a
/// refusal shape can never become a cross-org existence oracle.
#[tokio::test]
async fn resolve_routing_runs_the_visibility_gate_before_the_serving_refusal() {
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut state = admission_test_state(pm);
    let mut policy = RefusingTestPolicy::new("org-7/support-embedder");
    policy.visible = false;
    let policy = Arc::new(policy);
    state.model_access_policy =
        Some(Arc::clone(&policy) as Arc<dyn crate::server::ModelAccessPolicy>);
    let result = resolve_routing(
        &state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        "/v1/encode/org-7/support-embedder",
        "encode",
        None,
    )
    .await;
    match result {
        Ok(_) => panic!("a hidden model must 404"),
        Err(resp) => assert_eq!(resp.status(), StatusCode::NOT_FOUND),
    }
    assert!(
        policy.asked().is_empty(),
        "the serving verdict must not run for a model the caller cannot see"
    );
}

/// The OTHER half of that ordering (#2542): the refusal runs BEFORE the
/// sealed branch, so a refused model cannot reach a lane.
///
/// The sealed branch returns `Ok(RoutingResult)` — a dispatch — so a
/// reorder would not merely change a status code, it would serve a model
/// the deployment refuses. One policy that both refuses and seals the same
/// `org-N/` id is the only way to observe which branch wins; separate
/// stubs, each exercising its own branch, would pass either way.
#[tokio::test]
async fn resolve_routing_refuses_before_it_seals() {
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut state = admission_test_state(pm);
    let policy = Arc::new(RefusingTestPolicy::new("org-7/support-embedder"));
    state.model_access_policy =
        Some(Arc::clone(&policy) as Arc<dyn crate::server::ModelAccessPolicy>);
    let result = resolve_routing(
        &state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        "/v1/encode/org-7/support-embedder",
        "encode",
        None,
    )
    .await;
    match result {
        Ok(routing) => panic!("a refused model reached the {} lane", routing.engine),
        Err(resp) => assert_eq!(resp.status(), StatusCode::FORBIDDEN),
    }

    // The control: the SAME policy still seals an org id it does not
    // refuse, so the assertion above is about ordering and not about the
    // sealed branch having been disabled.
    let sealed = resolve_routing(
        &state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        "/v1/encode/org-7/other-embedder",
        "encode",
        None,
    )
    .await
    .expect("an unrefused org model still seals");
    assert_eq!(sealed.engine, "sealed");
}

/// #2542 no-oracle rendering, native surface. An operator alias whose target
/// sits in another org's namespace must not be readable out of the 404 body,
/// and the refusal must be **byte-identical** to the one an absent model
/// gets — otherwise the wording alone tells a tenant that something is there
/// and hidden. Both halves are asserted, because fixing only the id would
/// leave the message template as the oracle.
#[tokio::test]
async fn resolve_routing_cross_org_404_reveals_nothing_the_caller_did_not_send() {
    let (registry, _bundles, _models) = populated_registry();

    let mut hidden_state = state_with_alias("support", "org-42/support-gen");
    hidden_state.model_registry = Arc::clone(&registry);
    hidden_state.model_access_policy =
        Some(hiding_policy() as Arc<dyn crate::server::ModelAccessPolicy>);
    let hidden = match resolve_routing(
        &hidden_state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        "/v1/encode/support",
        "encode",
        None,
    )
    .await
    {
        Ok(_) => panic!("a hidden model must 404"),
        Err(resp) => *resp,
    };
    assert_eq!(hidden.status(), StatusCode::NOT_FOUND);
    let hidden_body = to_bytes(hidden.into_body(), 64 * 1024).await.expect("body");
    let hidden_body = String::from_utf8(hidden_body.to_vec()).expect("utf8");
    assert!(
        !hidden_body.contains("org-42"),
        "the alias target must not appear in the 404 body: {hidden_body}"
    );
    assert!(hidden_body.contains("support"), "{hidden_body}");

    // The SAME request with no policy installed, against the same populated
    // registry: `support` resolves to a model that simply is not there. The
    // two responses must be one response — otherwise the wording alone tells
    // the caller that something exists and is hidden from them.
    let mut absent_state = state_with_alias("support", "org-42/support-gen");
    absent_state.model_registry = registry;
    absent_state.model_access_policy = None;
    let absent = match resolve_routing(
        &absent_state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        "/v1/encode/support",
        "encode",
        None,
    )
    .await
    {
        Ok(_) => panic!("an absent model must 404 against a populated registry"),
        Err(resp) => *resp,
    };
    assert_eq!(absent.status(), StatusCode::NOT_FOUND);
    let absent_body = to_bytes(absent.into_body(), 64 * 1024).await.expect("body");
    assert_eq!(
        hidden_body,
        String::from_utf8(absent_body.to_vec()).expect("utf8"),
        "hidden and absent must be one response"
    );
}

/// A registry holding exactly `ids`, in temp dirs the CALLER owns (see
/// [`populated_registry`] for why the dirs must outlive the registry).
fn registry_with_models(
    ids: &[&str],
) -> (Arc<ModelRegistry>, tempfile::TempDir, tempfile::TempDir) {
    let bundles_dir = tempfile::TempDir::new().unwrap();
    let models_dir = tempfile::TempDir::new().unwrap();
    std::fs::write(
        bundles_dir.path().join("default.yaml"),
        "name: default\nadapters:\n  - module\ndefault: true\n",
    )
    .unwrap();
    for (index, id) in ids.iter().enumerate() {
        std::fs::write(
            models_dir.path().join(format!("model-{index}.yaml")),
            format!(
                "sie_id: {id}\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n"
            ),
        )
        .unwrap();
    }
    let registry = Arc::new(ModelRegistry::new(
        bundles_dir.path(),
        models_dir.path(),
        true,
    ));
    for id in ids {
        assert!(registry.model_exists(id), "{id} must be registered");
    }
    (registry, bundles_dir, models_dir)
}

/// Hides every id under one organization prefix and shows the rest: one
/// caller's view of a deployment that also holds another tenant's models.
struct HidesOrganization(&'static str);
impl crate::server::ModelAccessPolicy for HidesOrganization {
    fn visible(&self, resolved_model: &str, _ext: &axum::http::Extensions) -> bool {
        !resolved_model.starts_with(self.0)
    }
}

fn state_with_registry_hiding_org_42(registry: Arc<ModelRegistry>) -> AppState {
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut state = admission_test_state(pm);
    state.model_registry = registry;
    state.model_access_policy =
        Some(Arc::new(HidesOrganization("org-42/")) as Arc<dyn crate::server::ModelAccessPolicy>);
    state
}

async fn native_encode_not_found_body(state: &AppState, model: &str) -> String {
    let response = match resolve_routing(
        state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        &format!("/v1/encode/{model}"),
        "encode",
        None,
    )
    .await
    {
        Ok(_) => panic!("{model} must 404"),
        Err(response) => *response,
    };
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("body");
    String::from_utf8(body.to_vec()).expect("utf8")
}

async fn openai_not_found_body(state: &AppState, model: &str) -> String {
    let response = match resolve_model_and_bundle(state, model, &axum::http::Extensions::new()) {
        Ok(_) => panic!("{model} must 404"),
        Err(response) => response,
    };
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("body");
    String::from_utf8(body.to_vec()).expect("utf8")
}

/// The "Did you mean" hint keeps the no-oracle property. The same caller
/// sends the same strings to a deployment that holds another tenant's model
/// and to one that does not; every body must match on the native and the
/// OpenAI routes, and the hidden id must never be the hint.
///
/// The strings cover both arms that build this 404. One under the hidden
/// organization is stopped by the visibility gate. One without it reaches
/// the unknown-model arm, where only the candidate filter keeps the hidden
/// id out, so that arm needs a string one edit from the hidden model's name.
#[tokio::test]
async fn not_found_hint_is_the_same_whether_a_hidden_model_exists_or_not() {
    const VISIBLE: &str = "vendor/embedder-large";
    const HIDDEN: &str = "org-42/embedder-large-tuned";
    let (with_hidden, _b1, _m1) = registry_with_models(&[VISIBLE, HIDDEN]);
    let (without_hidden, _b2, _m2) = registry_with_models(&[VISIBLE]);
    let holds_hidden = state_with_registry_hiding_org_42(with_hidden);
    let lacks_hidden = state_with_registry_hiding_org_42(without_hidden);

    for requested in [
        // Visibility gate: the hidden id itself, and near misses under the
        // hidden organization.
        HIDDEN,
        "org-42/embedder-large-tune",
        "org-42/embedder-large",
        // Unknown-model arm: no organization, or a visible one, so the
        // gate lets the string through. Each is one edit from the hidden
        // model's name and not close to any visible id.
        "embedder-large-tune",
        "vendor/embedder-large-tune",
        "acme/embedder-large-tuned",
    ] {
        let native = (
            native_encode_not_found_body(&holds_hidden, requested).await,
            native_encode_not_found_body(&lacks_hidden, requested).await,
        );
        let openai = (
            openai_not_found_body(&holds_hidden, requested).await,
            openai_not_found_body(&lacks_hidden, requested).await,
        );
        for (route, (hidden_exists, hidden_absent)) in [("native", native), ("openai", openai)] {
            assert_eq!(
                hidden_exists, hidden_absent,
                "{route}: '{requested}' must get one response whether or not the hidden model exists"
            );
            if requested != HIDDEN {
                assert!(
                    !hidden_exists.contains(HIDDEN),
                    "{route}: the hidden id must never be suggested: {hidden_exists}"
                );
            }
        }
    }

    let hinted = native_encode_not_found_body(&holds_hidden, "org-42/embedder-large").await;
    assert!(
        hinted.contains("Did you mean 'vendor/embedder-large'?"),
        "a visible id close to the request is suggested: {hinted}"
    );
    let unhinted = native_encode_not_found_body(&holds_hidden, HIDDEN).await;
    assert!(
        !unhinted.contains("Did you mean"),
        "nothing visible is close to the hidden id: {unhinted}"
    );
}

/// The native routes and the OpenAI body routes render the hint through one
/// function, so the same input reads the same on both.
#[tokio::test]
async fn not_found_hint_reads_the_same_on_native_and_openai_routes() {
    let (registry, _bundles, _models) = registry_with_models(&["vendor/embedder-large"]);
    let state = state_with_registry_hiding_org_42(registry);
    let expected = "Model 'embedder-large' not found. Did you mean 'vendor/embedder-large'?";

    let native = native_encode_not_found_body(&state, "embedder-large").await;
    let native: serde_json::Value = serde_json::from_str(&native).expect("error JSON");
    assert_eq!(native["detail"]["message"], expected);

    let openai =
        match resolve_model_and_bundle(&state, "embedder-large", &axum::http::Extensions::new()) {
            Ok(_) => panic!("an unknown model must 404"),
            Err(response) => response,
        };
    assert_eq!(openai.status(), StatusCode::NOT_FOUND);
    let openai = to_bytes(openai.into_body(), 64 * 1024).await.expect("body");
    let openai: serde_json::Value = serde_json::from_slice(&openai).expect("error JSON");
    assert_eq!(openai["error"]["message"], expected);
    assert_eq!(openai["error"]["code"], "model_not_found");
    assert_eq!(
        native["detail"]["suggestions"],
        json!(["vendor/embedder-large"])
    );
    assert_eq!(
        openai["error"]["suggestions"],
        json!(["vendor/embedder-large"])
    );
}

/// The "Did you mean" ids are also a `suggestions` list, closest first, in
/// both envelopes and in the same order as the message; the message is
/// unchanged. No suggestion, or a retired note, means no field at all.
#[tokio::test]
async fn not_found_suggestions_are_a_list_beside_the_message() {
    const HIDDEN: &str = "org-42/embedder-large-tuned";
    let (registry, _bundles, _models) = registry_with_models(&[
        "vendor/embedder-large",
        "vendor/embedder-small",
        "other/unrelated-reranker",
        HIDDEN,
    ]);
    let state = state_with_registry_hiding_org_42(registry);

    let (native, openai) = not_found_bodies(&state, "vendor/embedder").await;
    let native: serde_json::Value = serde_json::from_str(&native).expect("error JSON");
    let openai: serde_json::Value = serde_json::from_str(&openai).expect("error JSON");
    let suggestions = &native["detail"]["suggestions"];
    assert_eq!(suggestions, &openai["error"]["suggestions"]);
    let ids: Vec<&str> = suggestions
        .as_array()
        .expect("suggestions is a list")
        .iter()
        .map(|id| id.as_str().expect("each suggestion is a string"))
        .collect();
    assert_eq!(ids, ["vendor/embedder-large", "vendor/embedder-small"]);
    let message = native["detail"]["message"].as_str().expect("message");
    assert_eq!(
        message,
        "Model 'vendor/embedder' not found. Did you mean one of: \
             'vendor/embedder-large', 'vendor/embedder-small'?"
    );
    for id in &ids {
        assert!(message.contains(&format!("'{id}'")), "{message} / {id}");
    }
    assert_eq!(native["detail"]["code"], "MODEL_NOT_FOUND");
    assert_eq!(openai["error"]["param"], "model");

    // One edit from the hidden id only: no suggestion and no field.
    let (native, openai) = not_found_bodies(&state, "embedder-large-tune").await;
    let native: serde_json::Value = serde_json::from_str(&native).expect("error JSON");
    let openai: serde_json::Value = serde_json::from_str(&openai).expect("error JSON");
    assert_eq!(
        native["detail"]["message"],
        "Model 'embedder-large-tune' not found"
    );
    assert!(native["detail"].get("suggestions").is_none(), "{native}");
    assert!(openai["error"].get("suggestions").is_none(), "{openai}");

    // A retired note names its replacement in the message only.
    let retired = with_retired_models(
        state_with_registry_hiding_org_42(Arc::clone(&state.model_registry)),
        &[("vendor/embedder", "vendor/embedder-large")],
    );
    let (native, openai) = not_found_bodies(&retired, "vendor/embedder").await;
    let native: serde_json::Value = serde_json::from_str(&native).expect("error JSON");
    let openai: serde_json::Value = serde_json::from_str(&openai).expect("error JSON");
    assert!(native["detail"].get("suggestions").is_none(), "{native}");
    assert!(openai["error"].get("suggestions").is_none(), "{openai}");
}

/// Native generate answers in the OpenAI envelope; its unknown-model 404
/// carries the same `suggestions` list.
#[tokio::test]
async fn native_generate_not_found_carries_suggestions() {
    let (registry, _bundles, _models) = registry_with_models(&["vendor/embedder-large"]);
    let state = state_with_registry_hiding_org_42(registry);
    let response = match resolve_routing(
        &state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        "/v1/generate/vendor/embedder-lrge",
        "generate",
        None,
    )
    .await
    {
        Ok(_) => panic!("an unknown model must 404"),
        Err(response) => *response,
    };
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("body");
    let body: serde_json::Value = serde_json::from_slice(&body).expect("error JSON");
    assert_eq!(
        body["error"]["message"],
        "Model 'vendor/embedder-lrge' not found. Did you mean 'vendor/embedder-large'?"
    );
    assert_eq!(
        body["error"]["suggestions"],
        json!(["vendor/embedder-large"])
    );
}

/// `state` with `retired` as the operator's retired-model map.
fn with_retired_models(mut state: AppState, retired: &[(&str, &str)]) -> AppState {
    let mut config = (*state.config).clone();
    config.retired_models = crate::config::build_retired_models(
        retired
            .iter()
            .map(|(id, replacement)| (id.to_string(), replacement.to_string()))
            .collect(),
    );
    state.config = Arc::new(config);
    state
}

/// `state` with `aliases` added to the configured job/friendly aliases.
fn with_model_aliases(mut state: AppState, aliases: &[(&str, &str)]) -> AppState {
    let mut config = (*state.config).clone();
    for (alias, target) in aliases {
        config
            .model_aliases
            .insert(alias.to_ascii_lowercase(), target.to_string());
    }
    state.config = Arc::new(config);
    state
}

#[test]
fn names_model_alias_matches_like_the_alias_resolution() {
    let aliases: std::collections::HashMap<String, String> = [
        ("old-name".to_string(), "vendor/x".to_string()),
        ("org/job".to_string(), "vendor/y".to_string()),
    ]
    .into_iter()
    .collect();
    for spec in [
        "old-name",
        "OLD-NAME",
        "old-name:fast",
        "fp8:/old-name",
        "org__job",
        "Org__Job:fast",
    ] {
        assert!(names_model_alias(&aliases, spec), "{spec}");
    }
    for spec in ["old-name-2", "old", "vendor/x", "old-name:"] {
        assert!(!names_model_alias(&aliases, spec), "{spec}");
    }
}

/// A string that is both an alias and a retired id: the alias wins, so
/// when the alias target answers not found (hidden or absent) the body is
/// the plain not-found body, with no retired note and no alias target.
#[tokio::test]
async fn an_alias_named_like_a_retired_id_gets_no_retired_note() {
    const VISIBLE: &str = "vendor/embedder-large";
    const HIDDEN: &str = "org-42/embedder-next";
    let (registry, _bundles, _models) = registry_with_models(&[VISIBLE, HIDDEN]);
    for target in [HIDDEN, "vendor/embedder-gone"] {
        let aliased = || {
            with_model_aliases(
                state_with_registry_hiding_org_42(Arc::clone(&registry)),
                &[("old-name", target)],
            )
        };
        let plain = not_found_bodies(&aliased(), "old-name").await;
        let with_entry = with_retired_models(aliased(), &[("old-name", VISIBLE)]);
        let got = not_found_bodies(&with_entry, "old-name").await;
        assert_eq!(got, plain, "alias target '{target}'");
        assert!(!got.0.contains("retired") && !got.1.contains("retired"));
        assert!(!got.0.contains(target) && !got.1.contains(target));
    }
}

/// Native and OpenAI 404 bodies for `requested`.
async fn not_found_bodies(state: &AppState, requested: &str) -> (String, String) {
    (
        native_encode_not_found_body(state, requested).await,
        openai_not_found_body(state, requested).await,
    )
}

/// A retired entry the caller may not fully see leaves the 404 exactly as
/// it is without the entry: a hidden replacement, a hidden retired id, or a
/// replacement the registry does not hold.
#[tokio::test]
async fn a_retired_note_needs_both_ids_visible_and_the_replacement_registered() {
    const VISIBLE: &str = "vendor/embedder-large";
    const HIDDEN: &str = "org-42/embedder-next";
    let (registry, _bundles, _models) = registry_with_models(&[VISIBLE, HIDDEN]);
    let plain = state_with_registry_hiding_org_42(Arc::clone(&registry));

    for (requested, retired, replacement) in [
        // The replacement is hidden from this caller.
        ("vendor/embedder-old", "vendor/embedder-old", HIDDEN),
        // The retired id is hidden from this caller.
        ("org-42/embedder-old", "org-42/embedder-old", VISIBLE),
        // Declared with a capital letter the case-sensitive policy does
        // not hide; the lower-cased form is hidden, so no note.
        ("org-42/embedder-old", "Org-42/embedder-old", VISIBLE),
        // The replacement is not in the registry.
        (
            "vendor/embedder-old",
            "vendor/embedder-old",
            "vendor/embedder-gone",
        ),
    ] {
        let with_entry = with_retired_models(
            state_with_registry_hiding_org_42(Arc::clone(&registry)),
            &[(retired, replacement)],
        );
        let expected = not_found_bodies(&plain, requested).await;
        let got = not_found_bodies(&with_entry, requested).await;
        assert_eq!(got, expected, "'{requested}' -> '{replacement}'");
        assert!(!got.0.contains("retired"), "{}", got.0);
        assert!(!got.0.contains(HIDDEN) && !got.1.contains(HIDDEN));
    }
}

/// A retired id whose replacement the caller may list reads the same on a
/// native route and an OpenAI route, and replaces the "Did you mean" ids.
#[tokio::test]
async fn a_retired_note_reads_the_same_on_native_and_openai_routes() {
    let (registry, _bundles, _models) = registry_with_models(&["vendor/embedder-large"]);
    let state = with_retired_models(
        state_with_registry_hiding_org_42(registry),
        &[("vendor/embedder-larg", "vendor/embedder-large")],
    );
    let expected = "Model 'vendor/embedder-larg' was retired. Use 'vendor/embedder-large'.";

    let (native, openai) = not_found_bodies(&state, "vendor/embedder-larg").await;
    let native: serde_json::Value = serde_json::from_str(&native).expect("error JSON");
    assert_eq!(native["detail"]["message"], expected);
    assert_eq!(native["detail"]["code"], "MODEL_NOT_FOUND");
    let openai: serde_json::Value = serde_json::from_str(&openai).expect("error JSON");
    assert_eq!(openai["error"]["message"], expected);
    assert_eq!(openai["error"]["code"], "model_not_found");
    assert_eq!(openai["error"]["param"], "model");
}

/// The no-oracle property with a retired map in place: the same request
/// string gets one body whether or not a hidden model with that id, or
/// with the id of its replacement, exists.
#[tokio::test]
async fn retired_note_is_the_same_whether_a_hidden_model_exists_or_not() {
    const VISIBLE: &str = "vendor/embedder-large";
    const HIDDEN: &str = "org-42/embedder-large-tuned";
    let retired = [
        (HIDDEN, VISIBLE),
        ("vendor/embedder-old", HIDDEN),
        ("vendor/embedder-older", VISIBLE),
    ];
    let (with_hidden, _b1, _m1) = registry_with_models(&[VISIBLE, HIDDEN]);
    let (without_hidden, _b2, _m2) = registry_with_models(&[VISIBLE]);
    let holds_hidden =
        with_retired_models(state_with_registry_hiding_org_42(with_hidden), &retired);
    let lacks_hidden =
        with_retired_models(state_with_registry_hiding_org_42(without_hidden), &retired);

    for requested in [
        HIDDEN,
        "org-42/embedder-large",
        "vendor/embedder-old",
        "Vendor__Embedder-Old",
        "vendor/embedder-older",
        "embedder-large-tune",
    ] {
        let held = not_found_bodies(&holds_hidden, requested).await;
        let lacked = not_found_bodies(&lacks_hidden, requested).await;
        assert_eq!(
            held, lacked,
            "'{requested}' must get one response whether or not the hidden model exists"
        );
        if requested != HIDDEN {
            assert!(!held.0.contains(HIDDEN) && !held.1.contains(HIDDEN));
        }
    }

    let (noted, _) = not_found_bodies(&holds_hidden, "vendor/embedder-older").await;
    assert!(
        noted.contains("was retired. Use 'vendor/embedder-large'."),
        "a visible replacement is named: {noted}"
    );
}

/// The same rule on the OpenAI body seam, and the same
/// hidden-vs-absent equality — this time against a REAL populated registry,
/// so the comparison is with the live `has_any_models` 404 rather than a
/// fallback branch.
#[tokio::test]
async fn resolve_model_and_bundle_cross_org_404_is_the_absent_model_404() {
    // A populated registry so the unknown-model arm (not the empty-registry
    // fallback) is what an absent model reaches.
    let (registry, _bundles, _models) = populated_registry();

    let mut state = state_with_alias("support", "org-42/support-gen");
    state.model_registry = Arc::clone(&registry);
    state.model_access_policy = Some(hiding_policy() as Arc<dyn crate::server::ModelAccessPolicy>);
    let hidden = resolve_model_and_bundle(&state, "support", &axum::http::Extensions::new())
        .expect_err("a hidden model must 404");
    assert_eq!(hidden.status(), StatusCode::NOT_FOUND);

    let mut open = state_with_alias("support", "org-42/support-gen");
    open.model_registry = registry;
    open.model_access_policy = None;
    let absent = resolve_model_and_bundle(&open, "support", &axum::http::Extensions::new())
        .expect_err("an unresolvable model must 404");
    assert_eq!(absent.status(), StatusCode::NOT_FOUND);

    let hidden = to_bytes(hidden.into_body(), 64 * 1024).await.expect("body");
    let absent = to_bytes(absent.into_body(), 64 * 1024).await.expect("body");
    let hidden = String::from_utf8(hidden.to_vec()).expect("utf8");
    assert!(
        !hidden.contains("org-42"),
        "the alias target must not appear in the 404 body: {hidden}"
    );
    assert_eq!(
        hidden,
        String::from_utf8(absent.to_vec()).expect("utf8"),
        "hidden and absent must be one response"
    );
}

/// The OpenAI body-model seam carries the same verdict on the same resolved
/// id — one hook, both routing entry points, no per-surface copy.
#[test]
fn resolve_model_and_bundle_refuses_a_model_the_policy_will_not_serve() {
    let mut state = state_with_alias("fast", "vendor/refused");
    let policy = Arc::new(RefusingTestPolicy::new("vendor/refused"));
    state.model_access_policy =
        Some(Arc::clone(&policy) as Arc<dyn crate::server::ModelAccessPolicy>);
    let err = resolve_model_and_bundle(&state, "fast", &axum::http::Extensions::new())
        .expect_err("a refused model must never resolve to a bundle");
    assert_eq!(err.status(), StatusCode::FORBIDDEN);
    assert_eq!(policy.asked(), vec!["vendor/refused".to_string()]);

    let (model, _bundle) =
        resolve_model_and_bundle(&state, "vendor/served", &axum::http::Extensions::new())
            .expect("an allowed model still resolves");
    assert_eq!(model.model, "vendor/served");
}

#[tokio::test]
async fn resolve_routing_sends_owned_custom_model_to_the_sealed_lane() {
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut state = admission_test_state(pm);
    state.model_access_policy = Some(Arc::new(SealedTestPolicy { visible: true }));
    let routing = resolve_routing(
        &state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        "/v1/encode/org-7/support-embedder",
        "encode",
        None,
    )
    .await
    .expect("a visible sealed model must route, not error");
    // Bundle-less sealed dispatch: `engine` is the sealed marker and the lane
    // tuple is synthetic. bundle/profile resolution was SKIPPED — the model is
    // not in the registry, so the normal path would have returned MODEL_NOT_FOUND.
    assert_eq!(routing.engine, "sealed");
    assert_eq!(routing.bundle, "sealed");
    assert_eq!(routing.pool_name, "sealed");
    assert_eq!(routing.gpu, "sealed");
    assert_eq!(routing.model_name, "org-7/support-embedder");
}

#[tokio::test]
async fn resolve_routing_runs_visibility_gate_before_the_sealed_branch() {
    // Ordering lock: a non-visible caller is 404'd BEFORE the sealed branch, so a
    // cross-org / anonymous caller can never coerce engine="sealed".
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut state = admission_test_state(pm);
    state.model_access_policy = Some(Arc::new(SealedTestPolicy { visible: false }));
    let result = resolve_routing(
        &state,
        &HeaderMap::new(),
        &axum::http::Extensions::new(),
        "/v1/encode/org-7/support-embedder",
        "encode",
        None,
    )
    .await;
    match result {
        Ok(_) => panic!("a hidden model must 404, never reach the sealed branch"),
        Err(resp) => assert_eq!(resp.status(), StatusCode::NOT_FOUND),
    }
}

#[tokio::test]
async fn test_capped_lane_admission_zero_cap_returns_pool_unavailable() {
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4".to_string(), 0);
    let mut caps = std::collections::HashMap::new();
    caps.insert("l4".to_string(), 0);
    pm.create_pool_with_caps("tenant", gpus, caps, None, None, 0, vec![])
        .await
        .unwrap();
    let state = admission_test_state(Arc::clone(&pm));

    let resp = capped_lane_admission_response(
        &state,
        "tenant",
        DEFAULT_POOL_NAME,
        "l4",
        "default",
        "BAAI/bge-m3",
        "BAAI/bge-m3",
        ProvisioningSurface::Native,
        RouteKind::Native,
    )
    .await
    .expect("zero-cap lane should fail fast");
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["detail"]["code"], err_code::POOL_CAPACITY_UNAVAILABLE);
}

#[tokio::test]
async fn test_capped_lane_admission_zero_cap_openai_uses_openai_envelope() {
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4".to_string(), 0);
    let mut caps = std::collections::HashMap::new();
    caps.insert("l4".to_string(), 0);
    pm.create_pool_with_caps("tenant", gpus, caps, None, None, 0, vec![])
        .await
        .unwrap();
    let state = admission_test_state(Arc::clone(&pm));

    let resp = capped_lane_admission_response(
        &state,
        "tenant",
        DEFAULT_POOL_NAME,
        "l4",
        "default",
        "BAAI/bge-m3",
        "BAAI/bge-m3",
        ProvisioningSurface::OpenAiCompat,
        RouteKind::Compatibility,
    )
    .await
    .expect("zero-cap lane should fail fast");
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        err_code::POOL_CAPACITY_UNAVAILABLE
    );

    let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(value.get("detail").is_none());
    assert_eq!(value["error"]["type"], oai_type::SERVER_ERROR);
    assert_eq!(value["error"]["code"], oai_code::TRANSPORT_FAILURE);
}

#[tokio::test]
async fn test_capped_lane_admission_zero_assigned_returns_provisioning() {
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4".to_string(), 0);
    let mut caps = std::collections::HashMap::new();
    caps.insert("l4".to_string(), 1);
    pm.create_pool_with_caps("tenant", gpus, caps, None, None, 0, vec![])
        .await
        .unwrap();
    let state = admission_test_state(Arc::clone(&pm));
    let demand_pool = "test-zero-assigned-native";
    let bundle = "test-zero-assigned-native-bundle";

    let resp = capped_lane_admission_response(
        &state,
        "tenant",
        demand_pool,
        "l4",
        bundle,
        "BAAI/bge-m3",
        "BAAI/bge-m3",
        ProvisioningSurface::Native,
        RouteKind::Native,
    )
    .await
    .expect("capped lane with no admitted workers should provision");
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        resp.headers().get("retry-after").unwrap(),
        PROVISIONING_RETRY_AFTER
    );
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        err_code::PROVISIONING
    );
    let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["error"]["code"], err_code::PROVISIONING);
    assert_eq!(
        value["error"]["message"],
        "Capacity for model 'BAAI/bge-m3' is starting. Retry after the number of seconds in Retry-After."
    );
    assert!(value.get("status").is_none());

    let lane = state
        .demand_tracker
        .resolve_lane(demand_pool, "l4", bundle)
        .unwrap();
    assert!(state.demand_tracker.active_lanes().contains(&lane));
    state.demand_tracker.clear(&lane);
    assert!(!state.demand_tracker.active_lanes().contains(&lane));
}

#[tokio::test]
async fn test_capped_lane_admission_zero_assigned_openai_returns_retryable_503() {
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4".to_string(), 0);
    let mut caps = std::collections::HashMap::new();
    caps.insert("l4".to_string(), 1);
    pm.create_pool_with_caps("tenant", gpus, caps, None, None, 0, vec![])
        .await
        .unwrap();
    let state = admission_test_state(Arc::clone(&pm));
    let demand_pool = "test-zero-assigned-openai";
    let bundle = "test-zero-assigned-openai-bundle";

    let resp = capped_lane_admission_response(
        &state,
        "tenant",
        demand_pool,
        "l4",
        bundle,
        "BAAI/bge-m3",
        "BAAI/bge-m3",
        ProvisioningSurface::OpenAiCompat,
        RouteKind::Compatibility,
    )
    .await
    .expect("OpenAI-compatible capped lane should provision");
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        resp.headers().get("retry-after").unwrap(),
        PROVISIONING_RETRY_AFTER
    );
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        err_code::PROVISIONING
    );

    let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(value.get("detail").is_none());
    assert_eq!(value["error"]["type"], oai_type::SERVER_ERROR);
    assert_eq!(value["error"]["code"], oai_code::PROVISIONING);
    assert_eq!(
        value["error"]["message"],
        "Capacity for model 'BAAI/bge-m3' is starting. Retry after the number of seconds in Retry-After."
    );
    let lane = state
        .demand_tracker
        .resolve_lane(demand_pool, "l4", bundle)
        .unwrap();
    state.demand_tracker.clear(&lane);
}

#[tokio::test]
async fn test_capped_lane_admission_estimates_its_demand_lane_for_the_route() {
    use crate::handlers::test_support::RecordingDispatcher;

    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    pm.create_pool_with_caps(
        "tenant",
        std::collections::HashMap::from([("l4".to_string(), 0)]),
        std::collections::HashMap::from([("l4".to_string(), 1)]),
        None,
        None,
        0,
        vec![],
    )
    .await
    .unwrap();
    let mut state = admission_test_state(Arc::clone(&pm));
    let dispatcher = Arc::new(RecordingDispatcher::default());
    state.work_publisher = Some(dispatcher.clone());
    let demand_pool = "test-zero-assigned-native";
    let bundle = "test-zero-assigned-native-bundle";
    dispatcher.estimate_provisioning(("tenant", "l4", bundle), Duration::from_secs(280));

    for (estimate, native, compatibility) in [
        (Duration::from_secs(95), "95", "60"),
        (Duration::from_secs(40), "40", "40"),
    ] {
        dispatcher.estimate_provisioning((demand_pool, "l4", bundle), estimate);
        for (route, surface, retry_after) in [
            (RouteKind::Native, ProvisioningSurface::Native, native),
            (
                RouteKind::Compatibility,
                ProvisioningSurface::OpenAiCompat,
                compatibility,
            ),
        ] {
            let case = format!("{route:?} {estimate:?}");
            let resp = capped_lane_admission_response(
                &state,
                "tenant",
                demand_pool,
                "l4",
                bundle,
                "speech",
                "acme/extract:remote",
                surface,
                route,
            )
            .await
            .expect("a capped lane without an admitted worker provisions");
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "{case}");
            assert_eq!(resp.headers()["retry-after"], retry_after, "{case}");
            let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
            let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                value["error"]["message"],
                "Capacity for model 'speech' is starting. Retry after the number of seconds in Retry-After.",
                "{case}"
            );
        }
    }
    let lane = state
        .demand_tracker
        .resolve_lane(demand_pool, "l4", bundle)
        .unwrap();
    state.demand_tracker.clear(&lane);
}

/// A gateway whose logical pool `tenant` caps the local lane's machine
/// profile at one worker and admits the `assigned` workers, while a healthy
/// worker of the default pool serves the local lane. The transport
/// estimates the local lane `local`, and the same lane of `tenant` 280
/// seconds. `vectors` and `assistant` are aliases of its two models.
async fn capped_tenant_gateway(assigned: &[&str], local: Duration) -> TestGateway {
    let mut gateway = TestGateway::new(&[
        crate::handlers::test_support::LOCAL_ENCODE_MODEL,
        HYBRID_GENERATE_MODEL,
    ])
    .await;
    gateway.add_model_alias("vectors", "acme/local");
    gateway.add_model_alias("assistant", "acme/chat");
    gateway
        .add_worker("local-1", LOCAL_LANE, &["acme/local", "acme/chat"])
        .await;
    let pools = &gateway.state.pool_manager;
    pools
        .create_pool_with_caps(
            "tenant",
            std::collections::HashMap::from([(LOCAL_LANE.1.to_string(), 0)]),
            std::collections::HashMap::from([(LOCAL_LANE.1.to_string(), 1)]),
            None,
            None,
            0,
            vec![],
        )
        .await
        .unwrap();
    let workers: Vec<_> = assigned
        .iter()
        .map(|name| {
            (
                name.to_string(),
                format!("http://{name}:8080"),
                LOCAL_LANE.1.to_string(),
                LOCAL_LANE.2.to_string(),
                LOCAL_LANE.0.to_string(),
            )
        })
        .collect();
    pools.assign_workers("tenant", &workers).await;
    assert_eq!(
        pools
            .capped_lane_status("tenant", LOCAL_LANE.1, LOCAL_LANE.2)
            .await
            .unwrap()
            .assigned_count,
        assigned.len()
    );
    gateway.dispatcher.estimate_provisioning(LOCAL_LANE, local);
    gateway.dispatcher.estimate_provisioning(
        ("tenant", LOCAL_LANE.1, LOCAL_LANE.2),
        Duration::from_secs(280),
    );
    gateway
}

fn tenant_request(uri: &str, body: serde_json::Value) -> Request {
    let mut request = json_request(uri, body);
    request
        .headers_mut()
        .insert("x-sie-pool", HeaderValue::from_static("tenant"));
    request
}

/// A capped lane that admits no worker answers provisioning with the
/// estimate of the queue pool's lane, bounded by each request's route.
#[tokio::test]
async fn a_capped_lane_without_an_admitted_worker_answers_with_its_lane_estimate() {
    for (local, native, compatibility) in [
        (Duration::from_secs(95), "95", "60"),
        (Duration::from_secs(40), "40", "40"),
    ] {
        let gateway = capped_tenant_gateway(&[], local).await;
        let state = || State(Arc::clone(&gateway.state));
        let responses = [
            (
                "encode",
                "vectors",
                native,
                proxy_request(
                    state(),
                    tenant_request(
                        "/v1/encode/vectors",
                        serde_json::json!({"items": [{"text": "hello"}]}),
                    ),
                    "encode",
                )
                .await,
            ),
            (
                "generate",
                "assistant",
                native,
                proxy_request(
                    state(),
                    tenant_request(
                        "/v1/generate/assistant",
                        serde_json::json!({"prompt": "hello", "max_new_tokens": 4}),
                    ),
                    "generate",
                )
                .await,
            ),
            (
                "embeddings",
                "vectors",
                compatibility,
                proxy_openai_embeddings(
                    state(),
                    tenant_request(
                        "/v1/embeddings",
                        serde_json::json!({"model": "vectors", "input": "hello"}),
                    ),
                )
                .await,
            ),
            (
                "chat",
                "assistant",
                compatibility,
                proxy_chat(
                    state(),
                    tenant_request(
                        "/v1/chat/completions",
                        serde_json::json!({
                            "model": "assistant",
                            "messages": [{"role": "user", "content": "hello"}],
                        }),
                    ),
                )
                .await,
            ),
        ];
        for (case, model, retry_after, response) in responses {
            assert_capped_provisioning(response, &format!("{case} {local:?}"), model, retry_after)
                .await;
        }
        assert!(gateway.dispatcher.dispatched().is_empty());
    }
}

async fn assert_capped_provisioning(
    response: Response,
    case: &str,
    model: &str,
    retry_after: &str,
) {
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE, "{case}");
    assert_eq!(response.headers()["retry-after"], retry_after, "{case}");
    assert_eq!(
        response.headers()["x-sie-error-code"],
        err_code::PROVISIONING,
        "{case}"
    );
    let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        value["error"]["message"],
        format!(
            "Capacity for model '{model}' is starting. Retry after the number of seconds in Retry-After."
        ),
        "{case}"
    );
}

/// A capped lane whose admitted workers are not registered has no worker
/// to publish to, and answers provisioning with the estimate of the queue
/// pool's lane, bounded by each request's route.
#[tokio::test]
async fn a_capped_lane_without_a_registered_admitted_worker_answers_with_its_lane_estimate() {
    for (local, native, compatibility) in [
        (Duration::from_secs(95), "95", "60"),
        (Duration::from_secs(40), "40", "40"),
    ] {
        let gateway = capped_tenant_gateway(&["assigned-elsewhere"], local).await;
        let state = || State(Arc::clone(&gateway.state));
        let responses = [
            (
                "encode",
                native,
                proxy_request(
                    state(),
                    tenant_request(
                        "/v1/encode/vectors",
                        serde_json::json!({"items": [{"text": "hello"}]}),
                    ),
                    "encode",
                )
                .await,
            ),
            (
                "embeddings",
                compatibility,
                proxy_openai_embeddings(
                    state(),
                    tenant_request(
                        "/v1/embeddings",
                        serde_json::json!({"model": "vectors", "input": "hello"}),
                    ),
                )
                .await,
            ),
        ];
        for (case, retry_after, response) in responses {
            assert_capped_provisioning(
                response,
                &format!("{case} {local:?}"),
                "vectors",
                retry_after,
            )
            .await;
        }
        assert!(gateway.dispatcher.dispatched().is_empty());
    }
}

#[tokio::test]
async fn test_record_publish_failure_backpressure_records_demand() {
    // Backpressure (a present-but-saturated worker) must record pending
    // demand so KEDA scales the lane; a generic publish failure must not.
    // See #1568.
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let state = admission_test_state(Arc::clone(&pm));
    let bp_pool = "test-bp-demand-pool";
    let bundle = "test-bp-demand-bundle";
    let lane = state
        .demand_tracker
        .resolve_lane(bp_pool, "l4", bundle)
        .unwrap();

    let retry = record_publish_failure(
        &state,
        &lane,
        "stream publish failed: backpressure (lane saturated)",
    );
    assert_eq!(retry, Some(BACKPRESSURE_RETRY_AFTER));
    assert!(
        state.demand_tracker.active_lanes().contains(&lane),
        "backpressure must record pending demand for KEDA"
    );
    state.demand_tracker.clear(&lane);

    // A full work stream rejects the publish at the broker under
    // `DiscardPolicy::New`; that is backpressure by another name, so it
    // must earn the same Retry-After and KEDA demand signal.
    let retry_full = record_publish_failure(
        &state,
        &lane,
        "failed to publish: maximum messages exceeded",
    );
    assert_eq!(retry_full, Some(BACKPRESSURE_RETRY_AFTER));
    assert!(
        state.demand_tracker.active_lanes().contains(&lane),
        "a stream-full rejection must record pending demand for KEDA"
    );
    state.demand_tracker.clear(&lane);

    let retry_other = record_publish_failure(&state, &lane, "connection reset by peer");
    assert_eq!(retry_other, None);
    assert!(
        state.demand_tracker.active_lanes().is_empty(),
        "a generic publish failure must not record demand"
    );
}

#[tokio::test]
async fn durable_dispatch_clears_only_the_exact_confirmed_lane() {
    let state = admission_test_state(Arc::new(PoolManager::new(vec!["l4".to_string()])));
    let confirmed = state
        .demand_tracker
        .resolve_lane("test-bp-demand-pool", "l4", "test-bp-demand-bundle")
        .unwrap();
    let retained = state
        .demand_tracker
        .resolve_lane(
            "test-zero-assigned-native",
            "l4",
            "test-zero-assigned-native-bundle",
        )
        .unwrap();
    assert!(state.demand_tracker.record(&retained));
    assert!(state.demand_tracker.record(&confirmed));
    let handoff = state
        .demand_tracker
        .begin_dispatch_handoff(&confirmed)
        .unwrap();

    state
        .demand_tracker
        .finish_dispatch_handoff(&confirmed, handoff, true);

    assert_eq!(state.demand_tracker.active_lanes(), vec![retained]);
}

#[tokio::test]
async fn failed_or_unavailable_durability_retains_pending_demand() {
    let state = admission_test_state(Arc::new(PoolManager::new(vec!["l4".to_string()])));
    let lane = state
        .demand_tracker
        .resolve_lane("test-bp-demand-pool", "l4", "test-bp-demand-bundle")
        .unwrap();

    for durability in [
        DispatchDurability::from_result(Err("broker rejected publish".to_string())),
        DispatchDurability::from_result(Err("durability monitor unavailable".to_string())),
    ] {
        let guard = DispatchHandoffGuard::new(Arc::clone(&state.demand_tracker), lane.clone())
            .expect("configured lane handoff");
        guard.finish(durability.wait().await.is_ok());
        assert_eq!(state.demand_tracker.active_lanes(), vec![lane.clone()]);
    }
}

#[tokio::test]
async fn cancelled_durability_task_retains_pending_demand() {
    let state = admission_test_state(Arc::new(PoolManager::new(vec!["l4".to_string()])));
    let lane = state
        .demand_tracker
        .resolve_lane("test-bp-demand-pool", "l4", "test-bp-demand-bundle")
        .unwrap();
    let guard = DispatchHandoffGuard::new(Arc::clone(&state.demand_tracker), lane.clone())
        .expect("configured lane handoff");
    let task = tokio::spawn(async move {
        let _guard = guard;
        std::future::pending::<()>().await;
    });
    tokio::task::yield_now().await;
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    assert_eq!(state.demand_tracker.active_lanes(), vec![lane]);
}

#[tokio::test]
async fn adversarial_unique_profile_headers_cannot_create_keda_demand() {
    let state = Arc::new(admission_test_state(Arc::new(PoolManager::new(vec![
        "l4".to_string()
    ]))));

    for index in 0..2_048 {
        let request = Request::builder()
            .uri("/v1/encode/org/model")
            .header("x-sie-machine-profile", format!("caller-{index}"))
            .body(Body::empty())
            .unwrap();
        let response = proxy_request(State(Arc::clone(&state)), request, "encode").await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["detail"]["code"], err_code::GPU_NOT_CONFIGURED);
    }

    assert!(
        state.demand_tracker.active_lanes().is_empty(),
        "caller-controlled machine-profile headers must never create KEDA lanes"
    );
}

#[tokio::test]
async fn empty_configured_profile_catalog_is_fail_closed_not_allow_all() {
    let mut state = admission_test_state(Arc::new(PoolManager::new(Vec::new())));
    let config = Arc::make_mut(&mut state.config);
    config.configured_gpus.clear();
    config.gpu_profile_map.clear();
    let state = Arc::new(state);
    let request = Request::builder()
        .uri("/v1/encode/org/model")
        .header("x-sie-machine-profile", "caller-selected-gpu")
        .body(Body::empty())
        .unwrap();

    let response = proxy_request(State(Arc::clone(&state)), request, "encode").await;

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["detail"]["code"], err_code::GPU_NOT_CONFIGURED);
    assert!(state.demand_tracker.active_lanes().is_empty());
}

#[tokio::test]
async fn test_batch_publish_target_directs_capped_logical_pool_to_assigned_cold_worker() {
    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4".to_string(), 0);
    let mut caps = std::collections::HashMap::new();
    caps.insert("l4".to_string(), 1);
    pm.create_pool_with_caps("tenant", gpus, caps, None, None, 0, vec![])
        .await
        .unwrap();
    pm.assign_workers(
        "tenant",
        &[(
            "assigned-cold".to_string(),
            "http://assigned-cold:8080".to_string(),
            "l4".to_string(),
            "default".to_string(),
            DEFAULT_POOL_NAME.to_string(),
        )],
    )
    .await;

    let state = admission_test_state(Arc::clone(&pm));
    state
        .registry
        .update_worker(
            "http://assigned-cold:8080",
            crate::types::WorkerStatusMessage {
                supports_execution_authority_v1: false,
                supports_numerical_admission_v1: false,
                supports_numerical_admission_subject_v1: false,
                name: "assigned-cold".to_string(),
                ready: true,
                gpu_count: 1,
                total_gpu_slots: Some(1),
                ready_gpu_slots: Some(1),
                machine_profile: "l4".to_string(),
                pool_name: DEFAULT_POOL_NAME.to_string(),
                bundle: "default".to_string(),
                bundle_config_hash: "h1".to_string(),
                loaded_models: Vec::new(),
                loading_models: Vec::new(),
                models: Vec::new(),
                gpus: Vec::new(),
                queue_depth: None,
                pending_cost: None,
                inflight_batches: None,
                memory_used_bytes: None,
                memory_total_bytes: None,
                saturated: false,
                terminated: false,
                numerical_process_inventory: None,
                unsupported_models: Vec::new(),
            },
        )
        .await;

    let target = batch_publish_target(
        &state,
        DEFAULT_POOL_NAME,
        "tenant",
        "BAAI/bge-m3",
        "l4",
        "default",
        "h1",
    )
    .await
    .expect("assigned capped lane should have a direct target");

    match target {
        publisher::PublishTarget::Worker {
            pool,
            machine_profile,
            bundle,
            model,
            worker_id,
        } => {
            assert_eq!(pool, DEFAULT_POOL_NAME);
            assert_eq!(machine_profile, "l4");
            assert_eq!(bundle, "default");
            assert_eq!(model, "BAAI/bge-m3");
            assert_eq!(worker_id, "assigned-cold");
        }
        publisher::PublishTarget::Pool { .. } | publisher::PublishTarget::VerifiedWorker { .. } => {
            panic!("capped logical batch work must not publish to the shared pool subject")
        }
    }
}

/// A provisioning estimate of `seconds` for one lane on a native route.
fn provisioning_estimate_of(seconds: u64) -> ProvisioningEstimate {
    let dispatcher = Arc::new(crate::handlers::test_support::RecordingDispatcher::default());
    dispatcher.estimate_provisioning(("default", "l4", "default"), Duration::from_secs(seconds));
    ProvisioningEstimate {
        dispatcher: Some(dispatcher),
        targets: vec![lane_wake_target("default", "l4", "default", "acme/m")],
        route: RouteKind::Native,
    }
}

#[tokio::test]
async fn test_openai_provisioning_response_is_retryable_503() {
    let state = admission_test_state(Arc::new(PoolManager::new(vec!["l4".to_string()])));
    let resp = build_provisioning_response_for_surface(
        "acme/m",
        ProvisioningEstimate::new(&state, Vec::new(), RouteKind::Compatibility),
        ProvisioningSurface::OpenAiCompat,
    );
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        resp.headers().get("retry-after").unwrap(),
        PROVISIONING_RETRY_AFTER
    );
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        err_code::PROVISIONING
    );
    assert!(resp.headers().get("x-sie-version").is_some());
    assert!(resp.headers().get("x-sie-server-version").is_some());

    let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(value.get("detail").is_none());
    assert!(value.get("status").is_none());
    assert_eq!(value["error"]["type"], oai_type::SERVER_ERROR);
    assert_eq!(value["error"]["code"], oai_code::PROVISIONING);
    assert_eq!(
        value["error"]["message"],
        "Capacity for model 'acme/m' is starting. Retry after the number of seconds in Retry-After."
    );
}

#[test]
fn test_provisioning_retry_after_estimate_rounds_up_and_is_clamped_per_route() {
    for (estimate, native, compatibility) in [
        (Duration::ZERO, 5, 5),
        (Duration::from_millis(1), 5, 5),
        (Duration::from_secs(5), 5, 5),
        (Duration::from_millis(5_001), 6, 6),
        (Duration::from_millis(59_001), 60, 60),
        (Duration::from_secs(61), 61, 60),
        (Duration::from_secs(240), 240, 60),
        (Duration::from_millis(299_001), 300, 60),
        (Duration::from_secs(300), 300, 60),
        (Duration::from_secs(301), 300, 60),
        (Duration::from_secs(900), 300, 60),
        (Duration::MAX, 300, 60),
    ] {
        assert_eq!(
            bounded_provisioning_retry_after_s(estimate, RouteKind::Native),
            native,
            "{estimate:?}"
        );
        assert_eq!(
            bounded_provisioning_retry_after_s(estimate, RouteKind::Compatibility),
            compatibility,
            "{estimate:?}"
        );
    }
}

#[tokio::test]
async fn test_provisioning_retry_after_takes_the_soonest_lane_value() {
    use crate::handlers::test_support::RecordingDispatcher;

    let pm = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    let mut state = admission_test_state(pm);
    let retry_after = |state: &AppState, profiles: &[&str], route| {
        let lanes = profiles
            .iter()
            .map(|profile| lane_wake_target("default", profile, "default", "acme/m"))
            .collect();
        ProvisioningEstimate::new(state, lanes, route).retry_after()
    };
    let default = HeaderValue::from_static(PROVISIONING_RETRY_AFTER);
    let routes = [RouteKind::Native, RouteKind::Compatibility];

    for route in routes {
        assert_eq!(retry_after(&state, &["l4"], route), default);
    }

    let dispatcher = Arc::new(RecordingDispatcher::default());
    state.work_publisher = Some(dispatcher.clone());
    for route in routes {
        assert_eq!(retry_after(&state, &["l4"], route), default);
        assert_eq!(retry_after(&state, &[], route), default);
    }

    dispatcher.estimate_provisioning(("default", "l4", "default"), Duration::from_secs(280));
    dispatcher.estimate_provisioning(
        ("default", "h100", "default"),
        Duration::from_millis(240_500),
    );
    assert_eq!(retry_after(&state, &["l4"], RouteKind::Native), "280");
    assert_eq!(
        retry_after(&state, &["l4", "h100"], RouteKind::Native),
        "241"
    );
    assert_eq!(retry_after(&state, &["l4"], RouteKind::Compatibility), "60");
    assert_eq!(
        retry_after(&state, &["l4", "h100"], RouteKind::Compatibility),
        "60"
    );
    for route in routes {
        assert_eq!(
            retry_after(&state, &["l4", "h100", "a10g"], route),
            default,
            "a lane without an estimate counts as the default"
        );
        assert_eq!(retry_after(&state, &["a10g"], route), default);
    }

    dispatcher.estimate_provisioning(
        ("default", "a10g", "default"),
        Duration::from_millis(30_200),
    );
    for route in routes {
        assert_eq!(retry_after(&state, &["l4", "h100", "a10g"], route), "31");
    }

    dispatcher.estimate_provisioning(("default", "l4", "default"), Duration::from_secs(7_200));
    assert_eq!(retry_after(&state, &["l4"], RouteKind::Native), "300");
    assert_eq!(retry_after(&state, &["l4"], RouteKind::Compatibility), "60");
}

#[tokio::test]
async fn test_provisioning_response_names_only_the_model() {
    for surface in [
        ProvisioningSurface::Native,
        ProvisioningSurface::OpenAiCompat,
    ] {
        let resp = provisioning_response("acme/m", provisioning_estimate_of(280), surface);
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(resp.headers()["retry-after"], "280");
        assert_eq!(resp.headers()["x-sie-error-code"], err_code::PROVISIONING);
        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            value["error"]["message"],
            "Capacity for model 'acme/m' is starting. Retry after the number of seconds in Retry-After.",
            "{surface:?}"
        );
    }
}

// ── is_valid_pool_name (pool subject-injection guard) ──────────

#[test]
fn test_is_valid_pool_name_accepts_allowlisted() {
    for ok in ["default", "eval-l4", "A-b_C-9", "x"] {
        assert!(is_valid_pool_name(ok), "{ok} should be valid");
    }
}

#[test]
fn test_is_valid_pool_name_rejects_subject_injection() {
    // Any of these would re-tokenise / break the
    // `sie.work.{pool}.{machine_profile}.{bundle}.{model}` subject
    // or inject a wildcard.
    for bad in [
        "",          // empty
        "a b",       // whitespace
        "pool/evil", // slash (subject separator after normalize)
        "pool.1",    // dot (subject separator)
        "pool>evil", // `>` full-wildcard
        "pool*",     // `*` token-wildcard
        "a.>",       // wildcard tail
        "pool\nx",   // control char
        "pää",       // non-ascii
        "_default",  // removed legacy sentinel spelling
    ] {
        assert!(!is_valid_pool_name(bad), "{bad:?} should be rejected");
    }
    // Over-length is rejected too.
    assert!(!is_valid_pool_name(&"a".repeat(129)));
    assert!(is_valid_pool_name(&"a".repeat(128)));
}

#[tokio::test]
async fn test_apply_model_pool_default() {
    let mut omitted = String::new();
    apply_model_pool_default(&mut omitted, Some("customer-a"), None)
        .await
        .unwrap();
    assert_eq!(omitted, "customer-a");

    let mut matching = "customer-a".to_string();
    apply_model_pool_default(&mut matching, Some("customer-a"), None)
        .await
        .unwrap();
    assert_eq!(matching, "customer-a");

    let mut mismatched = "default".to_string();
    assert!(
        apply_model_pool_default(&mut mismatched, Some("customer-a"), None)
            .await
            .is_err()
    );

    let mut unknown_omitted = String::new();
    apply_model_pool_default(&mut unknown_omitted, None, None)
        .await
        .unwrap();
    assert_eq!(unknown_omitted, "default");

    let mut unknown_explicit = "customer-a".to_string();
    apply_model_pool_default(&mut unknown_explicit, None, None)
        .await
        .unwrap();
    assert_eq!(unknown_explicit, "customer-a");

    let mut default_model_explicit_runtime_pool = "customer-a".to_string();
    apply_model_pool_default(
        &mut default_model_explicit_runtime_pool,
        Some("default"),
        None,
    )
    .await
    .unwrap();
    assert_eq!(default_model_explicit_runtime_pool, "customer-a");

    let mut default_model_omitted = String::new();
    apply_model_pool_default(&mut default_model_omitted, Some("default"), None)
        .await
        .unwrap();
    assert_eq!(default_model_omitted, "default");
}

#[tokio::test]
async fn test_apply_model_pool_allows_logical_pool_backed_by_model_pool() {
    let pm = PoolManager::new(vec!["l4".to_string()]);
    sync_static_queue_pool(&pm, "customer-queue", "l4").await;
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4".to_string(), 1);
    pm.create_pool_with_caps_on_queue(
        "tenant-a",
        "customer-queue",
        gpus,
        std::collections::HashMap::new(),
        None,
        None,
        0,
        vec![],
    )
    .await
    .unwrap();

    let mut backed_logical_pool = "tenant-a".to_string();
    apply_model_pool_default(&mut backed_logical_pool, Some("customer-queue"), Some(&pm))
        .await
        .unwrap();
    assert_eq!(backed_logical_pool, "tenant-a");

    let mut unrelated_pool = "tenant-b".to_string();
    assert!(
        apply_model_pool_default(&mut unrelated_pool, Some("customer-queue"), Some(&pm))
            .await
            .is_err()
    );
}

#[test]
fn test_decode_model_path_decodes_percent_encoded_slashes() {
    let model = decode_model_path("premium:%2FBAAI%2Fbge-m3").unwrap();
    assert_eq!(model, "premium:/BAAI/bge-m3");
}

#[test]
fn test_decode_model_path_rejects_invalid_utf8() {
    let err = decode_model_path("BAAI%2Fbad%FFmodel").unwrap_err();
    assert!(err.contains("not valid UTF-8"));
}

// ── generate_params_from_json (walking-skeleton + grammar) ─────

/// Helper: unwrap ``Ok(Some(...))`` from the grammar Result shape.
fn _expect_generate_ok(body: &serde_json::Value) -> publisher::GenerateParams {
    match generate_params_from_json(body) {
        Ok(Some(p)) => p,
        Ok(None) => panic!("expected Some(params), got Ok(None)"),
        Err(_) => panic!("expected Ok(Some(params)), got Err(response)"),
    }
}

/// Helper: assert ``Ok(None)`` (= silently-bad request).
fn _expect_generate_none(body: &serde_json::Value) {
    match generate_params_from_json(body) {
        Ok(None) => {}
        Ok(Some(_)) => panic!("expected Ok(None)"),
        Err(_) => panic!("expected Ok(None), got Err(response)"),
    }
}

/// Helper: drain the body of the 400 returned by an ``Err`` arm.
async fn _expect_generate_err(body: &serde_json::Value) -> serde_json::Value {
    let resp = match generate_params_from_json(body) {
        Err(r) => r,
        Ok(_) => panic!("expected Err, got Ok"),
    };
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[test]
fn test_generate_params_from_json_happy_path() {
    let body = serde_json::json!({
        "prompt": "Hello",
        "max_new_tokens": 32,
        "temperature": 0.7,
        "top_p": 0.9,
        "stop": ["</s>"],
    });
    let params = _expect_generate_ok(&body);
    match &params.input {
        publisher::GenerateInput::Prompt { prompt } => assert_eq!(prompt, "Hello"),
        publisher::GenerateInput::Messages { .. } => panic!("expected Prompt variant"),
    }
    assert_eq!(params.max_new_tokens, 32);
    assert_eq!(params.temperature, Some(0.7_f32));
    assert_eq!(params.top_p, Some(0.9_f32));
    assert_eq!(params.stop.as_deref(), Some(&["</s>".to_string()][..]));
    assert!(params.grammar.is_none());
}

#[test]
fn test_generate_params_from_json_maps_native_images_to_worker_messages() {
    for stream in [false, true] {
        let body = serde_json::json!({
            "prompt": "Read the image",
            "images": [{"data": "aGVsbG8=", "format": "PNG"}],
            "max_new_tokens": 8,
            "stream": stream,
        });
        let params = _expect_generate_ok(&body);
        assert_eq!(params.stream, stream);
        assert!(generate_params_have_images(&params));
        let publisher::GenerateInput::Messages { messages } = params.input else {
            panic!("image-native generate must use the worker message path")
        };
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, "user");
        assert_eq!(messages[0].content, "Read the image");
        let images = messages[0].images.as_ref().expect("one image");
        assert_eq!(images[0].data, "aGVsbG8=");
        assert_eq!(images[0].format.as_deref(), Some("png"));
    }
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_malformed_native_images() {
    let too_many = serde_json::Value::Array(vec![
        serde_json::json!({"data": "aGk="});
        MAX_GENERATE_IMAGES + 1
    ]);
    let cases = [
        (serde_json::json!([]), "images"),
        (serde_json::json!([{"data": "!!!"}]), "images[0].data"),
        (serde_json::json!([{"data": "aGk"}]), "images[0].data"),
        (serde_json::json!([{"data": "__8="}]), "images[0].data"),
        (serde_json::json!([{"data": "AB=="}]), "images[0].data"),
        (
            serde_json::json!([{"data": "aGVsbG8=", "url": "https://example.com/image.png"}]),
            "images[0].url",
        ),
        (
            serde_json::json!([{"data": "aGVsbG8=", "format": "png;bad"}]),
            "images[0].format",
        ),
        (too_many, "images"),
    ];
    for (images, expected_param) in cases {
        let body = serde_json::json!({
            "prompt": "Read",
            "images": images,
            "max_new_tokens": 8,
        });
        let error = _expect_generate_err(&body).await;
        assert_eq!(error["error"]["param"], expected_param);
    }
}

#[test]
fn test_generate_params_from_rmpv_maps_native_images_to_worker_messages() {
    let body = serde_json::json!({
        "prompt": "Read",
        "images": [{"data": "aGVsbG8=", "format": "png"}],
        "max_new_tokens": 8,
    });
    let rmpv::Value::Map(map) = json_to_rmpv(body) else {
        panic!("object must map")
    };
    let params = generate_params_from_rmpv(&map)
        .expect("valid request")
        .expect("generate params");
    assert!(generate_params_have_images(&params));
}

#[test]
fn test_only_the_native_route_marks_its_prompt_native() {
    let body = serde_json::json!({"prompt": "Read", "max_new_tokens": 8});
    assert_eq!(_expect_generate_ok(&body).native_prompt, Some(true));
    let rmpv::Value::Map(map) = json_to_rmpv(body) else {
        panic!("object must map")
    };
    let params = generate_params_from_rmpv(&map)
        .expect("valid request")
        .expect("generate params");
    assert_eq!(params.native_prompt, Some(true));
    let Ok((_, completions)) = completions_dispatch_inputs(&_completions_body_min("m")) else {
        panic!("valid completions body")
    };
    assert_eq!(
        completions.generate.expect("generate params").native_prompt,
        None
    );
    let chat = serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    let Ok((_, chat)) = chat_completions_dispatch_inputs(&chat) else {
        panic!("valid chat body")
    };
    assert_eq!(chat.generate.expect("generate params").native_prompt, None);
}

#[test]
fn test_generate_native_image_validation_has_json_msgpack_parity() {
    let body = serde_json::json!({
        "prompt": "Read",
        "images": [{"data": "aGk"}],
        "max_new_tokens": 8,
    });
    assert!(generate_params_from_json(&body).is_err());
    let rmpv::Value::Map(map) = json_to_rmpv(body) else {
        panic!("object must map")
    };
    assert!(generate_params_from_rmpv(&map).is_err());
}

#[test]
fn test_generate_native_images_fail_closed_on_model_capability() {
    let image_body = serde_json::json!({
        "prompt": "Read",
        "images": [{"data": "aGk="}],
        "max_new_tokens": 8,
    });
    let image_params = _expect_generate_ok(&image_body);
    assert!(!native_generate_image_input_allowed(
        Some(&image_params),
        false
    ));
    assert!(native_generate_image_input_allowed(
        Some(&image_params),
        true
    ));

    let text_params = _expect_generate_ok(&serde_json::json!({
        "prompt": "Read",
        "max_new_tokens": 8,
    }));
    assert!(native_generate_image_input_allowed(
        Some(&text_params),
        false
    ));
}

#[test]
fn test_generate_native_image_caps_fit_bounded_aggregate_body() {
    assert!(native_generate_image_encoded_size_allowed(
        MAX_GENERATE_IMAGE_BASE64_CHARS
    ));
    assert!(!native_generate_image_encoded_size_allowed(0));
    assert!(!native_generate_image_encoded_size_allowed(
        MAX_GENERATE_IMAGE_BASE64_CHARS + 1
    ));
}

#[test]
fn test_generate_params_from_json_rejects_empty_prompt() {
    let body = serde_json::json!({"prompt": "", "max_new_tokens": 8});
    _expect_generate_none(&body);
}

/// BUG D regression (JSON): ``/v1/generate`` must accept a *string*
/// ``stop`` (→ single-element vec), matching the chat path. The prior
/// parser took ``as_array()`` only and silently dropped a string.
#[test]
fn test_generate_params_from_json_accepts_string_stop() {
    let body = serde_json::json!({
        "prompt": "Hi",
        "max_new_tokens": 8,
        "stop": "\n\n",
    });
    let params = _expect_generate_ok(&body);
    assert_eq!(params.stop.as_deref(), Some(&["\n\n".to_string()][..]));
}

/// BUG D regression (JSON): a non-string array entry must reject with
/// a 400 (not silently drop the entry via ``filter_map``).
#[tokio::test]
async fn test_generate_params_from_json_rejects_non_string_stop_entry() {
    let body = serde_json::json!({
        "prompt": "Hi",
        "max_new_tokens": 8,
        "stop": [123],
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "stop");
    assert_eq!(v["error"]["code"], "invalid_request");
}

/// BUG D regression (msgpack): the ``/v1/generate`` msgpack twin must
/// accept a string ``stop`` and reject a non-string array entry the
/// same way as the JSON path.
#[test]
fn test_generate_params_from_rmpv_accepts_string_stop() {
    let body = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (rmpv::Value::from("stop"), rmpv::Value::from("\n\n")),
    ];
    let params = generate_params_from_rmpv(&body)
        .expect("rmpv ok")
        .expect("some params");
    assert_eq!(params.stop.as_deref(), Some(&["\n\n".to_string()][..]));
}

#[tokio::test]
async fn test_generate_params_from_rmpv_rejects_non_string_stop_entry() {
    let body = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (
            rmpv::Value::from("stop"),
            rmpv::Value::Array(vec![rmpv::Value::from(123)]),
        ),
    ];
    let resp = generate_params_from_rmpv(&body).expect_err("expected 400");
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"]["param"], "stop");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_zero_max_new_tokens() {
    let body = serde_json::json!({"prompt": "x", "max_new_tokens": 0});
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "max_new_tokens");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_missing_max_new_tokens() {
    let body = serde_json::json!({"prompt": "x"});
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "max_new_tokens");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_non_integer_max_new_tokens() {
    let body = serde_json::json!({"prompt": "x", "max_new_tokens": "many"});
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "max_new_tokens");
}

// ── generate grammar parsing ───────────────────────────────────

#[test]
fn test_generate_params_from_json_accepts_json_schema_grammar() {
    let body = serde_json::json!({
        "prompt": "Hi",
        "max_new_tokens": 16,
        "grammar": {"json_schema": {"type": "object", "properties": {"x": {"type": "integer"}}}},
    });
    let params = _expect_generate_ok(&body);
    match params.grammar {
        Some(publisher::GrammarSpec::JsonSchema { .. }) => {}
        other => panic!("expected JsonSchema grammar, got {other:?}"),
    }
}

#[test]
fn test_generate_params_from_json_accepts_regex_grammar() {
    let body = serde_json::json!({
        "prompt": "Hi",
        "max_new_tokens": 16,
        "grammar": {"regex": r"\d{3}-\d{4}"},
    });
    let params = _expect_generate_ok(&body);
    match params.grammar {
        Some(publisher::GrammarSpec::Regex { value, .. }) => {
            assert_eq!(value, r"\d{3}-\d{4}");
        }
        other => panic!("expected Regex grammar, got {other:?}"),
    }
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_grammar_mutex_violation() {
    let body = serde_json::json!({
        "prompt": "Hi",
        "max_new_tokens": 16,
        "grammar": {"json_schema": {"type": "object"}, "regex": "[A-Z]+"},
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "grammar");
}

#[test]
fn test_generate_params_from_json_dereferences_grammar_dollar_ref() {
    let body = serde_json::json!({
        "prompt": "Hi",
        "max_new_tokens": 16,
        "grammar": {
            "json_schema": {
                "$defs": {
                    "X": {"type": "object", "properties": {"x": {"type": "string"}}}
                },
                "properties": {"item": {"$ref": "#/$defs/X"}}
            }
        },
    });
    let params = _expect_generate_ok(&body);
    match params.grammar {
        Some(publisher::GrammarSpec::JsonSchema { value, .. }) => {
            assert_eq!(
                value["properties"]["item"]["properties"]["x"]["type"],
                "string"
            );
            let encoded = serde_json::to_string(&value).unwrap();
            assert!(
                !encoded.contains("\"$ref\""),
                "schema should be dereferenced: {encoded}"
            );
        }
        other => panic!("expected JsonSchema grammar, got {other:?}"),
    }
}

#[test]
fn test_generate_params_from_rmpv_carries_grammar() {
    // Build a synthetic rmpv body that mirrors a JSON body
    // ``{prompt, max_new_tokens, grammar: {regex: "[a-z]+"}}``.
    let body = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (
            rmpv::Value::from("grammar"),
            rmpv::Value::Map(vec![(
                rmpv::Value::from("regex"),
                rmpv::Value::from("[a-z]+"),
            )]),
        ),
    ];
    let params = generate_params_from_rmpv(&body)
        .expect("rmpv ok")
        .expect("some params");
    match params.grammar {
        Some(publisher::GrammarSpec::Regex { value, .. }) => assert_eq!(value, "[a-z]+"),
        other => panic!("expected Regex grammar, got {other:?}"),
    }
}

// ── M8: /v1/generate field-surface parity with chat ───────────
//
// These tests guard the contract that ``/v1/generate`` now
// accepts the same OpenAI sampler knobs the direct Python route
// accepts (and that the chat route already accepts). Each newly-
// accepted field gets a forward-path test (the value lands on
// ``GenerateParams``) and a rejection test (type / range / cross-
// field).

#[test]
fn test_generate_params_from_json_forwards_seed() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "seed": 42_i64,
    });
    let params = _expect_generate_ok(&body);
    assert_eq!(params.seed, Some(42));
}

#[test]
fn test_generate_params_from_json_forwards_negative_seed() {
    // Signed seeds must reach the worker unchanged. Reinterpreting ``-1``
    // as u64::MAX overflows pinned SGLang's torch.int64 seed tensor.
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "seed": -1_i64,
    });
    let params = _expect_generate_ok(&body);
    assert_eq!(params.seed, Some(-1));
}

#[test]
fn test_parse_seed_field_preserves_signed_i64_boundaries() {
    for seed in [i64::MIN, -1, 0, i64::MAX] {
        let value = serde_json::json!(seed);
        assert_eq!(
            parse_seed_field(Some(&value)).expect("valid seed"),
            Some(seed)
        );
    }
}

#[test]
fn test_parse_seed_field_rejects_values_outside_signed_i64() {
    let above_max = serde_json::json!(i64::MAX as u64 + 1);
    let below_min: serde_json::Value = serde_json::from_str("-9223372036854775809").unwrap();
    assert!(parse_seed_field(Some(&above_max)).is_err());
    assert!(parse_seed_field(Some(&below_min)).is_err());
}

#[test]
fn test_parse_seed_field_rejects_non_integer_types() {
    for value in [
        serde_json::json!(true),
        serde_json::json!(1.5),
        serde_json::json!("1"),
        serde_json::json!({}),
    ] {
        assert!(parse_seed_field(Some(&value)).is_err());
    }
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_non_integer_seed() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "seed": "forty-two",
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "seed");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[test]
fn test_generate_params_from_json_forwards_logit_bias() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "logit_bias": {"50256": -25.5, "1234": 10.0},
    });
    let params = _expect_generate_ok(&body);
    let bias = params.logit_bias.expect("logit_bias present");
    assert_eq!(bias.get("50256").copied(), Some(-25.5));
    assert_eq!(bias.get("1234").copied(), Some(10.0));
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_logit_bias_out_of_range() {
    // Mirrors chat: per-value cap of [-100, 100] keeps the sampler
    // safe from runaway biases (E's finding).
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "logit_bias": {"50256": 250.0},
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "logit_bias");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_logit_bias_non_object() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "logit_bias": "not-an-object",
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "logit_bias");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_logit_bias_non_integer_key() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "logit_bias": {"abc": 1.0},
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "logit_bias");
}

#[test]
fn test_generate_params_from_json_forwards_logprobs_true() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "stream": true,
        "logprobs": true,
        "top_logprobs": 5,
    });
    let params = _expect_generate_ok(&body);
    assert_eq!(params.logprobs, Some(true));
    assert_eq!(params.top_logprobs, Some(5));
}

#[test]
fn test_generate_params_from_json_accepts_logprobs_false_without_top_logprobs() {
    // Cross-field rule: ``logprobs: false`` with ``top_logprobs`` absent
    // is valid (OpenAI's default for chat).
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "stream": true,
        "logprobs": false,
    });
    let params = _expect_generate_ok(&body);
    assert_eq!(params.logprobs, Some(false));
    assert_eq!(params.top_logprobs, None);
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_logprobs_non_bool() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "stream": true,
        "logprobs": "yes",
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "logprobs");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_top_logprobs_out_of_range() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "stream": true,
        "logprobs": true,
        "top_logprobs": 50,
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "top_logprobs");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_top_logprobs_without_logprobs() {
    // Cross-field rule: ``top_logprobs > 0`` requires ``logprobs:
    // true`` (mirrors OpenAI).
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "stream": true,
        "top_logprobs": 3,
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "top_logprobs");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_top_logprobs_with_logprobs_false() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "stream": true,
        "logprobs": false,
        "top_logprobs": 3,
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "top_logprobs");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_lossy_native_fields() {
    for (field, value) in [
        ("n", serde_json::json!(2)),
        ("best_of", serde_json::json!(4)),
        ("stream_options", serde_json::json!({"include_usage": true})),
    ] {
        let mut body = serde_json::json!({
            "prompt": "x",
            "max_new_tokens": 4,
            "stream": true,
        });
        body[field] = value;
        let v = _expect_generate_err(&body).await;
        assert_eq!(v["error"]["param"], field);
        assert_eq!(v["error"]["code"], "unsupported_field");
    }
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_blocking_logprobs() {
    for field in ["logprobs", "top_logprobs"] {
        let mut body = serde_json::json!({
            "prompt": "x",
            "max_new_tokens": 4,
        });
        body[field] = if field == "logprobs" {
            serde_json::json!(true)
        } else {
            serde_json::json!(3)
        };
        let v = _expect_generate_err(&body).await;
        assert_eq!(v["error"]["param"], field);
        assert_eq!(v["error"]["code"], "unsupported_field");
    }
}

#[test]
fn test_generate_params_from_json_forwards_lora_adapter() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "lora_adapter": "my-adapter",
    });
    let params = _expect_generate_ok(&body);
    assert_eq!(params.lora_adapter.as_deref(), Some("my-adapter"));
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_empty_lora_adapter() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "lora_adapter": "",
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "lora_adapter");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_lora_adapter_non_string() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "lora_adapter": 123,
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "lora_adapter");
}

#[test]
fn test_generate_params_from_json_forwards_stream() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "stream": true,
    });
    let params = _expect_generate_ok(&body);
    assert!(params.stream);
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_stream_non_bool() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "stream": "yes",
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "stream");
    assert_eq!(v["error"]["code"], "invalid_request");
}

// ── M8: strict accept-list (A's discipline) ─────────────────────

#[tokio::test]
async fn test_generate_params_from_json_rejects_unknown_field() {
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "totally_unknown_knob": 42,
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "totally_unknown_knob");
    assert_eq!(v["error"]["code"], "unsupported_field");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_chat_only_tools() {
    // Tool-calling stays chat-only; the direct Python route doesn't
    // accept them either and neither should we.
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "tools": [],
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "tools");
    assert_eq!(v["error"]["code"], "unsupported_field");
}

#[tokio::test]
async fn test_generate_params_from_json_rejects_chat_only_top_k() {
    // ``top_k`` / ``repetition_penalty`` are chat-only today —
    // SIE-native /v1/generate stays a thin prompt wrapper per the
    // existing comment in :func:`generate_params_from_json`.
    let body = serde_json::json!({
        "prompt": "x",
        "max_new_tokens": 4,
        "top_k": 40,
    });
    let v = _expect_generate_err(&body).await;
    assert_eq!(v["error"]["param"], "top_k");
    assert_eq!(v["error"]["code"], "unsupported_field");
}

// ── M8: rmpv twin parity ───────────────────────────────────────

#[test]
fn test_generate_params_from_rmpv_forwards_sampler_fields() {
    // Spot-check that the rmpv parser threads the same fields
    // through to ``GenerateParams`` so SDKs on either wire format
    // see identical worker payloads. Individual range/type rules
    // are validated above on the JSON twin via the shared helpers.
    let body = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (rmpv::Value::from("seed"), rmpv::Value::from(-7i64)),
        (rmpv::Value::from("stream"), rmpv::Value::Boolean(true)),
        (rmpv::Value::from("logprobs"), rmpv::Value::Boolean(true)),
        (rmpv::Value::from("top_logprobs"), rmpv::Value::from(3u32)),
        (
            rmpv::Value::from("lora_adapter"),
            rmpv::Value::from("my-adapter"),
        ),
    ];
    let params = generate_params_from_rmpv(&body)
        .expect("rmpv ok")
        .expect("some params");
    assert_eq!(params.seed, Some(-7));
    assert_eq!(params.logprobs, Some(true));
    assert_eq!(params.top_logprobs, Some(3));
    assert_eq!(params.n, None);
    assert_eq!(params.best_of, None);
    assert_eq!(params.lora_adapter.as_deref(), Some("my-adapter"));
}

#[test]
fn test_generate_params_from_rmpv_rejects_non_signed_integer_seed() {
    for seed in [
        rmpv::Value::F64(f64::NAN),
        rmpv::Value::F64(f64::INFINITY),
        rmpv::Value::from(u64::MAX),
        rmpv::Value::Boolean(true),
        rmpv::Value::from("42"),
    ] {
        let body = vec![
            (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
            (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
            (rmpv::Value::from("seed"), seed),
        ];
        assert!(generate_params_from_rmpv(&body).is_err());
    }
}

#[tokio::test]
async fn test_generate_params_from_rmpv_rejects_unknown_field() {
    let body = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (
            rmpv::Value::from("totally_unknown_knob"),
            rmpv::Value::from(42),
        ),
    ];
    let resp = generate_params_from_rmpv(&body).expect_err("expected 400");
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"]["param"], "totally_unknown_knob");
    assert_eq!(v["error"]["code"], "unsupported_field");
}

#[tokio::test]
async fn test_generate_params_from_rmpv_rejects_lossy_native_fields() {
    for (field, value) in [
        ("n", rmpv::Value::from(2)),
        ("best_of", rmpv::Value::from(2)),
        (
            "stream_options",
            rmpv::Value::Map(vec![(
                rmpv::Value::from("include_usage"),
                rmpv::Value::Boolean(true),
            )]),
        ),
    ] {
        let body = vec![
            (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
            (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
            (rmpv::Value::from(field), value),
        ];
        let resp = generate_params_from_rmpv(&body).expect_err("expected 400");
        let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["param"], field);
        assert_eq!(v["error"]["code"], "unsupported_field");
    }
}

#[tokio::test]
async fn test_generate_params_from_rmpv_rejects_blocking_logprobs() {
    let body = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (rmpv::Value::from("logprobs"), rmpv::Value::Boolean(true)),
    ];
    let resp = generate_params_from_rmpv(&body).expect_err("expected 400");
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"]["param"], "logprobs");
    assert_eq!(v["error"]["code"], "unsupported_field");
}

#[tokio::test]
async fn test_generate_params_from_rmpv_rejects_top_logprobs_without_logprobs() {
    let body = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (rmpv::Value::from("stream"), rmpv::Value::Boolean(true)),
        (rmpv::Value::from("top_logprobs"), rmpv::Value::from(3u32)),
    ];
    let resp = generate_params_from_rmpv(&body).expect_err("expected 400");
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"]["param"], "top_logprobs");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_generate_json_rejects_present_wrong_types() {
    for (field, value) in [
        ("temperature", serde_json::json!("0.7")),
        ("top_p", serde_json::json!(true)),
        ("routing_key", serde_json::json!(42)),
        ("prompt_cache_key", serde_json::json!([])),
        ("safety_identifier", serde_json::json!({})),
    ] {
        let mut body = serde_json::json!({"prompt": "hi", "max_new_tokens": 8});
        body[field] = value;
        let error = _expect_generate_err(&body).await;
        assert_eq!(error["error"]["param"], field);
        assert_eq!(error["error"]["code"], "invalid_request");
    }
}

#[test]
fn test_generate_json_accepts_schema_nullable_fields() {
    let body = serde_json::json!({
        "prompt": "hi",
        "max_new_tokens": 8,
        "temperature": null,
        "top_p": null,
        "routing_key": null,
        "prompt_cache_key": null,
        "safety_identifier": null,
    });
    let work = work_params_from_json(&body, "generate").expect("valid work params");
    let generate = work.generate.expect("generate params");
    assert_eq!(generate.temperature, None);
    assert_eq!(generate.top_p, None);
    assert_eq!(work.routing_key, None);
    assert_eq!(work.prompt_cache_key, None);
}

#[test]
fn test_generate_json_options_default_profile_is_consumed() {
    let body = serde_json::json!({
        "prompt": "hi",
        "max_new_tokens": 8,
        "options": {"profile": "default", "overall_timeout_s": 20},
    });
    let work = work_params_from_json(&body, "generate").expect("valid work params");
    assert_eq!(
        work.options,
        Some(serde_json::json!({"overall_timeout_s": 20}))
    );
}

#[tokio::test]
async fn test_generate_json_options_fail_closed_before_dispatch() {
    for (options, parameter) in [
        (serde_json::json!({"unknown": true}), "options.unknown"),
        (
            serde_json::json!({"default_sampling": {"temperature": "0.7"}}),
            "options.default_sampling.temperature",
        ),
        (
            serde_json::json!({"overall_timeout_s": null}),
            "options.overall_timeout_s",
        ),
    ] {
        let body = serde_json::json!({"prompt": "hi", "max_new_tokens": 8, "options": options});
        let error = _expect_generate_err(&body).await;
        assert_eq!(error["error"]["param"], parameter);
        assert!(matches!(
            error["error"]["code"].as_str(),
            Some("invalid_request" | "unsupported_field")
        ));
    }
}

#[tokio::test]
async fn test_generate_json_rejects_non_default_options_profile() {
    let body = serde_json::json!({
        "prompt": "hi",
        "max_new_tokens": 8,
        "options": {"profile": "fast"},
    });
    let QueueParseError::PreBuilt(response) = work_params_from_json(&body, "generate").unwrap_err()
    else {
        panic!("expected prebuilt response")
    };
    let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
        .await
        .unwrap();
    let error: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(error["error"]["param"], "options.profile");
    assert!(error["error"]["message"]
        .as_str()
        .unwrap()
        .contains("model:profile"));
}

#[test]
fn test_generate_rmpv_rejects_wrong_sampler_types() {
    for (field, value) in [
        ("temperature", rmpv::Value::from("0.7")),
        ("top_p", rmpv::Value::Boolean(true)),
    ] {
        let body = vec![
            (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
            (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
            (rmpv::Value::from(field), value),
        ];
        assert!(generate_params_from_rmpv(&body).is_err());
    }
}

#[test]
fn test_generate_rmpv_accepts_schema_nullable_fields() {
    let body = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (rmpv::Value::from("temperature"), rmpv::Value::Nil),
        (rmpv::Value::from("top_p"), rmpv::Value::Nil),
        (rmpv::Value::from("routing_key"), rmpv::Value::Nil),
        (rmpv::Value::from("prompt_cache_key"), rmpv::Value::Nil),
        (rmpv::Value::from("safety_identifier"), rmpv::Value::Nil),
    ];
    let generate = generate_params_from_rmpv(&body)
        .expect("valid msgpack")
        .expect("generate params");
    assert_eq!(generate.temperature, None);
    assert_eq!(generate.top_p, None);
    assert_eq!(generate.routing_key, None);
    assert_eq!(generate.prompt_cache_key, None);
}

#[test]
fn test_generate_rmpv_rejects_non_string_and_duplicate_keys() {
    let non_string = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (
            rmpv::Value::Binary(b"temperature".to_vec()),
            rmpv::Value::from(0.7),
        ),
    ];
    assert!(generate_params_from_rmpv(&non_string).is_err());

    let duplicate = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("prompt"), rmpv::Value::from("bye")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
    ];
    assert!(generate_params_from_rmpv(&duplicate).is_err());
}

#[test]
fn test_generate_rmpv_rejects_nested_duplicate_keys_without_narrowing_schema_keys() {
    let duplicate_nested = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (
            rmpv::Value::from("options"),
            rmpv::Value::Map(vec![
                (
                    rmpv::Value::from("overall_timeout_s"),
                    rmpv::Value::from(10),
                ),
                (
                    rmpv::Value::from("overall_timeout_s"),
                    rmpv::Value::from(20),
                ),
            ]),
        ),
    ];
    assert!(generate_params_from_rmpv(&duplicate_nested).is_err());

    let arbitrary_schema_key = vec![
        (rmpv::Value::from("prompt"), rmpv::Value::from("hi")),
        (rmpv::Value::from("max_new_tokens"), rmpv::Value::from(8u32)),
        (
            rmpv::Value::from("grammar"),
            rmpv::Value::Map(vec![(
                rmpv::Value::from("json_schema"),
                rmpv::Value::Map(vec![
                    (rmpv::Value::from("type"), rmpv::Value::from("object")),
                    (
                        rmpv::Value::from("x-vendor-key"),
                        rmpv::Value::from("preserved"),
                    ),
                ]),
            )]),
        ),
    ];
    assert!(generate_params_from_rmpv(&arbitrary_schema_key).is_ok());
}
// ── build_generate_success_body ───────────────────────────────

#[test]
fn test_build_generate_success_body_composes_envelope() {
    // Worker emits msgpack: {text, finish_reason, usage{...}}
    let worker_blob = rmp_serde::to_vec_named(&serde_json::json!({
        "text": "hello world",
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }))
    .unwrap();
    let r = publisher::WorkResult {
        work_item_id: "req-1.0".to_string(),
        request_id: "req-1".to_string(),
        item_index: 0,
        success: true,
        result_msgpack: worker_blob,
        error: None,
        error_code: None,
        inference_ms: None,
        queue_ms: None,
        processing_ms: None,
        worker_id: None,
        tokenization_ms: None,
        postprocessing_ms: None,
        payload_fetch_ms: None,
        units: None,
        worker_direct: false,
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        retry_after_s: None,
    };
    let body = build_generate_success_body("Qwen/Qwen3-4B-Instruct", &[&r], false);
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["model"], "Qwen/Qwen3-4B-Instruct");
    assert_eq!(value["text"], "hello world");
    assert_eq!(value["finish_reason"], "stop");
    assert_eq!(value["usage"]["completion_tokens"], 2);
}

// ── env_seconds_or + timeout metric labels ─────────────────────

#[test]
fn test_env_seconds_or_uses_default_when_missing() {
    // Use a unique key per test run to avoid leaking state.
    let key = format!("SIE_TEST_NONEXISTENT_KEY_{}", std::process::id());
    assert_eq!(env_seconds_or(&key, 7.5), 7.5);
}

#[test]
fn test_env_seconds_or_parses_positive_float() {
    let key = format!("SIE_TEST_PARSE_FLOAT_{}", std::process::id());
    // SAFETY: env mutation in unit tests is best-effort isolated;
    // the key is process-id-suffixed.
    std::env::set_var(&key, "12.25");
    assert_eq!(env_seconds_or(&key, 1.0), 12.25);
    std::env::remove_var(&key);
}

#[test]
fn test_env_seconds_or_rejects_zero_and_negative() {
    let key = format!("SIE_TEST_ZERO_{}", std::process::id());
    std::env::set_var(&key, "0");
    assert_eq!(env_seconds_or(&key, 5.0), 5.0);
    std::env::set_var(&key, "-3");
    assert_eq!(env_seconds_or(&key, 5.0), 5.0);
    std::env::remove_var(&key);
}

// ── Generation timeout authority + invariant ──────────────────

#[test]
fn test_enforce_first_chunk_invariant_passes_through_when_ok() {
    // The model-profile-typical shape: 60s first_chunk, 300s overall.
    // The invariant holds; values are returned unchanged.
    let (fc, ov) = enforce_first_chunk_invariant(60.0, 300.0, "Qwen/Qwen3.5-4B", "a100-40gb");
    assert_eq!(fc, 60.0);
    assert_eq!(ov, 300.0);
}

#[test]
fn test_enforce_first_chunk_invariant_passes_through_when_equal() {
    // Edge of the invariant — equal is allowed (overall >= first_chunk).
    let (fc, ov) = enforce_first_chunk_invariant(30.0, 30.0, "m", "p");
    assert_eq!(fc, 30.0);
    assert_eq!(ov, 30.0);
}

#[test]
fn test_enforce_first_chunk_invariant_clamps_when_violated() {
    // Misconfiguration: first_chunk=60s, overall=30s. The first-chunk
    // policy would never fire because overall expires sooner. We clamp
    // first_chunk down to overall so the request can still complete.
    let (fc, ov) = enforce_first_chunk_invariant(60.0, 30.0, "m", "p");
    assert_eq!(fc, 30.0);
    assert_eq!(ov, 30.0);
}

const GENERATION_TIMEOUT_KEYS: [&str; 3] = [
    "first_chunk_timeout_s",
    "inter_chunk_timeout_s",
    "overall_timeout_s",
];

#[tokio::test]
async fn test_generation_timeout_options_beyond_duration_range_are_rejected() {
    let state = admission_test_state(Arc::new(PoolManager::new(vec!["l4".to_string()])));
    for key in GENERATION_TIMEOUT_KEYS {
        for seconds in [1e300, 18_446_744_073_709_551_616.0] {
            let body = serde_json::json!({
                "prompt": "hi",
                "max_new_tokens": 8,
                "options": {key: seconds},
            });
            let response = match work_params_from_json(&body, "generate") {
                Err(QueueParseError::PreBuilt(response)) => response,
                Err(_) => panic!("options.{key}={seconds:e} must fail as a prebuilt 400"),
                Ok(params) => {
                    let config =
                        generation_timeout_config(state.model_registry.as_ref(), "m", &params, 8);
                    panic!("options.{key}={seconds:e} was accepted as {config:?}");
                }
            };
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap();
            let error: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(error["error"]["code"], "invalid_request");
            assert_eq!(error["error"]["param"], format!("options.{key}"));
        }
    }
}

#[tokio::test]
async fn test_generation_timeout_options_beyond_instant_range_arm_deadlines() {
    let state = admission_test_state(Arc::new(PoolManager::new(vec!["l4".to_string()])));
    for seconds in [1e19, 18_446_744_073_709_549_568.0] {
        let options: serde_json::Map<String, serde_json::Value> = GENERATION_TIMEOUT_KEYS
            .iter()
            .map(|key| (key.to_string(), serde_json::json!(seconds)))
            .collect();
        let body = serde_json::json!({"prompt": "hi", "max_new_tokens": 8, "options": options});
        let Ok(params) = work_params_from_json(&body, "generate") else {
            panic!("timeouts of {seconds:e} s fit a duration and must be accepted");
        };
        let config = generation_timeout_config(state.model_registry.as_ref(), "m", &params, 8);
        let start = tokio::time::Instant::now();
        for timeout in [config.first_chunk, config.inter_chunk, config.overall] {
            assert!(start + timeout > start);
            assert_eq!(timeout, crate::config::MAX_TIMEOUT);
        }
    }
}

#[tokio::test]
async fn test_generation_timeout_profile_values_beyond_duration_range_saturate() {
    use crate::types::model::{ModelConfig, ProfileConfig};

    let mut state = admission_test_state(Arc::new(PoolManager::new(vec!["l4".to_string()])));
    state.model_registry = Arc::new(empty_registry());
    let runtime: serde_json::Map<String, serde_json::Value> = GENERATION_TIMEOUT_KEYS
        .iter()
        .map(|key| (key.to_string(), serde_json::json!(1e300)))
        .collect();
    let profile = ProfileConfig {
        kv_budget_tokens: None,
        max_output_tokens: None,
        grammar_profile: None,
        chat_template_kwargs: None,
        reasoning_effort: None,
        adapter_path: Some("sie_server.adapters.sentence_transformer:Adapter".to_string()),
        max_batch_tokens: None,
        compute_precision: None,
        adapter_options: Some(serde_json::json!({"runtime": runtime})),
        extends: None,
    };
    state
        .model_registry
        .add_model_config(ModelConfig {
            name: "org/slow".to_string(),
            hf_revision: None,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool: None,
            profiles: std::collections::HashMap::from([("default".to_string(), profile)]),
            inputs: None,
            max_sequence_length: None,
            tasks: None,
        })
        .unwrap();

    let config = generation_timeout_config(
        state.model_registry.as_ref(),
        "org/slow",
        &publisher::WorkParams::default(),
        8,
    );
    let start = tokio::time::Instant::now();
    for timeout in [config.first_chunk, config.inter_chunk, config.overall] {
        assert!(start + timeout > start);
        assert_eq!(timeout, crate::config::MAX_TIMEOUT);
    }
}

// H7 contract: generation streaming does NOT clamp
// `timeout_config.overall` with `state.config.request_timeout`. The
// legacy ceiling continues to bound encode/score/extract, but the
// two generation call-sites in `proxy.rs::handle_generation_streaming`
// and `sse.rs::handle_sse_stream` feed `timeout_config.overall`
// directly into the driver. A textual-contract test was tried here
// but self-matched its own assertion strings; the contract is
// enforced by the invariant unit tests above and the gateway
// integration tests that exercise long-running generations.

// ── StreamCancelGuard (streaming cancel-on-drop) ──────────────
//
// ── build_generate_success_body_v2 ────────────────────────────

#[test]
fn test_build_generate_success_body_v2_aggregates_outcome() {
    let outcome = crate::queue::streaming::StreamOutcome {
        text: "Hello world!".to_string(),
        finish_reason: "stop".to_string(),
        usage: Some(crate::queue::streaming::UsageBlock {
            upstream_usage: None,
            gpu_second: None,
            images: None,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            prompt_tokens: 5,
            completion_tokens: 3,
            total_tokens: 8,
        }),
        attempt_id: "att-abc".to_string(),
        ttft_ms: Some(120.5),
        tpot_ms: Some(45.2),
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let body = build_generate_success_body_v2("Qwen/Qwen3-4B-Instruct", &outcome, false);
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["model"], "Qwen/Qwen3-4B-Instruct");
    assert_eq!(value["text"], "Hello world!");
    assert_eq!(value["finish_reason"], "stop");
    assert_eq!(value["usage"]["prompt_tokens"], 5);
    assert_eq!(value["usage"]["completion_tokens"], 3);
    assert_eq!(value["usage"]["total_tokens"], 8);
    assert_eq!(value["attempt_id"], "att-abc");
    assert_eq!(value["ttft_ms"], 120.5);
    assert_eq!(value["tpot_ms"], 45.2);
}

// ── build_queue_result_timeout_response ──────────────────────
//
// A gateway-side result wait timeout is distinct from worker-emitted
// MODEL_LOADING. Keep the signal explicit so load tests and dashboards do
// not misread queue/head-of-line stalls as cold model loads.

#[test]
fn test_build_queue_result_timeout_response_is_504() {
    let resp = build_queue_result_timeout_response("BAAI/bge-m3", 30.0);
    assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);
}

#[test]
fn test_build_queue_result_timeout_response_sets_retry_after_and_version_headers() {
    let resp = build_queue_result_timeout_response("BAAI/bge-m3", 30.0);
    let headers = resp.headers();
    assert_eq!(
        headers.get("retry-after").unwrap(),
        GATEWAY_TIMEOUT_RETRY_AFTER
    );
    assert!(headers.get("x-sie-version").is_some());
    assert!(headers.get("x-sie-server-version").is_some());
}

#[test]
fn test_build_queue_result_timeout_response_sets_error_code_header() {
    let resp = build_queue_result_timeout_response("BAAI/bge-m3", 30.0);
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        err_code::GATEWAY_TIMEOUT
    );
}

#[tokio::test]
async fn test_build_queue_result_timeout_response_body_is_gateway_detail_contract() {
    let resp = build_queue_result_timeout_response("BAAI/bge-m3", 30.0);
    let body_bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value =
        serde_json::from_slice(&body_bytes).expect("response body is valid JSON");
    assert_eq!(body["detail"]["code"], err_code::GATEWAY_TIMEOUT);
    assert!(body.get("error").is_none());
    let msg = body["detail"]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains("BAAI/bge-m3"),
        "message references the model id: {msg}"
    );
    assert!(
        msg.contains("30"),
        "message references the timeout value: {msg}"
    );
}

#[tokio::test]
async fn test_build_model_load_failed_response_uses_legacy_error_envelope_and_headers() {
    let resp = build_model_load_failed_response();
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        MODEL_LOAD_FAILED_ERROR_CODE
    );
    assert!(resp.headers().get("x-sie-error-version").is_some());

    let body_bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value =
        serde_json::from_slice(&body_bytes).expect("response body is valid JSON");
    assert_eq!(body["error"]["code"], MODEL_LOAD_FAILED_ERROR_CODE);
    assert_eq!(body["error"]["message"], MODEL_LOAD_FAILED_PUBLIC_MESSAGE);
    assert!(body.get("detail").is_none());
}

// ── /v1/embeddings error-envelope unification (roadmap §3 item 1.4) ──
//
// The OpenAI-shaped embeddings surface must re-surface inner
// `/v1/encode` failures in the `{error:{…}}` envelope (not the
// SIE-native `{detail:{…}}`), preserving status + `Retry-After`.

#[tokio::test]
async fn test_translate_inner_compat_error_detail_to_openai_envelope() {
    let mut resp = (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json_detail(err_code::QUEUE_UNAVAILABLE, "pool saturated")),
    )
        .into_response();
    resp.headers_mut()
        .insert("retry-after", HeaderValue::from_static("5"));
    let out = translate_inner_compat_error(resp).await;
    assert_eq!(out.status(), StatusCode::SERVICE_UNAVAILABLE);
    // Retry-After survives the rewrite so SDK auto-retry still fires.
    assert_eq!(out.headers().get("retry-after").unwrap(), "5");
    let body_bytes = axum::body::to_bytes(out.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("valid JSON");
    assert!(body.get("detail").is_none(), "no leaked detail shape");
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["code"], "transport_failure");
    assert_eq!(body["error"]["message"], "pool saturated");
}

/// An inner `MODEL_NOT_FOUND` keeps its `suggestions` list on the OpenAI
/// surface; a malformed list, or the field on another code, is dropped.
#[tokio::test]
async fn test_translate_inner_compat_error_keeps_model_suggestions() {
    async fn translated(code: &str, status: StatusCode, suggestions: Value) -> Value {
        let mut extra = Map::new();
        extra.insert("suggestions".to_string(), suggestions);
        let resp = (status, Json(json_detail_merge(code, "msg", extra))).into_response();
        let out = translate_inner_compat_error(resp).await;
        let bytes = axum::body::to_bytes(out.into_body(), 64 * 1024)
            .await
            .expect("read body");
        serde_json::from_slice(&bytes).expect("valid JSON")
    }
    let body = translated(
        err_code::MODEL_NOT_FOUND,
        StatusCode::NOT_FOUND,
        json!(["vendor/a", "vendor/b"]),
    )
    .await;
    assert_eq!(body["error"]["code"], "model_not_found");
    assert_eq!(
        body["error"]["suggestions"],
        json!(["vendor/a", "vendor/b"])
    );

    for malformed in [json!([]), json!(["vendor/a", 1]), json!("vendor/a")] {
        let body = translated(err_code::MODEL_NOT_FOUND, StatusCode::NOT_FOUND, malformed).await;
        assert!(body["error"].get("suggestions").is_none(), "{body}");
    }
    let body = translated(
        err_code::INVALID_REQUEST,
        StatusCode::BAD_REQUEST,
        json!(["vendor/a"]),
    )
    .await;
    assert!(body["error"].get("suggestions").is_none(), "{body}");
}

#[tokio::test]
async fn test_translate_inner_compat_pool_capacity_error_to_openai_envelope() {
    let resp = (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json_detail(
            err_code::POOL_CAPACITY_UNAVAILABLE,
            "pool admits zero workers",
        )),
    )
        .into_response();
    let out = translate_inner_compat_error(resp).await;
    assert_eq!(out.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        out.headers().get("retry-after").is_none(),
        "hard cap-zero is not retryable provisioning"
    );
    assert_eq!(
        out.headers().get("x-sie-error-code").unwrap(),
        err_code::POOL_CAPACITY_UNAVAILABLE
    );

    let body_bytes = axum::body::to_bytes(out.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("valid JSON");
    assert!(body.get("detail").is_none(), "no leaked detail shape");
    assert_eq!(body["error"]["type"], oai_type::SERVER_ERROR);
    assert_eq!(body["error"]["code"], oai_code::TRANSPORT_FAILURE);
    assert_eq!(body["error"]["message"], "pool admits zero workers");
}

#[tokio::test]
async fn test_translate_inner_compat_provisioning_error_to_openai_503() {
    let resp = provisioning_response(
        "acme/m",
        provisioning_estimate_of(280),
        ProvisioningSurface::Native,
    );

    let out = translate_inner_compat_error(resp).await;
    assert_eq!(out.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(out.headers().get("retry-after").unwrap(), "280");
    assert_eq!(
        out.headers().get("x-sie-error-code").unwrap(),
        err_code::PROVISIONING
    );

    let body_bytes = axum::body::to_bytes(out.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("valid JSON");
    assert!(body.get("detail").is_none(), "no leaked detail shape");
    assert_eq!(body["error"]["type"], oai_type::SERVER_ERROR);
    assert_eq!(body["error"]["code"], oai_code::PROVISIONING);
    assert_eq!(
        body["error"]["message"],
        "Capacity for model 'acme/m' is starting. Retry after the number of seconds in Retry-After."
    );
}

#[tokio::test]
async fn test_translate_inner_compat_error_falls_back_to_status_for_error_shape() {
    // 502/503 SDK-stable bodies are `{error:{…}}` with no `detail.code`;
    // the HTTP status drives classification and the message is preserved.
    let resp = (
        StatusCode::NOT_FOUND,
        Json(json!({"error": {"message": "model 'x' not found"}})),
    )
        .into_response();
    let out = translate_inner_compat_error(resp).await;
    assert_eq!(out.status(), StatusCode::NOT_FOUND);
    let body_bytes = axum::body::to_bytes(out.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).expect("valid JSON");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "model_not_found");
    assert_eq!(body["error"]["message"], "model 'x' not found");
}

#[test]
fn test_sie_code_from_status_maps_error_statuses() {
    assert_eq!(
        sie_code_from_status(StatusCode::BAD_REQUEST),
        "INVALID_REQUEST"
    );
    assert_eq!(
        sie_code_from_status(StatusCode::NOT_FOUND),
        "MODEL_NOT_FOUND"
    );
    assert_eq!(
        sie_code_from_status(StatusCode::PAYLOAD_TOO_LARGE),
        "PAYLOAD_TOO_LARGE"
    );
    assert_eq!(
        sie_code_from_status(StatusCode::TOO_MANY_REQUESTS),
        "RATE_LIMIT"
    );
    assert_eq!(
        sie_code_from_status(StatusCode::SERVICE_UNAVAILABLE),
        "QUEUE_UNAVAILABLE"
    );
    assert_eq!(
        sie_code_from_status(StatusCode::GATEWAY_TIMEOUT),
        "GATEWAY_TIMEOUT"
    );
    assert_eq!(
        sie_code_from_status(StatusCode::INTERNAL_SERVER_ERROR),
        "INTERNAL_SERVER_ERROR"
    );
}

// ── retryable error code translation ───────────────────────────
//
// When every item in a batch fails with the *same* retryable code
// (RESOURCE_EXHAUSTED from worker-side OOM recovery exhaustion, or
// MODEL_LOADING from a worker still warming up), the gateway emits
// a 503 with the SDK-expected body / headers so auto-retry kicks
// in. Mixed batches keep going through the legacy 500
// `all_items_failed` path so callers can inspect per-item codes.

fn _err_result(code: Option<&str>, msg: &str) -> publisher::WorkResult {
    publisher::WorkResult {
        work_item_id: "req.0".to_string(),
        request_id: "req".to_string(),
        item_index: 0,
        success: false,
        result_msgpack: Vec::new(),
        error: Some(msg.to_string()),
        error_code: code.map(str::to_string),
        inference_ms: None,
        queue_ms: None,
        processing_ms: None,
        worker_id: None,
        tokenization_ms: None,
        postprocessing_ms: None,
        payload_fetch_ms: None,
        units: None,
        worker_direct: false,
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        retry_after_s: None,
    }
}

#[tokio::test]
async fn test_managed_invalid_request_maps_to_native_extract_400_envelope() {
    let result = _err_result(Some("invalid_request"), "unsupported audio container");
    let errors = vec![&result];
    let code = unanimous_client_error_code(&errors).expect("client error should classify");
    assert_eq!(code, "invalid_request");
    let response = endpoint_error_response(
        "extract",
        StatusCode::BAD_REQUEST,
        err_code::INVALID_REQUEST,
        oai_type::INVALID_REQUEST,
        oai_code::INVALID_REQUEST,
        None,
        result.error.as_deref().unwrap(),
    );
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["detail"]["code"], err_code::INVALID_REQUEST);
    assert_eq!(body["detail"]["message"], "unsupported audio container");
}

fn _ok_result(item_index: u32, result_msgpack: Vec<u8>) -> publisher::WorkResult {
    publisher::WorkResult {
        work_item_id: format!("req.{item_index}"),
        request_id: "req".to_string(),
        item_index,
        success: true,
        result_msgpack,
        error: None,
        error_code: None,
        inference_ms: None,
        queue_ms: None,
        processing_ms: None,
        worker_id: None,
        tokenization_ms: None,
        postprocessing_ms: None,
        payload_fetch_ms: None,
        units: None,
        worker_direct: false,
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        retry_after_s: None,
    }
}

#[test]
fn test_result_payload_too_large_is_detected_among_successful_siblings() {
    let ok = _ok_result(0, vec![0x80]);
    let oversized = _err_result(Some("PAYLOAD_TOO_LARGE"), "large");
    let other = _err_result(Some("inference_error"), "other");

    assert_eq!(
        result_payload_too_large_error(&[ok.clone(), oversized.clone()])
            .and_then(|result| result.error_code.as_deref()),
        Some("PAYLOAD_TOO_LARGE")
    );
    assert!(result_payload_too_large_error(&[ok, other]).is_none());
    assert!(result_payload_too_large_error(&[]).is_none());
}

#[tokio::test]
async fn test_result_payload_too_large_response_is_typed_413() {
    let resp = build_result_payload_too_large_response(
        "encode",
        "Encoded result exceeds the transport limit",
    );
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        PAYLOAD_TOO_LARGE_ERROR_CODE
    );
    assert!(resp.headers().get("x-sie-version").is_some());
    assert!(resp.headers().get("x-sie-server-version").is_some());

    let body_bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(body["detail"]["code"], "PAYLOAD_TOO_LARGE");
    assert!(body["detail"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("transport limit"));
}

#[test]
fn test_result_transport_failure_is_detected_among_successful_siblings() {
    let ok = _ok_result(0, vec![0x80]);
    let transport = _err_result(Some("transport_failure"), "untrusted detail");
    let other = _err_result(Some("inference_error"), "other");

    assert_eq!(
        result_transport_failure_error(&[ok.clone(), transport])
            .and_then(|result| result.error_code.as_deref()),
        Some("transport_failure")
    );
    assert!(result_transport_failure_error(&[ok, other]).is_none());
    assert!(result_transport_failure_error(&[]).is_none());
}

#[tokio::test]
async fn test_result_transport_failure_response_is_static_typed_503_without_retry_hint() {
    let resp = build_result_transport_failure_response("encode");
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        oai_code::TRANSPORT_FAILURE
    );
    assert!(resp.headers().get("retry-after").is_none());
    assert!(resp.headers().get("x-sie-version").is_some());
    assert!(resp.headers().get("x-sie-server-version").is_some());

    let body_bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(body["detail"]["code"], "transport_failure");
    assert_eq!(
        body["detail"]["message"],
        "Worker result transport validation failed"
    );
}

#[test]
fn test_unanimous_retryable_error_code_resource_exhausted() {
    let r1 = _err_result(Some("RESOURCE_EXHAUSTED"), "oom 1");
    let r2 = _err_result(Some("RESOURCE_EXHAUSTED"), "oom 2");
    let errors: Vec<&publisher::WorkResult> = vec![&r1, &r2];
    assert_eq!(
        unanimous_retryable_error_code(&errors),
        Some(RESOURCE_EXHAUSTED_ERROR_CODE)
    );
}

#[test]
fn test_unanimous_retryable_error_code_model_loading() {
    let r1 = _err_result(Some("MODEL_LOADING"), "loading");
    let errors: Vec<&publisher::WorkResult> = vec![&r1];
    assert_eq!(
        unanimous_retryable_error_code(&errors),
        Some(MODEL_LOADING_ERROR_CODE)
    );
}

#[test]
fn test_unanimous_retryable_error_code_lora_loading() {
    // LoRA-load-on-demand is also SDK-retryable; gateway must
    // translate it the same way as MODEL_LOADING.
    let r1 = _err_result(Some("LORA_LOADING"), "loading lora adapter");
    let errors: Vec<&publisher::WorkResult> = vec![&r1];
    assert_eq!(
        unanimous_retryable_error_code(&errors),
        Some(LORA_LOADING_ERROR_CODE)
    );
}

#[test]
fn test_build_retryable_error_response_lora_loading_status_and_headers() {
    let resp =
        build_retryable_error_response(LORA_LOADING_ERROR_CODE, "Loading lora adapter 'foo'", None);
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let headers = resp.headers();
    assert_eq!(
        headers.get("retry-after").unwrap(),
        LORA_LOADING_RETRY_AFTER
    );
    assert_eq!(
        headers.get("x-sie-error-code").unwrap(),
        LORA_LOADING_ERROR_CODE
    );
}

#[test]
fn invalid_worker_retry_hints_do_not_hide_valid_ones() {
    let mut valid = _err_result(Some("QUEUE_FULL"), "upstream busy");
    valid.retry_after_s = Some(9);
    let mut invalid = _err_result(Some("QUEUE_FULL"), "upstream busy");
    for hint in [0, 61, u32::MAX] {
        invalid.retry_after_s = Some(hint);
        assert_eq!(longest_worker_retry_after(&[&valid, &invalid]), Some(9));
        assert_eq!(longest_worker_retry_after(&[&invalid]), None);
    }
}

#[tokio::test]
async fn test_unanimous_queue_full_answers_503_with_the_longest_worker_hint() {
    let mut short = _err_result(Some("QUEUE_FULL"), "upstream busy");
    short.retry_after_s = Some(3);
    let mut long = _err_result(Some("QUEUE_FULL"), "upstream busy");
    long.retry_after_s = Some(9);
    let unhinted = _err_result(Some("QUEUE_FULL"), "upstream busy");
    let errors: Vec<&publisher::WorkResult> = vec![&short, &long, &unhinted];

    assert_eq!(
        unanimous_retryable_error_code(&errors),
        Some(QUEUE_FULL_ERROR_CODE)
    );
    let resp = build_retryable_error_response(
        QUEUE_FULL_ERROR_CODE,
        "upstream busy",
        longest_worker_retry_after(&errors),
    );
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(resp.headers().get("retry-after").unwrap(), "9");
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        QUEUE_FULL_ERROR_CODE
    );
    let body: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(body["error"]["code"], QUEUE_FULL_ERROR_CODE);

    let without_hint = build_retryable_error_response(
        QUEUE_FULL_ERROR_CODE,
        "upstream busy",
        longest_worker_retry_after(&[&unhinted]),
    );
    assert_eq!(
        without_hint.headers().get("retry-after").unwrap(),
        QUEUE_FULL_RETRY_AFTER
    );
}

#[test]
fn test_unanimous_retryable_error_code_mixed_batch_returns_none() {
    // Mixed batches (one OOM, one inference_error) must NOT be
    // collapsed into a 503 — caller needs to see per-item details.
    let r1 = _err_result(Some("RESOURCE_EXHAUSTED"), "oom");
    let r2 = _err_result(Some("inference_error"), "shape mismatch");
    let errors: Vec<&publisher::WorkResult> = vec![&r1, &r2];
    assert_eq!(unanimous_retryable_error_code(&errors), None);
}

#[test]
fn test_unanimous_retryable_error_code_unknown_code_returns_none() {
    // An unrecognized code — even if unanimous — does NOT trigger
    // 503 retry; we only opt-in known retryable codes.
    let r1 = _err_result(Some("CUSTOM_BACKEND_ERROR"), "x");
    let r2 = _err_result(Some("CUSTOM_BACKEND_ERROR"), "y");
    let errors: Vec<&publisher::WorkResult> = vec![&r1, &r2];
    assert_eq!(unanimous_retryable_error_code(&errors), None);
}

#[test]
fn test_unanimous_retryable_error_code_missing_code_returns_none() {
    let r1 = _err_result(None, "no code");
    let errors: Vec<&publisher::WorkResult> = vec![&r1];
    assert_eq!(unanimous_retryable_error_code(&errors), None);
}

#[test]
fn a_request_keeps_only_its_last_numerical_decision() {
    use crate::state::worker_registry::NumericalRefusal;
    let decision = NumericalDecision::default();
    let mut ext = axum::http::Extensions::new();
    ext.insert(decision.clone());
    NumericalDecision::note(
        &ext,
        "acme/hybrid",
        "encode",
        Some(NumericalRefusal::NoAdmission),
    );
    NumericalDecision::note(&ext, "acme/hybrid", "encode", None);
    let latest = decision.0.lock().unwrap().take().unwrap();
    assert_eq!(
        (
            latest.model.as_str(),
            latest.operation.as_str(),
            latest.refusal
        ),
        ("acme/hybrid", "encode", None)
    );
    assert!(decision.0.lock().unwrap().is_none());
}

#[test]
fn a_numerical_request_is_measured_only_without_other_runtime_options() {
    let parsed = |params: serde_json::Value| {
        parse_queue_request(
            serde_json::to_vec(&json!({"items":[{"text":"x"}], "params": params}))
                .unwrap()
                .as_slice(),
            false,
            "encode",
        )
        .unwrap()
    };
    let declared = ["dense", "sparse", "score"].map(String::from);
    let outputs = |operation: &str, params: serde_json::Value| {
        numerical_request_outputs(operation, Some(&parsed(params)), &declared)
    };
    assert_eq!(
        outputs("encode", json!({})),
        Some(vec!["dense".to_string()])
    );
    assert_eq!(
        outputs(
            "encode",
            json!({"output_types":["dense", "sparse"], "is_query": true})
        ),
        Some(vec!["dense".to_string(), "sparse".to_string()])
    );
    assert_eq!(
        outputs("encode", json!({"options":{"is_query": true}})),
        Some(vec!["dense".to_string()])
    );
    assert_eq!(outputs("score", json!({})), Some(vec!["score".to_string()]));
    for params in [
        json!({"output_dtype": "int8"}),
        json!({"output_dtype": "float32"}),
        json!({"options": {"normalize": true}}),
        json!({"options": {"max_seq_length": 16}}),
        json!({"instruction": "Represent this sentence:"}),
        json!({"instruction": ""}),
    ] {
        assert_eq!(outputs("encode", params.clone()), None, "{params}");
        assert_eq!(outputs("score", params.clone()), None, "{params}");
    }
    assert_eq!(numerical_request_outputs("encode", None, &declared), None);
    assert_eq!(outputs("extract", json!({})), None);
    for params in [
        json!({"output_types": ["multivector"]}),
        json!({"output_types": ["dense", "multivector"]}),
    ] {
        assert_eq!(outputs("encode", params.clone()), None, "{params}");
    }
    assert_eq!(
        numerical_request_outputs("score", Some(&parsed(json!({}))), &["dense".to_string()]),
        None
    );
}

#[test]
fn test_unanimous_terminal_client_errors_map_to_400_and_413() {
    for (code, status) in [
        (INVALID_INPUT_ERROR_CODE, StatusCode::BAD_REQUEST),
        (INPUT_TOO_LONG_ERROR_CODE, StatusCode::BAD_REQUEST),
        (PAYLOAD_TOO_LARGE_ERROR_CODE, StatusCode::PAYLOAD_TOO_LARGE),
    ] {
        let first = _err_result(Some(code), "rejected 1");
        let second = _err_result(Some(code), "rejected 2");
        let errors = vec![&first, &second];
        assert_eq!(
            unanimous_terminal_client_error(&errors),
            Some((status, code))
        );
    }

    let invalid = _err_result(Some(INVALID_INPUT_ERROR_CODE), "invalid");
    let oversized = _err_result(Some(PAYLOAD_TOO_LARGE_ERROR_CODE), "large");
    assert_eq!(
        unanimous_terminal_client_error(&[&invalid, &oversized]),
        None
    );
    let too_long = _err_result(Some(INPUT_TOO_LONG_ERROR_CODE), "labels do not fit");
    let failed = _err_result(Some("inference_error"), "backend failure");
    assert_eq!(unanimous_terminal_client_error(&[&too_long, &failed]), None);
}

#[tokio::test]
async fn test_input_too_long_is_a_native_400_with_its_code() {
    let too_long = _err_result(Some(INPUT_TOO_LONG_ERROR_CODE), "labels do not fit");
    let (status, code) = unanimous_terminal_client_error(&[&too_long]).unwrap();
    let response = build_terminal_client_error_response(status, code, "labels do not fit");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        response.headers().get("x-sie-error-code").unwrap(),
        INPUT_TOO_LONG_ERROR_CODE
    );
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["detail"]["code"], INPUT_TOO_LONG_ERROR_CODE);
    assert_eq!(value["detail"]["message"], "labels do not fit");
}

#[test]
fn test_unanimous_invalid_input_requires_every_worker_result_to_match() {
    let first = _err_result(Some(INVALID_INPUT_ERROR_CODE), "bad media");
    let second = _err_result(Some(INVALID_INPUT_ERROR_CODE), "bad document");
    let inference = _err_result(Some("inference_error"), "backend failure");

    assert_eq!(
        unanimous_worker_error_message(&[&first, &second], INVALID_INPUT_ERROR_CODE),
        Some("bad media".to_string())
    );
    assert_eq!(
        unanimous_worker_error_message(&[&first, &inference], INVALID_INPUT_ERROR_CODE),
        None
    );
}

#[tokio::test]
async fn test_terminal_client_error_response_preserves_native_contract() {
    let response = build_terminal_client_error_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        PAYLOAD_TOO_LARGE_ERROR_CODE,
        "payload exceeds limit",
    );
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        response.headers().get("x-sie-error-code").unwrap(),
        PAYLOAD_TOO_LARGE_ERROR_CODE
    );
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["detail"]["code"], PAYLOAD_TOO_LARGE_ERROR_CODE);
    assert_eq!(value["detail"]["message"], "payload exceeds limit");
}

#[tokio::test]
async fn test_invalid_input_is_native_400_and_cohere_error_envelope() {
    let native = build_invalid_input_response("unsupported image payload");
    assert_eq!(native.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        native.headers().get("x-sie-error-code").unwrap(),
        INVALID_INPUT_ERROR_CODE
    );
    let native_body = axum::body::to_bytes(native.into_body(), 16 * 1024)
        .await
        .unwrap();
    let native_json: Value = serde_json::from_slice(&native_body).unwrap();
    assert_eq!(native_json["detail"]["code"], INVALID_INPUT_ERROR_CODE);
    assert_eq!(
        native_json["detail"]["message"],
        "unsupported image payload"
    );

    let compat =
        translate_inner_rerank_error(build_invalid_input_response("unsupported image payload"))
            .await;
    assert_eq!(compat.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        compat.headers().get("x-sie-error-code").unwrap(),
        INVALID_INPUT_ERROR_CODE
    );
    let compat_body = axum::body::to_bytes(compat.into_body(), 16 * 1024)
        .await
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&compat_body).unwrap(),
        json!({"message": "unsupported image payload"})
    );
}

#[test]
fn test_queue_success_body_json_omits_partial_error_envelope() {
    let payload = rmp_serde::to_vec(&json!({"result": "ok"})).unwrap();
    let ok = _ok_result(0, payload);
    let body = build_queue_success_body("encode", "model-a", &[&ok], false);
    let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();

    assert_eq!(parsed["model"], "model-a");
    assert_eq!(parsed["items"][0]["result"], "ok");
    assert!(parsed.get("errors").is_none());
}

#[test]
fn test_queue_success_body_preserves_partial_extract_data_and_error() {
    let payload = rmp_serde::to_vec(&json!({
        "id": "doc-1",
        "data": {"partial": true},
        "error": {"code": "INFERENCE_ERROR", "message": "export failed"}
    }))
    .unwrap();
    let result = _ok_result(0, payload);
    let body = build_queue_success_body("extract", "docling", &[&result], false);
    let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();

    assert_eq!(parsed["items"][0]["data"], json!({"partial": true}));
    assert_eq!(parsed["items"][0]["error"]["code"], "INFERENCE_ERROR");
    assert_eq!(parsed["items"][0]["error"]["message"], "export failed");
}

#[test]
fn test_queue_success_body_json_preserves_decode_failure_item() {
    let bad = _ok_result(0, vec![0xc1]);
    let body = build_queue_success_body("encode", "model-a", &[&bad], false);
    let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();

    assert_eq!(parsed["model"], "model-a");
    let items = parsed["items"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["item_index"], 0);
    assert_eq!(items[0]["work_item_id"], "req.0");
    assert_eq!(items[0]["error"]["code"], "RESULT_DECODE_FAILED");
    assert!(items[0]["error"]["message"]
        .as_str()
        .unwrap()
        .contains("failed to decode result_msgpack"));
}

#[test]
fn test_queue_success_body_msgpack_has_server_envelope_only() {
    let payload = rmp_serde::to_vec(&json!({"result": "ok"})).unwrap();
    let ok = _ok_result(0, payload);
    let body = build_queue_success_body("encode", "model-a", &[&ok], true);
    let parsed: serde_json::Value = rmp_serde::from_slice(&body).unwrap();

    assert_eq!(parsed["model"], "model-a");
    assert_eq!(parsed["items"][0]["result"], "ok");
    assert_eq!(parsed.as_object().unwrap().len(), 2);
}

#[test]
fn test_queue_success_body_msgpack_trusts_worker_item_bytes() {
    let bad = _ok_result(0, vec![0xc1]);
    let body = build_queue_success_body("encode", "model-a", &[&bad], true);

    assert!(rmp_serde::from_slice::<serde_json::Value>(&body).is_err());
    assert_eq!(body.last().copied(), Some(0xc1));
}

#[test]
fn test_queue_success_body_score_msgpack_trusts_worker_item_bytes() {
    let bad = _ok_result(0, vec![0xc1]);
    let body = build_queue_success_body("score", "model-a", &[&bad], true);

    assert!(rmp_serde::from_slice::<serde_json::Value>(&body).is_err());
    assert_eq!(body.last().copied(), Some(0xc1));
}

#[test]
fn test_openai_embeddings_reject_token_id_array() {
    let err = openai_embedding_input_to_texts(&json!([10, 20, 30])).unwrap_err();

    assert!(err.contains("token-array embeddings input is not supported"));
}

#[test]
fn test_openai_embeddings_reject_nested_token_arrays() {
    let err = openai_embedding_input_to_texts(&json!([[10, 20, 30], [40, 50]])).unwrap_err();

    assert!(err.contains("token-array embeddings input is not supported"));
}

/// A state whose populated registry routes `known/embedder` (384-wide
/// dense) and `known/sparse` (no dense output). The dirs must outlive the
/// state.
fn embeddings_dimensions_state() -> (AppState, tempfile::TempDir, tempfile::TempDir) {
    let bundles_dir = tempfile::TempDir::new().unwrap();
    let models_dir = tempfile::TempDir::new().unwrap();
    std::fs::write(
        bundles_dir.path().join("default.yaml"),
        "name: default\nadapters:\n  - sie_server.adapters.sentence_transformer\ndefault: true\n",
    )
    .unwrap();
    for (file, sie_id, encode) in [
        ("embedder.yaml", "known/embedder", "dense:\n      dim: 384"),
        ("sparse.yaml", "known/sparse", "sparse:\n      dim: 30522"),
    ] {
        std::fs::write(
            models_dir.path().join(file),
            format!(
                "sie_id: {sie_id}\ntasks:\n  encode:\n    {encode}\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n"
            ),
        )
        .unwrap();
    }
    let mut state = admission_test_state(Arc::new(PoolManager::new(vec!["l4".to_string()])));
    state.model_registry = Arc::new(ModelRegistry::new(
        bundles_dir.path(),
        models_dir.path(),
        true,
    ));
    (state, bundles_dir, models_dir)
}

async fn post_embeddings(state: AppState, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/embeddings")
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = proxy_openai_embeddings(State(Arc::new(state)), req).await;
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn test_openai_embeddings_rejects_dimensions_the_model_does_not_produce() {
    let (state, _bundles, _models) = embeddings_dimensions_state();

    let (status, body) = post_embeddings(
        state,
        json!({"model": "known/embedder", "input": "hello", "dimensions": 256}),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        body["error"],
        json!({
            "message": "'dimensions' is not supported by this endpoint: model 'known/embedder' returns 384-dimensional embeddings and SIE does not truncate them. Omit 'dimensions', or set it to 384.",
            "type": "invalid_request_error",
            "param": "dimensions",
            "code": "unsupported_field",
        })
    );
}

#[test]
fn test_openai_embeddings_dimensions_matching_or_omitted_pass_through() {
    let (state, _bundles, _models) = embeddings_dimensions_state();
    let ext = axum::http::Extensions::new();
    assert!(
        openai_embeddings_dimensions_error(
            &state,
            &json!({"dimensions": 256}),
            "known/embedder",
            &ext
        )
        .is_some(),
        "the fixture must resolve the model, or the pass-through below proves nothing"
    );

    for body in [
        json!({"dimensions": 384}),
        json!({"dimensions": null}),
        json!({}),
    ] {
        assert!(
            openai_embeddings_dimensions_error(&state, &body, "known/embedder", &ext).is_none(),
            "{body}"
        );
    }
}

#[tokio::test]
async fn test_openai_embeddings_dimensions_for_a_model_without_dense_output() {
    let (state, _bundles, _models) = embeddings_dimensions_state();

    let (status, body) = post_embeddings(
        state,
        json!({"model": "known/sparse", "input": "hello", "dimensions": 256}),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "unsupported_field");
    assert_eq!(
        body["error"]["message"],
        "'dimensions' is not supported by this endpoint: model 'known/sparse' declares no dense embedding width."
    );
}

#[tokio::test]
async fn test_openai_embeddings_rejects_non_integer_dimensions() {
    let (state, _bundles, _models) = embeddings_dimensions_state();

    let (status, body) = post_embeddings(
        state,
        json!({"model": "known/embedder", "input": "hello", "dimensions": "384"}),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "invalid_request");
    assert_eq!(body["error"]["param"], "dimensions");
}

#[tokio::test]
async fn test_openai_embeddings_dimensions_leave_unknown_and_hidden_models_to_dispatch() {
    let (state, _bundles, _models) = embeddings_dimensions_state();
    let ext = axum::http::Extensions::new();
    assert!(openai_embeddings_dimensions_error(
        &state,
        &json!({"dimensions": 256}),
        "unknown/model",
        &ext
    )
    .is_none());

    let mut responses = Vec::new();
    for body in [
        json!({"model": "known/embedder", "input": "hello", "dimensions": 256}),
        json!({"model": "known/embedder", "input": "hello"}),
    ] {
        let (mut state, _bundles, _models) = embeddings_dimensions_state();
        state.model_access_policy =
            Some(hiding_policy() as Arc<dyn crate::server::ModelAccessPolicy>);
        responses.push(post_embeddings(state, body).await);
    }
    assert_eq!(responses[0].0, StatusCode::NOT_FOUND);
    assert_eq!(
        responses[0], responses[1],
        "a hidden model must answer a bad 'dimensions' exactly like an absent model"
    );
}

#[test]
fn test_openai_embeddings_item_cap_accepts_256_and_rejects_257() {
    let accepted = json!(vec!["text"; MAX_EMBEDDING_INPUTS]);
    let normalized = openai_embedding_input_to_texts(&accepted).expect("256 inputs are accepted");
    assert_eq!(normalized.texts.len(), MAX_EMBEDDING_INPUTS);

    let rejected = json!(vec!["text"; MAX_EMBEDDING_INPUTS + 1]);
    let error = openai_embedding_input_to_texts(&rejected).expect_err("257 inputs are rejected");
    assert!(error.contains("at most 256 texts"));
    assert!(error.contains("split the request"));
}

#[test]
fn test_openai_embeddings_forwarded_headers_include_encode_timings() {
    for name in [
        "x-sie-request-id",
        "x-sie-version",
        "x-sie-server-version",
        "x-sie-worker",
        "x-queue-publish-time",
        "x-queue-wait-time",
        "x-queue-time",
        "x-sie-execution-identity-sha256",
        "x-sie-execution-binding-sha256",
        "x-inference-time",
        "x-tokenization-time",
        "x-postprocessing-time",
        "x-payload-fetch-time",
    ] {
        assert!(
            is_openai_compat_forwarded_header(name),
            "{name} should be forwarded from /v1/encode to /v1/embeddings"
        );
    }
    assert!(is_openai_compat_forwarded_header("X-SIE-WORKER"));
    assert!(!is_openai_compat_forwarded_header("content-type"));
    assert!(!is_openai_compat_forwarded_header("x-sie-error-code"));
}

#[test]
fn test_openai_compat_model_ids_use_config_service_grammar() {
    for model in [
        "openai/whisper-large-v3-turbo",
        "jinaai/jina-embeddings-v3",
        "model_1.0",
    ] {
        assert!(is_valid_compat_model_id(model), "{model} should be valid");
    }
    for model in [
        "/leading",
        "two..dots",
        "back\\slash",
        "query?x=1",
        "fragment#x",
        "unicode-model-模型",
    ] {
        assert!(
            !is_valid_compat_model_id(model),
            "{model} should be invalid"
        );
    }
}

#[test]
fn test_openai_embeddings_inner_request_forwards_trace_context() {
    // Auth/routing hints plus the W3C trace headers must reach the
    // internal /v1/encode request so the worker span continues the
    // client's trace (otherwise embeddings is the lone disconnected
    // path — every other endpoint injects queue trace context).
    for name in [
        "authorization",
        "x-api-key",
        "x-sie-machine-profile",
        "x-sie-pool",
        "x-sie-engine",
        "x-sie-sdk-version",
        "traceparent",
        "tracestate",
    ] {
        assert!(
            is_openai_compat_inner_request_header(name),
            "{name} should be forwarded onto the internal /v1/encode request"
        );
    }
    assert!(is_openai_compat_inner_request_header("TraceParent"));
    assert!(!is_openai_compat_inner_request_header("cookie"));
    assert!(!is_openai_compat_inner_request_header("x-sie-request-id"));
}

#[test]
fn test_openai_embedding_value_base64_is_little_endian_f32() {
    let encoded = openai_embedding_value(vec![1.0, -2.0], "base64");
    let Value::String(encoded) = encoded else {
        panic!("expected base64 string");
    };

    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .unwrap();
    assert_eq!(bytes, vec![0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0xc0]);
}

#[test]
fn test_openai_embedding_items_to_data_rejects_partial_encode_response() {
    let items = vec![json!({"dense": [1.0, 2.0]})];
    let err = openai_embedding_items_to_data(&items, 2, "float").unwrap_err();
    assert!(err.contains("expected 2, got 1"));
}

#[test]
fn test_openai_embedding_items_to_data_rejects_missing_dense_vector() {
    let items = vec![json!({"sparse": {"indices": [1], "values": [0.5]}})];
    let err = openai_embedding_items_to_data(&items, 1, "float").unwrap_err();
    assert_eq!(err, "item 0 missing dense embedding");
}

#[test]
fn test_openai_embedding_items_to_data_rejects_non_numeric_dense_array() {
    let items = vec![json!({"dense": [1.0, "bad", 3.0]})];
    let err = openai_embedding_items_to_data(&items, 1, "float").unwrap_err();
    assert_eq!(err, "item 0 missing dense embedding");
}

#[test]
fn test_openai_embedding_items_to_data_rejects_non_numeric_dense_values() {
    let items = vec![json!({"dense": {"values": [1.0, false, 3.0]}})];
    let err = openai_embedding_items_to_data(&items, 1, "float").unwrap_err();
    assert_eq!(err, "item 0 missing dense embedding");
}

#[test]
fn test_build_retryable_error_response_resource_exhausted_status_and_headers() {
    let resp = build_retryable_error_response(
        RESOURCE_EXHAUSTED_ERROR_CODE,
        "CUDA out of memory after recovery",
        None,
    );
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let headers = resp.headers();
    assert_eq!(
        headers.get("retry-after").unwrap(),
        RESOURCE_EXHAUSTED_RETRY_AFTER
    );
    assert_eq!(
        headers.get("x-sie-error-code").unwrap(),
        RESOURCE_EXHAUSTED_ERROR_CODE
    );
    assert!(headers.get("x-sie-version").is_some());
    assert!(headers.get("x-sie-server-version").is_some());
}

#[tokio::test]
async fn test_build_retryable_error_response_resource_exhausted_body() {
    // SDK reads `error.code` to decide whether to retry; body must
    // carry the structured envelope.
    let resp = build_retryable_error_response(
        RESOURCE_EXHAUSTED_ERROR_CODE,
        "CUDA out of memory after recovery",
        None,
    );
    let body_bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .expect("read body");
    let body: serde_json::Value =
        serde_json::from_slice(&body_bytes).expect("response body is valid JSON");
    assert_eq!(body["error"]["code"], RESOURCE_EXHAUSTED_ERROR_CODE);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("out of memory"),
        "message preserves upstream error text: {body}"
    );
}

#[test]
fn test_batch_direct_fallback_delay_leaves_request_budget() {
    assert_eq!(batch_direct_fallback_delay(0.5), Duration::from_secs(1));
    assert_eq!(batch_direct_fallback_delay(30.0), Duration::from_secs(10));
    assert_eq!(batch_direct_fallback_delay(300.0), Duration::from_secs(10));
    assert_eq!(
        batch_direct_fallback_delay(f64::NAN),
        Duration::from_secs(10)
    );
}

#[test]
fn test_parse_model_spec_with_bundle() {
    let (bundle, model) = parse_model_spec("premium:/BAAI/bge-m3");
    assert_eq!(bundle, "premium");
    assert_eq!(model, "BAAI/bge-m3");
}

#[test]
fn test_parse_model_spec_plain_name() {
    let (bundle, model) = parse_model_spec("my-model");
    assert_eq!(bundle, "");
    assert_eq!(model, "my-model");
}

#[test]
fn test_parse_model_spec_empty() {
    let (bundle, model) = parse_model_spec("");
    assert_eq!(bundle, "");
    assert_eq!(model, "");
}

// ── check_sdk_version cache ────────────────────────────────────

#[test]
fn test_check_sdk_version_caches_parsed_minor() {
    // Use a deliberately unique version string so concurrent
    // tests don't fight over the cache entry.
    let version = "99.42.7-test-parsed";
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-sie-sdk-version",
        HeaderValue::from_static("99.42.7-test-parsed"),
    );

    assert!(SDK_VERSION_CACHE.get(version).is_none());
    check_sdk_version(&headers);

    let cached = SDK_VERSION_CACHE
        .get(version)
        .map(|v| *v)
        .expect("cache entry should be populated after first hit");
    assert_eq!(cached, Some(42));
}

#[test]
fn test_check_sdk_version_caches_unparseable_as_none() {
    let version = "garbage-no-dots-test";
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-sie-sdk-version",
        HeaderValue::from_static("garbage-no-dots-test"),
    );

    check_sdk_version(&headers);
    // Second call hits the `Some(None)` fast path; no crash,
    // no re-parse, no re-insertion.
    check_sdk_version(&headers);

    let cached = SDK_VERSION_CACHE
        .get(version)
        .map(|v| *v)
        .expect("cache entry should be populated even for garbage");
    assert_eq!(cached, None);
}

// ── resolve_machine_profile ────────────────────────────────────

fn make_gpu_map(gpus: &[&str]) -> std::collections::HashMap<String, String> {
    gpus.iter()
        .map(|g| (g.to_lowercase(), g.to_string()))
        .collect()
}

#[test]
fn test_resolve_machine_profile_exact_match() {
    let m = make_gpu_map(&["l4-spot", "a100-40gb"]);
    assert_eq!(resolve_machine_profile("l4-spot", &m), "l4-spot");
}

#[test]
fn test_resolve_machine_profile_case_insensitive() {
    let m = make_gpu_map(&["L4-Spot"]);
    assert_eq!(resolve_machine_profile("l4-spot", &m), "L4-Spot");
}

#[test]
fn test_resolve_machine_profile_spot_fallback() {
    let m = make_gpu_map(&["l4-spot"]);
    assert_eq!(resolve_machine_profile("l4", &m), "l4-spot");
}

#[test]
fn test_resolve_machine_profile_no_match() {
    let m = make_gpu_map(&["l4-spot"]);
    assert_eq!(resolve_machine_profile("h100", &m), "h100");
}

// ── is_hop_by_hop ──────────────────────────────────────────────

#[test]
fn test_is_hop_by_hop_true() {
    assert!(is_hop_by_hop("connection"));
    assert!(is_hop_by_hop("Connection"));
    assert!(is_hop_by_hop("Transfer-Encoding"));
    assert!(is_hop_by_hop("host"));
    assert!(is_hop_by_hop("keep-alive"));
}

#[test]
fn test_is_hop_by_hop_false() {
    assert!(!is_hop_by_hop("content-type"));
    assert!(!is_hop_by_hop("authorization"));
    assert!(!is_hop_by_hop("x-custom-header"));
}

// ── parse_engine_pin ───────────────────────────────────────────

fn hdr(raw: &[u8]) -> HeaderMap {
    let mut m = HeaderMap::new();
    m.insert(
        HeaderName::from_static("x-sie-engine"),
        HeaderValue::from_bytes(raw).expect("test value should be valid"),
    );
    m
}

#[test]
fn test_parse_engine_pin_absent() {
    let m = HeaderMap::new();
    assert_eq!(parse_engine_pin(&m), EnginePinParse::None);
}

#[test]
fn test_parse_engine_pin_empty_or_whitespace_is_none() {
    assert_eq!(parse_engine_pin(&hdr(b"")), EnginePinParse::None);
    assert_eq!(parse_engine_pin(&hdr(b"   ")), EnginePinParse::None);
    assert_eq!(parse_engine_pin(&hdr(b"\t")), EnginePinParse::None);
}

#[test]
fn test_parse_engine_pin_lowercase_known_passes_through() {
    assert_eq!(
        parse_engine_pin(&hdr(b"pytorch")),
        EnginePinParse::Some("pytorch".to_string()),
    );
    assert_eq!(
        parse_engine_pin(&hdr(b"candle")),
        EnginePinParse::Some("candle".to_string()),
    );
}

#[test]
fn test_parse_engine_pin_normalises_case_and_whitespace() {
    // Mixed/upper case must round-trip to the lowercase canonical
    // form so downstream registry lookups don't miss-match.
    assert_eq!(
        parse_engine_pin(&hdr(b"PyTorch")),
        EnginePinParse::Some("pytorch".to_string()),
    );
    assert_eq!(
        parse_engine_pin(&hdr(b"  PYTORCH  ")),
        EnginePinParse::Some("pytorch".to_string()),
    );
}

#[test]
fn test_parse_engine_pin_unknown_token_is_unknown() {
    assert_eq!(
        parse_engine_pin(&hdr(b"future-engine")),
        EnginePinParse::Unknown("future-engine".to_string()),
    );
    assert_eq!(
        parse_engine_pin(&hdr(b"jax")),
        EnginePinParse::Unknown("jax".to_string()),
    );
    // Whitespace stripped before reporting the raw token, so the
    // 400 message stays readable.
    assert_eq!(
        parse_engine_pin(&hdr(b"  jax  ")),
        EnginePinParse::Unknown("jax".to_string()),
    );
}

#[test]
fn test_parse_engine_pin_invalid_utf8_is_invalid() {
    // 0xFF is an invalid UTF-8 lead byte.
    let mut m = HeaderMap::new();
    m.insert(
        HeaderName::from_static("x-sie-engine"),
        HeaderValue::from_bytes(&[0xFFu8]).expect("bytes always valid"),
    );
    assert_eq!(parse_engine_pin(&m), EnginePinParse::InvalidUtf8);
}

#[test]
fn test_parse_queue_request_reads_nested_params() {
    let body = serde_json::to_vec(&json!({
        "items": [{"text": "a"}],
        "params": {
            "output_types": ["dense"],
            "instruction": "search",
            "options": {
                "truncate": true,
                "is_query": true
            }
        }
    }))
    .unwrap();

    let (items, params) = parse_queue_request(&body, false, "encode").unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(params.output_types, Some(vec!["dense".to_string()]));
    assert_eq!(params.instruction, Some("search".to_string()));
    assert!(params.is_query);
    assert_eq!(params.options.unwrap()["truncate"], true);
}

#[test]
fn test_parse_queue_request_json_encode_carries_output_dtype_without_options() {
    let body = serde_json::to_vec(&json!({
        "items": [{"text": "a"}],
        "params": {"output_dtype": "float32"}
    }))
    .unwrap();

    let (_, params) = parse_queue_request(&body, false, "encode").unwrap();
    assert_eq!(params.options, Some(json!({"output_dtype": "float32"})));
}

#[test]
fn test_parse_queue_request_json_encode_output_dtype_overrides_options() {
    let body = serde_json::to_vec(&json!({
        "items": [{"text": "a"}],
        "params": {
            "output_dtype": "float32",
            "options": {
                "output_dtype": "float16",
                "profile": "quantized"
            }
        }
    }))
    .unwrap();

    let (_, params) = parse_queue_request(&body, false, "encode").unwrap();
    assert_eq!(
        params.options,
        Some(json!({
            "output_dtype": "float32",
            "profile": "quantized"
        }))
    );
}

fn rmpv_map_get<'a>(value: &'a rmpv::Value, key: &str) -> Option<&'a rmpv::Value> {
    let rmpv::Value::Map(entries) = value else {
        return None;
    };
    entries.iter().find_map(|(entry_key, entry_value)| {
        if matches!(entry_key, rmpv::Value::String(s) if s.as_str() == Some(key)) {
            Some(entry_value)
        } else {
            None
        }
    })
}

fn assert_media_data(value: &rmpv::Value, field: &str, expected: &[u8]) {
    let media = rmpv_map_get(value, field).unwrap_or_else(|| panic!("{field} missing"));
    let data = rmpv_map_get(media, "data").unwrap_or_else(|| panic!("{field}.data missing"));
    assert_eq!(data, &rmpv::Value::Binary(expected.to_vec()));
}

#[test]
fn test_parse_queue_request_json_decodes_native_media_data_to_binary() {
    let body = serde_json::to_vec(&json!({
        "items": [{
            "id": "t",
            "images": [{"data": "aGVsbG8=", "format": "png"}],
            "audio": {"data": "YXVkaW8=", "format": "wav"},
            "video": {"data": "dmlkZW8=", "format": "mp4"},
            "document": {"data": "ZG9j", "format": "pdf"},
            "metadata": {"data": "bm90LW1lZGlh"}
        }],
        "params": {"output_types": ["multivector"]}
    }))
    .unwrap();

    let (items, params) = parse_queue_request(&body, false, "encode").unwrap();
    assert_eq!(params.output_types, Some(vec!["multivector".to_string()]));
    let item = items.first().expect("one item");

    let images = rmpv_map_get(item, "images").expect("images missing");
    let rmpv::Value::Array(images) = images else {
        panic!("images must stay an array");
    };
    let image = images.first().expect("one image");
    let data = rmpv_map_get(image, "data").expect("images[0].data missing");
    assert_eq!(data, &rmpv::Value::Binary(b"hello".to_vec()));
    assert!(matches!(
        rmpv_map_get(image, "format"),
        Some(rmpv::Value::String(s)) if s.as_str() == Some("png")
    ));

    assert_media_data(item, "audio", b"audio");
    assert_media_data(item, "video", b"video");
    assert_media_data(item, "document", b"doc");
    assert!(matches!(
        rmpv_map_get(
            rmpv_map_get(item, "metadata").expect("metadata missing"),
            "data"
        ),
        Some(rmpv::Value::String(s)) if s.as_str() == Some("bm90LW1lZGlh")
    ));
}

#[test]
fn test_parse_queue_request_json_rejects_invalid_native_media_base64() {
    let body = serde_json::to_vec(&json!({
        "items": [{"images": [{"data": "!!!", "format": "png"}]}]
    }))
    .unwrap();

    let err = parse_queue_request(&body, false, "encode").unwrap_err();
    match err {
        QueueParseError::Generic(message) => {
            assert!(
                message.contains("invalid base64 in images[0].data"),
                "unexpected error: {message}"
            );
        }
        QueueParseError::PreBuilt(_) => panic!("expected generic parse error"),
    }
}

#[test]
fn maximum_audio_fits_extract_ingress_on_json_and_msgpack() {
    const MAX_AUDIO_BYTES: usize = 24 * 1024 * 1024;

    let audio = vec![0x5a; MAX_AUDIO_BYTES];
    let encoded = base64::engine::general_purpose::STANDARD.encode(&audio);
    let body = serde_json::to_vec(&json!({
        "input": {"audio": {"data": encoded, "format": "wav"}}
    }))
    .unwrap();
    assert!(body.len() > 32 * 1024 * 1024);
    assert!(body.len() <= MAX_EXTRACT_BODY);

    let (items, _) = parse_queue_request(&body, false, "extract").unwrap();
    assert_media_data(items.first().expect("one item"), "audio", &audio);
    drop(items);
    drop(body);

    let body_value = rmpv::Value::Map(vec![
        (
            rmpv::Value::from("items"),
            rmpv::Value::Array(vec![rmpv::Value::Map(vec![(
                rmpv::Value::from("audio"),
                rmpv::Value::Map(vec![
                    (
                        rmpv::Value::from("data"),
                        rmpv::Value::Binary(audio.clone()),
                    ),
                    (rmpv::Value::from("format"), rmpv::Value::from("wav")),
                ]),
            )])]),
        ),
        (
            rmpv::Value::from("params"),
            rmpv::Value::Map(vec![
                (rmpv::Value::from("instruction"), rmpv::Value::Nil),
                (rmpv::Value::from("options"), rmpv::Value::Map(Vec::new())),
            ]),
        ),
    ]);
    let body = rmp_serde::to_vec(&body_value).unwrap();
    assert!(body.len() <= MAX_AUDIO_BYTES + 1024);
    assert!(body.len() <= MAX_EXTRACT_BODY);

    let (items, _) = parse_queue_request(&body, true, "extract").unwrap();
    assert_media_data(items.first().expect("one item"), "audio", &audio);
}

#[test]
fn test_parse_queue_request_score_keeps_query_and_items() {
    let body = serde_json::to_vec(&json!({
        "query": {"text": "hello"},
        "items": [{"text": "a"}, {"text": "b"}],
        "instruction": "rank"
    }))
    .unwrap();

    let (items, params) = parse_queue_request(&body, false, "score").unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(
        params.query_item,
        Some(rmpv::Value::Map(vec![(
            rmpv::Value::from("text"),
            rmpv::Value::from("hello"),
        )]))
    );
    assert_eq!(params.instruction, Some("rank".to_string()));
}

#[test]
fn test_parse_queue_request_score_instruction_precedence_matches_json_and_msgpack() {
    let cases = [
        (
            "top-level wins",
            json!({
                "query": {"text": "q"},
                "items": [{"text": "d"}],
                "instruction": "top-level",
                "options": {"instruction": "option", "normalize": true}
            }),
            Some("top-level"),
        ),
        (
            "empty top-level suppresses fallback",
            json!({
                "query": {"text": "q"},
                "items": [{"text": "d"}],
                "instruction": "",
                "options": {"instruction": "option"}
            }),
            Some(""),
        ),
        (
            "missing top-level promotes option",
            json!({
                "query": {"text": "q"},
                "items": [{"text": "d"}],
                "options": {"instruction": "option", "normalize": true}
            }),
            Some("option"),
        ),
        (
            "null top-level promotes option",
            json!({
                "query": {"text": "q"},
                "items": [{"text": "d"}],
                "instruction": null,
                "options": {"instruction": "option", "normalize": true}
            }),
            Some("option"),
        ),
        (
            "null option instruction remains absent",
            json!({
                "query": {"text": "q"},
                "items": [{"text": "d"}],
                "instruction": null,
                "options": {"instruction": null, "normalize": true}
            }),
            None,
        ),
        (
            "empty option is promoted",
            json!({
                "query": {"text": "q"},
                "items": [{"text": "d"}],
                "options": {"instruction": ""}
            }),
            Some(""),
        ),
        (
            "null options remain absent",
            json!({
                "query": {"text": "q"},
                "items": [{"text": "d"}],
                "instruction": null,
                "options": null
            }),
            None,
        ),
        (
            "no instruction remains absent",
            json!({
                "query": {"text": "q"},
                "items": [{"text": "d"}],
                "options": {"normalize": true}
            }),
            None,
        ),
    ];

    for (name, body, expected) in cases {
        let json_body = serde_json::to_vec(&body).unwrap();
        let msgpack_body = rmp_serde::to_vec_named(&body).unwrap();
        let (_, json_params) = parse_queue_request(&json_body, false, "score").unwrap();
        let (_, msgpack_params) = parse_queue_request(&msgpack_body, true, "score").unwrap();

        for params in [&json_params, &msgpack_params] {
            assert_eq!(params.instruction.as_deref(), expected, "{name}");
            assert_eq!(params.options, body.get("options").cloned(), "{name}");
        }
    }
}

#[test]
fn test_parse_queue_request_score_rejects_invalid_typed_grammar_json_and_msgpack() {
    let invalid_values = [
        ("boolean", json!(true)),
        ("number", json!(7)),
        ("array", json!([])),
        ("object", json!({})),
    ];

    let mut cases = Vec::new();
    for (kind, value) in invalid_values {
        cases.push((
            format!("top-level instruction {kind}"),
            json!({
                "query": {"text": "q"},
                "items": [{"text": "d"}],
                "instruction": value
            }),
            "'instruction' must be a string or null",
        ));
    }
    for (kind, value) in [
        ("boolean", json!(true)),
        ("number", json!(7)),
        ("string", json!("not-an-object")),
        ("array", json!([])),
    ] {
        cases.push((
            format!("options container {kind}"),
            json!({
                "query": {"text": "q"},
                "items": [{"text": "d"}],
                "options": value
            }),
            "'options' must be an object or null",
        ));
    }
    for (kind, value) in [
        ("boolean", json!(false)),
        ("number", json!(7)),
        ("array", json!([])),
        ("object", json!({})),
    ] {
        cases.push((
            format!("nested instruction {kind}"),
            json!({
                "query": {"text": "q"},
                "items": [{"text": "d"}],
                "options": {"instruction": value}
            }),
            "'options.instruction' must be a string or null",
        ));
    }

    for (name, body, expected) in cases {
        let encoded = [
            ("json", serde_json::to_vec(&body).unwrap(), false),
            ("msgpack", rmp_serde::to_vec_named(&body).unwrap(), true),
        ];
        for (wire, bytes, is_msgpack) in encoded {
            match parse_queue_request(&bytes, is_msgpack, "score").unwrap_err() {
                QueueParseError::Generic(message) => assert!(
                    message.contains(expected),
                    "{name} over {wire}: unexpected error: {message}"
                ),
                QueueParseError::PreBuilt(_) => {
                    panic!("{name} over {wire}: expected generic 400-equivalent error")
                }
            }
        }
    }
}

#[test]
fn test_parse_queue_request_score_rejects_msgpack_binary_nested_instruction() {
    let body_value = rmpv::Value::Map(vec![
        (
            rmpv::Value::from("query"),
            rmpv::Value::Map(vec![(rmpv::Value::from("text"), rmpv::Value::from("q"))]),
        ),
        (
            rmpv::Value::from("items"),
            rmpv::Value::Array(vec![rmpv::Value::Map(vec![(
                rmpv::Value::from("text"),
                rmpv::Value::from("d"),
            )])]),
        ),
        (
            rmpv::Value::from("options"),
            rmpv::Value::Map(vec![(
                rmpv::Value::from("instruction"),
                rmpv::Value::Binary(b"not-a-msgpack-string".to_vec()),
            )]),
        ),
    ]);
    let body = rmp_serde::to_vec(&body_value).unwrap();

    match parse_queue_request(&body, true, "score").unwrap_err() {
        QueueParseError::Generic(message) => assert!(
            message.contains("'options.instruction' must be a string or null"),
            "unexpected error: {message}"
        ),
        QueueParseError::PreBuilt(_) => panic!("expected generic 400-equivalent error"),
    }
}

#[test]
fn test_parse_queue_request_score_rejects_msgpack_duplicate_and_non_string_keys() {
    let score_body = |extra: Vec<(rmpv::Value, rmpv::Value)>| {
        let mut entries = vec![
            (
                rmpv::Value::from("query"),
                rmpv::Value::Map(vec![(rmpv::Value::from("text"), rmpv::Value::from("q"))]),
            ),
            (
                rmpv::Value::from("items"),
                rmpv::Value::Array(vec![rmpv::Value::Map(vec![(
                    rmpv::Value::from("text"),
                    rmpv::Value::from("d"),
                )])]),
            ),
        ];
        entries.extend(extra);
        rmpv::Value::Map(entries)
    };
    let options = |instruction_entries: Vec<(rmpv::Value, rmpv::Value)>| {
        rmpv::Value::Map(instruction_entries)
    };

    let cases = vec![
        (
            "duplicate top-level instruction valid then invalid",
            score_body(vec![
                (rmpv::Value::from("instruction"), rmpv::Value::from("valid")),
                (
                    rmpv::Value::from("instruction"),
                    rmpv::Value::Boolean(false),
                ),
            ]),
            "duplicate score request field 'instruction'",
        ),
        (
            "duplicate top-level instruction invalid then valid",
            score_body(vec![
                (
                    rmpv::Value::from("instruction"),
                    rmpv::Value::Boolean(false),
                ),
                (rmpv::Value::from("instruction"), rmpv::Value::from("valid")),
            ]),
            "duplicate score request field 'instruction'",
        ),
        (
            "duplicate top-level options object then scalar",
            score_body(vec![
                (
                    rmpv::Value::from("options"),
                    options(vec![(
                        rmpv::Value::from("instruction"),
                        rmpv::Value::from("valid"),
                    )]),
                ),
                (rmpv::Value::from("options"), rmpv::Value::Boolean(false)),
            ]),
            "duplicate score request field 'options'",
        ),
        (
            "duplicate top-level options scalar then object",
            score_body(vec![
                (rmpv::Value::from("options"), rmpv::Value::Boolean(false)),
                (
                    rmpv::Value::from("options"),
                    options(vec![(
                        rmpv::Value::from("instruction"),
                        rmpv::Value::from("valid"),
                    )]),
                ),
            ]),
            "duplicate score request field 'options'",
        ),
        (
            "duplicate nested instruction valid then invalid",
            score_body(vec![(
                rmpv::Value::from("options"),
                options(vec![
                    (rmpv::Value::from("instruction"), rmpv::Value::from("valid")),
                    (
                        rmpv::Value::from("instruction"),
                        rmpv::Value::Boolean(false),
                    ),
                ]),
            )]),
            "duplicate score request field 'options.instruction'",
        ),
        (
            "duplicate nested instruction invalid then valid",
            score_body(vec![(
                rmpv::Value::from("options"),
                options(vec![
                    (
                        rmpv::Value::from("instruction"),
                        rmpv::Value::Boolean(false),
                    ),
                    (rmpv::Value::from("instruction"), rmpv::Value::from("valid")),
                ]),
            )]),
            "duplicate score request field 'options.instruction'",
        ),
        (
            "binary top-level key",
            score_body(vec![(
                rmpv::Value::Binary(b"instruction".to_vec()),
                rmpv::Value::from("value"),
            )]),
            "score request field names must be MessagePack strings",
        ),
        (
            "binary nested key",
            score_body(vec![(
                rmpv::Value::from("options"),
                options(vec![(
                    rmpv::Value::Binary(b"instruction".to_vec()),
                    rmpv::Value::from("value"),
                )]),
            )]),
            "'options' field names must be MessagePack strings",
        ),
        (
            "integer top-level key",
            score_body(vec![(rmpv::Value::from(7), rmpv::Value::from("value"))]),
            "score request field names must be MessagePack strings",
        ),
        (
            "integer nested key",
            score_body(vec![(
                rmpv::Value::from("options"),
                options(vec![(rmpv::Value::from(7), rmpv::Value::from("value"))]),
            )]),
            "'options' field names must be MessagePack strings",
        ),
    ];

    for (name, value, expected) in cases {
        let body = rmp_serde::to_vec(&value).unwrap();
        match parse_queue_request(&body, true, "score").unwrap_err() {
            QueueParseError::Generic(message) => assert!(
                message.contains(expected),
                "{name}: unexpected error: {message}"
            ),
            QueueParseError::PreBuilt(_) => {
                panic!("{name}: expected generic 400-equivalent error")
            }
        }
    }
}

#[test]
fn test_parse_queue_request_score_defaults_missing_query_to_empty_object() {
    let body = serde_json::to_vec(&json!({
        "items": [{"text": "a"}]
    }))
    .unwrap();

    let (items, params) = parse_queue_request(&body, false, "score").unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(params.query_item, Some(rmpv::Value::Map(Vec::new())));
}

#[test]
fn test_parse_queue_request_score_rejects_non_object_query() {
    let body = serde_json::to_vec(&json!({
        "query": "hello",
        "items": [{"text": "a"}]
    }))
    .unwrap();
    let err = parse_queue_request(&body, false, "score").unwrap_err();
    match err {
        QueueParseError::Generic(s) => assert!(
            s.contains("'query' must be an object"),
            "unexpected error: {s}"
        ),
        QueueParseError::PreBuilt(_) => panic!("expected generic parse error"),
    }
}

#[test]
fn test_parse_queue_request_encode_rejects_non_object_item() {
    let body = serde_json::to_vec(&json!({
        "items": ["a bare string is not an item"]
    }))
    .unwrap();
    let err = parse_queue_request(&body, false, "encode").unwrap_err();
    match err {
        QueueParseError::Generic(s) => assert!(
            s.contains("item at index 0 must be an object"),
            "unexpected error: {s}"
        ),
        QueueParseError::PreBuilt(_) => panic!("expected generic parse error"),
    }
}

#[test]
fn test_parse_queue_request_extract_rejects_non_object_input() {
    let body = serde_json::to_vec(&json!({
        "input": 42
    }))
    .unwrap();
    let err = parse_queue_request(&body, false, "extract").unwrap_err();
    match err {
        QueueParseError::Generic(s) => assert!(
            s.contains("item at index 0 must be an object"),
            "unexpected error: {s}"
        ),
        QueueParseError::PreBuilt(_) => panic!("expected generic parse error"),
    }
}

#[test]
fn test_parse_queue_request_msgpack_score_rejects_non_object_item() {
    let body_value = rmpv::Value::Map(vec![
        (
            rmpv::Value::from("query"),
            rmpv::Value::Map(vec![(rmpv::Value::from("text"), rmpv::Value::from("q"))]),
        ),
        (
            rmpv::Value::from("items"),
            rmpv::Value::Array(vec![rmpv::Value::from("a bare string is not an item")]),
        ),
    ]);
    let body = rmp_serde::to_vec(&body_value).unwrap();
    let err = parse_queue_request(&body, true, "score").unwrap_err();
    match err {
        QueueParseError::Generic(s) => assert!(
            s.contains("item at index 0 must be an object"),
            "unexpected error: {s}"
        ),
        QueueParseError::PreBuilt(_) => panic!("expected generic parse error"),
    }
}

/// Msgpack-in encode request: tuning fields are read only from the nested
/// ``params`` map (parity with ``sie_server`` / msgspec).
#[test]
fn test_parse_queue_request_msgpack_encode_reads_params() {
    let body_value = rmpv::Value::Map(vec![
        (
            rmpv::Value::from("items"),
            rmpv::Value::Array(vec![rmpv::Value::Map(vec![(
                rmpv::Value::from("text"),
                rmpv::Value::from("hello"),
            )])]),
        ),
        (
            rmpv::Value::from("params"),
            rmpv::Value::Map(vec![
                (
                    rmpv::Value::from("output_types"),
                    rmpv::Value::Array(vec![rmpv::Value::from("dense")]),
                ),
                (
                    rmpv::Value::from("instruction"),
                    rmpv::Value::from("search"),
                ),
                (
                    rmpv::Value::from("options"),
                    rmpv::Value::Map(vec![(
                        rmpv::Value::from("is_query"),
                        rmpv::Value::Boolean(true),
                    )]),
                ),
            ]),
        ),
    ]);
    let body = rmp_serde::to_vec(&body_value).unwrap();

    let (items, params) = parse_queue_request(&body, true, "encode").unwrap();
    assert_eq!(items.len(), 1);
    // The per-item value must stay an `rmpv::Value::Map` —
    // the whole point of the passthrough path is that msgpack-in
    // items never round-trip through `serde_json::Value`.
    assert!(matches!(&items[0], rmpv::Value::Map(_)));
    assert_eq!(params.output_types, Some(vec!["dense".to_string()]));
    assert_eq!(params.instruction, Some("search".to_string()));
    assert!(params.is_query);
}

#[test]
fn test_parse_queue_request_msgpack_encode_carries_output_dtype_without_options() {
    let body = rmp_serde::to_vec_named(&json!({
        "items": [{"text": "hello"}],
        "params": {"output_dtype": "float32"}
    }))
    .unwrap();

    let (_, params) = parse_queue_request(&body, true, "encode").unwrap();
    assert_eq!(params.options, Some(json!({"output_dtype": "float32"})));
}

#[test]
fn test_parse_queue_request_msgpack_encode_output_dtype_overrides_options() {
    let body = rmp_serde::to_vec_named(&json!({
        "items": [{"text": "hello"}],
        "params": {
            "output_dtype": "float32",
            "options": {
                "output_dtype": "float16",
                "profile": "quantized"
            }
        }
    }))
    .unwrap();

    let (_, params) = parse_queue_request(&body, true, "encode").unwrap();
    assert_eq!(
        params.options,
        Some(json!({
            "output_dtype": "float32",
            "profile": "quantized"
        }))
    );
}

/// Regression guard for the rmpv-passthrough correctness fix:
/// a msgpack-in request carrying a `bin` blob (e.g. a raw
/// numpy buffer the SDK packs with `msgpack_numpy`) must reach
/// the publisher as `rmpv::Value::Binary` byte-for-byte. The
/// old serde_json-intermediate path expanded every byte into a
/// `Value::Number`, so the wire bytes workers received were
/// corrupted for any binary-heavy request.
#[test]
fn test_parse_queue_request_msgpack_preserves_binary_in_item() {
    let payload: Vec<u8> = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01, 0x02];
    let body_value = rmpv::Value::Map(vec![(
        rmpv::Value::from("items"),
        rmpv::Value::Array(vec![rmpv::Value::Map(vec![
            (rmpv::Value::from("text"), rmpv::Value::from("t")),
            (
                rmpv::Value::from("blob"),
                rmpv::Value::Binary(payload.clone()),
            ),
        ])]),
    )]);
    let body = rmp_serde::to_vec(&body_value).unwrap();

    let (items, _) = parse_queue_request(&body, true, "encode").unwrap();
    assert_eq!(items.len(), 1);
    let rmpv::Value::Map(entries) = &items[0] else {
        panic!("expected Map, got {:?}", items[0]);
    };
    let blob = entries
        .iter()
        .find(|(k, _)| matches!(k, rmpv::Value::String(s) if s.as_str() == Some("blob")))
        .map(|(_, v)| v)
        .expect("blob field missing");
    assert_eq!(blob, &rmpv::Value::Binary(payload));
}

/// Top-level msgpack bodies must be maps — parity with the
/// JSON path which rejects non-object bodies with 400. A
/// top-level array / scalar is almost always a mis-encoded
/// client request; silently accepting it as a single item
/// used to let the request fail later in worker-specific
/// ways instead of at ingress.
#[test]
fn test_parse_queue_request_msgpack_rejects_non_map_top_level() {
    let array_body = rmp_serde::to_vec(&rmpv::Value::Array(vec![
        rmpv::Value::from(1),
        rmpv::Value::from(2),
    ]))
    .unwrap();
    let err = parse_queue_request(&array_body, true, "encode").unwrap_err();
    match err {
        QueueParseError::Generic(s) => {
            assert!(s.contains("msgpack map"), "unexpected error: {s}")
        }
        QueueParseError::PreBuilt(_) => panic!("expected generic error"),
    }

    let scalar_body = rmp_serde::to_vec(&rmpv::Value::from(42)).unwrap();
    let err = parse_queue_request(&scalar_body, true, "encode").unwrap_err();
    match err {
        QueueParseError::Generic(s) => {
            assert!(s.contains("msgpack map"), "unexpected error: {s}")
        }
        QueueParseError::PreBuilt(_) => panic!("expected generic error"),
    }
}

/// Parse `body` as JSON and as msgpack and return each generic error.
fn queue_parse_errors(body: &serde_json::Value, endpoint: &str) -> [String; 2] {
    let json_body = serde_json::to_vec(body).unwrap();
    let msgpack_body = rmp_serde::to_vec(body).unwrap();
    [(json_body, false), (msgpack_body, true)].map(|(bytes, is_msgpack)| match parse_queue_request(
        &bytes, is_msgpack, endpoint,
    ) {
        Err(QueueParseError::Generic(message)) => message,
        Err(QueueParseError::PreBuilt(_)) => panic!("expected a generic error"),
        Ok(_) => panic!("{endpoint} body {body} (msgpack={is_msgpack}) was accepted"),
    })
}

/// A body without `items` and without any item content used to be read
/// as one empty item, dispatched, and failed in the worker with a 500.
#[test]
fn test_parse_queue_request_requires_items_without_item_content() {
    for endpoint in ["encode", "extract"] {
        for body in [
            json!({"params": {"output_types": ["dense"]}}),
            json!({}),
            json!({"id": "a", "metadata": {"k": "v"}}),
        ] {
            for message in queue_parse_errors(&body, endpoint) {
                assert_eq!(message, "field 'items' is required", "{endpoint} {body}");
            }
        }
    }
}

#[tokio::test]
async fn test_missing_items_is_a_400_invalid_request() {
    let body = serde_json::to_vec(&json!({"params": {"output_types": ["dense"]}})).unwrap();
    let error = parse_queue_request(&body, false, "encode").unwrap_err();
    let response = queue_parse_error_response("encode", error);
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["detail"]["code"], err_code::INVALID_REQUEST);
    assert_eq!(
        body["detail"]["message"],
        "Failed to parse request body: field 'items' is required"
    );
}

/// The body-as-one-item form stays accepted when the body carries item
/// content, including media-only items.
#[test]
fn test_parse_queue_request_keeps_single_item_body() {
    let text = json!({"text": "hello", "params": {"output_types": ["dense"]}});
    let image = json!({"images": [{"data": "aGVsbG8=", "format": "png"}]});
    let alias = json!({"content": "hello"});
    for body in [text, image, alias] {
        let json_body = serde_json::to_vec(&body).unwrap();
        let (items, _) = parse_queue_request(&json_body, false, "encode").unwrap();
        assert_eq!(items.len(), 1, "{body}");
        let msgpack_body = rmp_serde::to_vec(&body).unwrap();
        let (items, _) = parse_queue_request(&msgpack_body, true, "encode").unwrap();
        assert_eq!(items.len(), 1, "{body}");
    }
}

/// An encode item with no content field holding a value has nothing to
/// embed; it is refused at ingress and names the item.
#[test]
fn test_parse_queue_request_rejects_encode_item_without_content() {
    let expected = "has no content: set one of text, images, audio, video, document";
    for item in [
        json!({}),
        json!({"text": null}),
        json!({"text": null, "images": null, "audio": null}),
        json!({"id": "a", "metadata": {"k": "v"}}),
        json!({"txt": "hello"}),
    ] {
        let body = json!({"items": [item]});
        for message in queue_parse_errors(&body, "encode") {
            assert_eq!(message, format!("items[0] {expected}"), "{body}");
        }
        let body = json!({"items": [{"text": "first"}, item]});
        for message in queue_parse_errors(&body, "encode") {
            assert_eq!(message, format!("items[1] {expected}"), "{body}");
        }
    }
}

/// Any content field with a value keeps an encode item, including the
/// worker's `content` alias for `text` and empty values, which the model
/// judges. Extract and score items without content are not refused here.
#[test]
fn test_parse_queue_request_keeps_encode_item_with_content() {
    let media = json!({"data": "aGVsbG8=", "format": "png"});
    for item in [
        json!({"text": "hello"}),
        json!({"text": ""}),
        json!({"content": "hello"}),
        json!({"images": [media]}),
        json!({"images": []}),
        json!({"text": "caption", "images": [media]}),
        json!({"audio": {"data": "aGVsbG8=", "format": "wav"}}),
        json!({"video": {"data": "aGVsbG8=", "format": "mp4"}}),
        json!({"document": {"data": "aGVsbG8=", "format": "pdf"}}),
        json!({"id": "a", "text": null, "images": [media]}),
    ] {
        let body = json!({"items": [item]});
        let json_body = serde_json::to_vec(&body).unwrap();
        let (items, _) = parse_queue_request(&json_body, false, "encode").unwrap();
        assert_eq!(items.len(), 1, "{body}");
        let msgpack_body = rmp_serde::to_vec(&body).unwrap();
        let (items, _) = parse_queue_request(&msgpack_body, true, "encode").unwrap();
        assert_eq!(items.len(), 1, "{body}");
    }

    let extract = json!({"items": [{"id": "a", "metadata": {"state": "s"}}]});
    let score = json!({"query": {}, "items": [{}]});
    for (body, endpoint) in [(extract, "extract"), (score, "score")] {
        let json_body = serde_json::to_vec(&body).unwrap();
        parse_queue_request(&json_body, false, endpoint).unwrap();
        let msgpack_body = rmp_serde::to_vec(&body).unwrap();
        parse_queue_request(&msgpack_body, true, endpoint).unwrap();
    }
}

/// The gate follows what the worker keeps: `content` is the alias for
/// `text` only when the item has no `text` key, and a repeated key in a
/// MessagePack map resolves to its last value.
#[test]
fn test_parse_queue_request_content_gate_follows_the_value_the_worker_keeps() {
    let expected = "items[0] has no content: set one of text, images, audio, video, document";
    let body = json!({"items": [{"content": "hello", "text": null}]});
    for message in queue_parse_errors(&body, "encode") {
        assert_eq!(message, expected);
    }

    fn encode_body(text_entries: [rmpv::Value; 2]) -> Vec<u8> {
        let key = |name: &str| rmpv::Value::String(name.into());
        let [first, second] = text_entries;
        let item = rmpv::Value::Map(vec![(key("text"), first), (key("text"), second)]);
        let body = rmpv::Value::Map(vec![(key("items"), rmpv::Value::Array(vec![item]))]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &body).unwrap();
        bytes
    }
    let hello = || rmpv::Value::String("hello".into());

    match parse_queue_request(&encode_body([hello(), rmpv::Value::Nil]), true, "encode") {
        Err(QueueParseError::Generic(message)) => assert_eq!(message, expected),
        _ => panic!("a trailing null text must be refused"),
    }
    let (items, _) =
        parse_queue_request(&encode_body([rmpv::Value::Nil, hello()]), true, "encode").unwrap();
    assert_eq!(items.len(), 1);
}

#[test]
fn test_parse_queue_request_rejects_non_string_item_text() {
    for text in [json!(5), json!(true), json!(["a"]), json!({"t": "a"})] {
        let encode = json!({"items": [{"text": "ok"}, {"text": text}]});
        for message in queue_parse_errors(&encode, "encode") {
            assert_eq!(message, "items[1].text must be a string or null");
        }
        let score = json!({"query": {"text": "q"}, "items": [{"text": text}]});
        for message in queue_parse_errors(&score, "score") {
            assert_eq!(message, "items[0].text must be a string or null");
        }
        let query = json!({"query": {"text": text}, "items": [{"text": "a"}]});
        for message in queue_parse_errors(&query, "score") {
            assert_eq!(message, "query.text must be a string or null");
        }
    }
}

/// A MessagePack map may repeat `text`; the worker keeps the last entry, so
/// a later non-string value is refused even after a valid first one.
#[test]
fn test_parse_queue_request_rejects_repeated_text_key_with_non_string() {
    fn key(name: &str) -> rmpv::Value {
        rmpv::Value::String(name.into())
    }
    let repeated = rmpv::Value::Map(vec![
        (key("text"), rmpv::Value::String("ok".into())),
        (key("text"), rmpv::Value::from(5)),
    ]);
    let valid = rmpv::Value::Map(vec![(key("text"), rmpv::Value::String("ok".into()))]);

    let encode = rmpv::Value::Map(vec![(
        key("items"),
        rmpv::Value::Array(vec![repeated.clone()]),
    )]);
    let mut body = Vec::new();
    rmpv::encode::write_value(&mut body, &encode).unwrap();
    match parse_queue_request(&body, true, "encode") {
        Err(QueueParseError::Generic(message)) => {
            assert_eq!(message, "items[0].text must be a string or null");
        }
        _ => panic!("expected a generic parse error"),
    }

    let score = rmpv::Value::Map(vec![
        (key("query"), repeated),
        (key("items"), rmpv::Value::Array(vec![valid])),
    ]);
    let mut body = Vec::new();
    rmpv::encode::write_value(&mut body, &score).unwrap();
    match parse_queue_request(&body, true, "score") {
        Err(QueueParseError::Generic(message)) => {
            assert_eq!(message, "query.text must be a string or null");
        }
        _ => panic!("expected a generic parse error"),
    }
}

/// String, null and absent `text` (media-only items) keep passing.
#[test]
fn test_parse_queue_request_accepts_string_null_or_absent_item_text() {
    let encode = json!({"items": [
        {"text": "a"},
        {"text": null, "images": [{"data": "aGVsbG8="}]},
        {"images": [{"data": "aGVsbG8=", "format": "png"}]},
        {"text": "caption", "images": [{"data": "aGVsbG8="}]},
    ]});
    let score = json!({"query": {"text": null, "images": [{"data": "aGVsbG8="}]}, "items": [{"text": "a"}, {"text": null}]});
    for (body, endpoint) in [(encode, "encode"), (score, "score")] {
        let json_body = serde_json::to_vec(&body).unwrap();
        parse_queue_request(&json_body, false, endpoint).unwrap();
        let msgpack_body = rmp_serde::to_vec(&body).unwrap();
        parse_queue_request(&msgpack_body, true, endpoint).unwrap();
    }
}

/// Msgpack-in score request: `query` + `items` live at the
/// top level, and `params.query_item` must carry the rmpv
/// representation (not a round-tripped serde_json blob).
#[test]
fn test_parse_queue_request_msgpack_score_keeps_query_as_rmpv() {
    let body_value = rmpv::Value::Map(vec![
        (
            rmpv::Value::from("query"),
            rmpv::Value::Map(vec![(rmpv::Value::from("text"), rmpv::Value::from("q"))]),
        ),
        (
            rmpv::Value::from("items"),
            rmpv::Value::Array(vec![
                rmpv::Value::Map(vec![(rmpv::Value::from("text"), rmpv::Value::from("a"))]),
                rmpv::Value::Map(vec![(rmpv::Value::from("text"), rmpv::Value::from("b"))]),
            ]),
        ),
    ]);
    let body = rmp_serde::to_vec(&body_value).unwrap();

    let (items, params) = parse_queue_request(&body, true, "score").unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(
        params.query_item,
        Some(rmpv::Value::Map(vec![(
            rmpv::Value::from("text"),
            rmpv::Value::from("q"),
        )]))
    );
}

#[test]
fn test_parse_queue_request_score_ignores_nested_params() {
    let body = serde_json::to_vec(&json!({
        "items": [{"text": "candidate"}],
        "instruction": "top-level",
        "options": {"truncate": false},
        "params": {
            "instruction": "nested",
            "options": {"truncate": true}
        }
    }))
    .unwrap();

    let (items, params) = parse_queue_request(&body, false, "score").unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(params.query_item, Some(rmpv::Value::Map(Vec::new())));
    assert_eq!(params.instruction, Some("top-level".to_string()));
    assert_eq!(params.options, Some(json!({"truncate": false})));
}

#[test]
fn test_parse_queue_request_score_enforces_candidate_bounds() {
    let empty = serde_json::to_vec(&json!({
        "query": {"text": "query"},
        "items": []
    }))
    .unwrap();
    let err = parse_queue_request(&empty, false, "score").unwrap_err();
    match err {
        QueueParseError::Generic(message) => assert!(message.contains("at least one")),
        QueueParseError::PreBuilt(_) => panic!("expected generic parse error"),
    }

    let too_many = serde_json::to_vec(&json!({
        "query": {"text": "query"},
        "items": vec![json!({"text": "candidate"}); MAX_SCORE_ITEMS + 1]
    }))
    .unwrap();
    let err = parse_queue_request(&too_many, false, "score").unwrap_err();
    match err {
        QueueParseError::Generic(message) => assert!(message.contains("at most 1000")),
        QueueParseError::PreBuilt(_) => panic!("expected generic parse error"),
    }
}

#[test]
fn test_parse_queue_request_extract_enforces_the_label_limit() {
    let labels = |count: usize| -> Vec<serde_json::Value> {
        (0..count)
            .map(|index| json!(format!("label {index}")))
            .collect()
    };
    let at_limit = serde_json::to_vec(&json!({
        "items": [{"text": "document"}],
        "params": {"labels": labels(MAX_EXTRACT_LABELS)}
    }))
    .unwrap();
    let (_, params) = parse_queue_request(&at_limit, false, "extract").unwrap();
    assert_eq!(extract_label_count(&params), MAX_EXTRACT_LABELS);

    let grouped_at_limit = serde_json::to_vec(&json!({
        "items": [{"text": "document"}],
        "params": {
            "labels": labels(400),
            "options": {"label_groups": {"topic": labels(500), "urgency": labels(99), "remote": "yes"}}
        }
    }))
    .unwrap();
    let (_, params) = parse_queue_request(&grouped_at_limit, false, "extract").unwrap();
    assert_eq!(extract_label_count(&params), MAX_EXTRACT_LABELS);

    let too_many_labels = serde_json::to_vec(&json!({
        "items": [{"text": "document"}],
        "params": {"labels": labels(MAX_EXTRACT_LABELS + 1)}
    }))
    .unwrap();
    let too_many_together = serde_json::to_vec(&json!({
        "items": [{"text": "document"}],
        "params": {
            "labels": labels(1),
            "options": {"label_groups": {"topic": labels(MAX_EXTRACT_LABELS)}}
        }
    }))
    .unwrap();
    let too_many_msgpack = rmp_serde::to_vec_named(&json!({
        "items": [{"text": "document"}],
        "params": {"options": {"label_groups": {"a": labels(600), "b": labels(401)}}}
    }))
    .unwrap();
    for (body, is_msgpack) in [
        (too_many_labels, false),
        (too_many_together, false),
        (too_many_msgpack, true),
    ] {
        match parse_queue_request(&body, is_msgpack, "extract").unwrap_err() {
            QueueParseError::Generic(message) => {
                assert!(message.contains("at most 1000 labels"))
            }
            QueueParseError::PreBuilt(_) => panic!("expected generic parse error"),
        }
    }

    let encode = serde_json::to_vec(&json!({
        "items": [{"text": "document"}],
        "params": {"options": {"label_groups": {"topic": labels(MAX_EXTRACT_LABELS + 1)}}}
    }))
    .unwrap();
    assert!(parse_queue_request(&encode, false, "encode").is_ok());
}

// ── msgpack_numpy conversion tests ──────────────────────────
//
// These exercise the fused `rmpv_to_response_json` path. All
// fixtures use the exact rmpv shape that Python adapter processes emit
// via `msgpack_numpy` — a `Map` whose `data` key holds a
// `Binary` blob — so the tests double as a wire-format guard:
// if Python-side encoding ever changes, these flip first.

/// Helper: build a `{"nd": true, "type": ..., "shape": [...],
/// "data": <binary>}` rmpv sentinel for dtype/shape tests.
fn numpy_sentinel(dtype: &str, shape: &[usize], bytes: Vec<u8>) -> rmpv::Value {
    rmpv::Value::Map(vec![
        (rmpv::Value::from("nd"), rmpv::Value::Boolean(true)),
        (rmpv::Value::from("type"), rmpv::Value::from(dtype)),
        (
            rmpv::Value::from("shape"),
            rmpv::Value::Array(
                shape
                    .iter()
                    .map(|&n| rmpv::Value::Integer((n as u64).into()))
                    .collect(),
            ),
        ),
        (rmpv::Value::from("data"), rmpv::Value::Binary(bytes)),
    ])
}

#[test]
fn test_rmpv_to_response_json_f32_array() {
    let bytes: Vec<u8> = [1.0f32, 2.0, 3.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let value = numpy_sentinel("<f4", &[3], bytes);
    let arr = rmpv_to_response_json(value).as_array().unwrap().clone();
    assert_eq!(arr.len(), 3);
    assert!((arr[0].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((arr[1].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert!((arr[2].as_f64().unwrap() - 3.0).abs() < 1e-6);
}

#[test]
fn test_rmpv_to_response_json_f64_array() {
    let bytes: Vec<u8> = [1.5f64, 2.5].iter().flat_map(|f| f.to_le_bytes()).collect();
    let value = numpy_sentinel("<f8", &[2], bytes);
    let arr = rmpv_to_response_json(value).as_array().unwrap().clone();
    assert_eq!(arr.len(), 2);
    assert!((arr[0].as_f64().unwrap() - 1.5).abs() < 1e-10);
    assert!((arr[1].as_f64().unwrap() - 2.5).abs() < 1e-10);
}

#[test]
fn test_rmpv_to_response_json_i32_array() {
    let bytes: Vec<u8> = [42i32, -7].iter().flat_map(|i| i.to_le_bytes()).collect();
    let value = numpy_sentinel("<i4", &[2], bytes);
    let arr = rmpv_to_response_json(value).as_array().unwrap().clone();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0].as_i64().unwrap(), 42);
    assert_eq!(arr[1].as_i64().unwrap(), -7);
}

#[test]
fn test_rmpv_to_response_json_bool_array() {
    let value = numpy_sentinel("|b1", &[3], vec![1, 0, 1]);
    let arr = rmpv_to_response_json(value).as_array().unwrap().clone();
    assert_eq!(arr.len(), 3);
    assert!(arr[0].as_bool().unwrap());
    assert!(!arr[1].as_bool().unwrap());
    assert!(arr[2].as_bool().unwrap());
}

#[test]
fn test_rmpv_to_response_json_u8_array() {
    let value = numpy_sentinel("|u1", &[3], vec![0, 128, 255]);
    let arr = rmpv_to_response_json(value).as_array().unwrap().clone();
    assert_eq!(arr[0].as_u64().unwrap(), 0);
    assert_eq!(arr[1].as_u64().unwrap(), 128);
    assert_eq!(arr[2].as_u64().unwrap(), 255);
}

#[test]
fn test_rmpv_to_response_json_2d_shape() {
    let bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let value = numpy_sentinel("<f4", &[2, 3], bytes);
    let outer = rmpv_to_response_json(value).as_array().unwrap().clone();
    assert_eq!(outer.len(), 2);
    let row0 = outer[0].as_array().unwrap();
    assert_eq!(row0.len(), 3);
    assert!((row0[0].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((row0[2].as_f64().unwrap() - 3.0).abs() < 1e-6);
    let row1 = outer[1].as_array().unwrap();
    assert!((row1[0].as_f64().unwrap() - 4.0).abs() < 1e-6);
}

#[test]
fn test_rmpv_to_response_json_rejects_mismatched_numpy_shape() {
    let bytes: Vec<u8> = [1.0f32, 2.0, 3.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let value = numpy_sentinel("<f4", &[2, 3], bytes);
    if let rmpv::Value::Map(entries) = value {
        assert!(
            try_decode_rmpv_numpy(&entries).is_none(),
            "mismatched shape must not silently truncate decoded values"
        );
    } else {
        panic!("numpy_sentinel helper must return a map");
    }
}

#[test]
fn test_rmpv_to_response_json_empty_data() {
    let value = numpy_sentinel("<f4", &[0], Vec::new());
    let arr = rmpv_to_response_json(value).as_array().unwrap().clone();
    assert_eq!(arr.len(), 0);
}

/// Non-sentinel maps walk through untouched and keep their
/// original shape — we must not misdecode user maps that happen
/// to carry a `"data"` key.
#[test]
fn test_rmpv_to_response_json_no_sentinel_unchanged() {
    let value = rmpv::Value::Map(vec![
        (rmpv::Value::from("key"), rmpv::Value::from("value")),
        (
            rmpv::Value::from("nested"),
            rmpv::Value::Map(vec![(
                rmpv::Value::from("a"),
                rmpv::Value::Integer(1.into()),
            )]),
        ),
    ]);
    let json_val = rmpv_to_response_json(value);
    assert_eq!(json_val["key"], "value");
    assert_eq!(json_val["nested"]["a"], 1);
}

/// Guards that a sentinel-shaped map whose `nd` is `false` is
/// left alone: the `nd == true` marker is load-bearing, plain
/// user maps that happen to share the key set must pass through
/// unchanged.
#[test]
fn test_rmpv_to_response_json_ignores_nd_false() {
    let value = rmpv::Value::Map(vec![
        (rmpv::Value::from("nd"), rmpv::Value::Boolean(false)),
        (rmpv::Value::from("type"), rmpv::Value::from("<f4")),
        (
            rmpv::Value::from("shape"),
            rmpv::Value::Array(vec![rmpv::Value::Integer(1.into())]),
        ),
        (rmpv::Value::from("data"), rmpv::Value::Binary(vec![0; 4])),
    ]);
    let json_val = rmpv_to_response_json(value);
    assert_eq!(json_val["nd"], false);
    assert_eq!(json_val["type"], "<f4");
}

#[test]
fn test_f16_to_f32_basic() {
    let result = f16_to_f32(0x3C00); // f16 1.0
    assert!((result - 1.0).abs() < 1e-6);
    let result = f16_to_f32(0x0000); // f16 zero
    assert_eq!(result, 0.0);
    let result = f16_to_f32(0x8000); // f16 negative zero
    assert!(result.is_sign_negative());
    assert_eq!(result, -0.0f32);
}

#[test]
fn test_queue_result_single_item_msgpack_passthrough() {
    let payload = rmp_serde::to_vec(&json!({"embedding": [1.0, 2.0]})).unwrap();
    let result = publisher::WorkResult {
        work_item_id: "r1.0".to_string(),
        request_id: "r1".to_string(),
        item_index: 0,
        success: true,
        result_msgpack: payload.clone(),
        error: None,
        error_code: None,
        inference_ms: None,
        queue_ms: None,
        processing_ms: None,
        worker_id: None,
        tokenization_ms: None,
        postprocessing_ms: None,
        payload_fetch_ms: None,
        units: None,
        worker_direct: false,
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        retry_after_s: None,
    };
    let resp_body = result.result_msgpack.clone();
    assert_eq!(resp_body, payload);
}

#[test]
fn test_queue_result_single_item_json_decode() {
    let payload = rmp_serde::to_vec(&json!({"embedding": [1.0, 2.0]})).unwrap();
    let json_val: serde_json::Value = rmp_serde::from_slice(&payload).unwrap();
    let resp_body = serde_json::to_vec(&json_val).unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
    assert_eq!(parsed["embedding"][0], 1.0);
    assert_eq!(parsed["embedding"][1], 2.0);
}

#[test]
fn test_queue_result_multi_item_msgpack_decode() {
    let payload1 = rmp_serde::to_vec(&json!({"result": "a"})).unwrap();
    let payload2 = rmp_serde::to_vec(&json!({"result": "b"})).unwrap();
    let results = [
        publisher::WorkResult {
            work_item_id: "r1.0".to_string(),
            request_id: "r1".to_string(),
            item_index: 0,
            success: true,
            result_msgpack: payload1,
            error: None,
            error_code: None,
            inference_ms: None,
            queue_ms: None,
            processing_ms: None,
            worker_id: None,
            tokenization_ms: None,
            postprocessing_ms: None,
            payload_fetch_ms: None,
            units: None,
            worker_direct: false,
            executed_bundle_config_hash: None,
            execution_identity_sha256: None,
            execution_binding_sha256: None,
            retry_after_s: None,
        },
        publisher::WorkResult {
            work_item_id: "r1.1".to_string(),
            request_id: "r1".to_string(),
            item_index: 1,
            success: true,
            result_msgpack: payload2,
            error: None,
            error_code: None,
            inference_ms: None,
            queue_ms: None,
            processing_ms: None,
            worker_id: None,
            tokenization_ms: None,
            postprocessing_ms: None,
            payload_fetch_ms: None,
            units: None,
            worker_direct: false,
            executed_bundle_config_hash: None,
            execution_identity_sha256: None,
            execution_binding_sha256: None,
            retry_after_s: None,
        },
    ];
    let items: Vec<serde_json::Value> = results
        .iter()
        .map(|r| rmp_serde::from_slice(&r.result_msgpack).unwrap())
        .collect();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["result"], "a");
    assert_eq!(items[1]["result"], "b");
    let combined = json!({"items": items});
    let body = serde_json::to_vec(&combined).unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed["items"].as_array().unwrap().len(), 2);
}

/// End-to-end guard: build a msgpack payload the way a real
/// Python adapter process would (sentinel map with `data` as `Binary`),
/// decode via `rmp_serde::from_slice` → `rmpv_to_response_json`,
/// and check that bin data is decoded inline without byte-array
/// inflation. Non-numpy fields (`text`) must survive untouched.
#[test]
fn test_rmpv_to_response_json_from_real_msgpack_bytes() {
    use rmpv::Value as MsgValue;

    let f32_bytes: Vec<u8> = [1.0f32, 2.0, 3.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let payload = MsgValue::Map(vec![
        (
            MsgValue::String("embedding".into()),
            numpy_sentinel("<f4", &[3], f32_bytes),
        ),
        (
            MsgValue::String("text".into()),
            MsgValue::String("hello".into()),
        ),
    ]);

    let msgpack_bytes = rmp_serde::to_vec(&payload).unwrap();
    let decoded: rmpv::Value = rmp_serde::from_slice(&msgpack_bytes).unwrap();
    let json_val = rmpv_to_response_json(decoded);

    let arr = json_val["embedding"].as_array().unwrap();
    assert_eq!(arr.len(), 3);
    assert!((arr[0].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((arr[2].as_f64().unwrap() - 3.0).abs() < 1e-6);
    assert_eq!(json_val["text"], "hello");
}

/// The hot path fuses msgpack_numpy decode into the rmpv walk.
/// This test builds the exact shape Python adapter processes produce — a
/// map whose `data` field is an `rmpv::Value::Binary` blob —
/// and confirms the fused function decodes the dtype directly
/// from the byte slice, without ever materialising a
/// byte-per-`Number` intermediate.
#[test]
fn test_rmpv_to_response_json_decodes_numpy_binary_directly() {
    use rmpv::Value as MsgValue;

    let f32_bytes: Vec<u8> = [1.0f32, 2.0f32, 3.0f32]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let sentinel = MsgValue::Map(vec![
        (MsgValue::String("nd".into()), MsgValue::Boolean(true)),
        (
            MsgValue::String("type".into()),
            MsgValue::String("<f4".into()),
        ),
        (
            MsgValue::String("shape".into()),
            MsgValue::Array(vec![MsgValue::Integer(3.into())]),
        ),
        (MsgValue::String("data".into()), MsgValue::Binary(f32_bytes)),
    ]);
    let payload = MsgValue::Map(vec![
        (MsgValue::String("embedding".into()), sentinel),
        (
            MsgValue::String("text".into()),
            MsgValue::String("hello".into()),
        ),
    ]);

    let json_val = rmpv_to_response_json(payload);

    let arr = json_val["embedding"]
        .as_array()
        .expect("embedding should be a flat array");
    assert_eq!(arr.len(), 3);
    assert!((arr[0].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((arr[1].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert!((arr[2].as_f64().unwrap() - 3.0).abs() < 1e-6);
    assert_eq!(json_val["text"], "hello");
}

/// Some msgpack_numpy variants pack the dtype buffer as an ext
/// type instead of plain binary; the fused decode path treats
/// both identically.
#[test]
fn test_rmpv_to_response_json_decodes_numpy_ext_data() {
    use rmpv::Value as MsgValue;

    let f32_bytes: Vec<u8> = [0.25f32, 0.5f32]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let sentinel = MsgValue::Map(vec![
        (MsgValue::String("nd".into()), MsgValue::Boolean(true)),
        (
            MsgValue::String("type".into()),
            MsgValue::String("<f4".into()),
        ),
        (
            MsgValue::String("shape".into()),
            MsgValue::Array(vec![MsgValue::Integer(2.into())]),
        ),
        (
            MsgValue::String("data".into()),
            MsgValue::Ext(0x15, f32_bytes),
        ),
    ]);

    let arr = rmpv_to_response_json(sentinel)
        .as_array()
        .expect("ext data should decode to array")
        .clone();
    assert_eq!(arr.len(), 2);
    assert!((arr[0].as_f64().unwrap() - 0.25).abs() < 1e-6);
    assert!((arr[1].as_f64().unwrap() - 0.5).abs() < 1e-6);
}

/// Non-sentinel maps must pass through unchanged — no accidental
/// decode of user-defined maps that happen to include `"data"`.
#[test]
fn test_rmpv_to_response_json_passes_through_non_sentinel_maps() {
    use rmpv::Value as MsgValue;

    let map = MsgValue::Map(vec![
        (
            MsgValue::String("type".into()),
            MsgValue::String("user-data".into()),
        ),
        (
            MsgValue::String("data".into()),
            MsgValue::String("some value".into()),
        ),
    ]);

    let json_val = rmpv_to_response_json(map);
    assert_eq!(json_val["type"], "user-data");
    assert_eq!(json_val["data"], "some value");
}

/// Python msgpack sometimes emits binary keys (e.g. `b"nd"`,
/// `b"type"`) when the encoder is not in `strict_map_key=True`
/// mode. `rmpv_to_response_json` must still decode both the
/// sentinel (at the embedding level) and the surrounding map
/// keys back into string-keyed JSON.
#[test]
fn test_rmpv_to_response_json_handles_binary_map_keys() {
    use rmpv::Value as MsgValue;

    let map = MsgValue::Map(vec![(
        MsgValue::Binary(b"key".to_vec()),
        MsgValue::String("value".into()),
    )]);
    let json_val = rmpv_to_response_json(map);
    assert_eq!(json_val["key"], "value");
}

// ── resolve_effective_pool (scale-from-zero decision) ──────────
//
// These tests guard the contract that route resolution returns
// `Provisioning` whenever no healthy worker is registered for
// `(bundle, gpu)` — regardless of whether the caller sent an
// `X-SIE-MACHINE-PROFILE` header. An earlier regression gated the
// provisioning branch on `!gpu.is_empty()`, so default-routing cold
// starts fell through to a `"default"` pool publish and hung.

use crate::types::worker::{GpuStatus, ModelStatus, WorkerStatusMessage};
use std::time::Duration as StdDuration;

fn pool_registry() -> WorkerRegistry {
    WorkerRegistry::new(StdDuration::from_secs(30), None)
}

fn worker_msg(bundle: &str, gpu: &str, pool: &str) -> WorkerStatusMessage {
    WorkerStatusMessage {
        supports_execution_authority_v1: false,
        supports_numerical_admission_v1: false,
        supports_numerical_admission_subject_v1: false,
        name: "worker-1".into(),
        ready: true,
        gpu_count: 1,
        total_gpu_slots: None,
        ready_gpu_slots: None,
        machine_profile: gpu.into(),
        pool_name: pool.into(),
        bundle: bundle.into(),
        bundle_config_hash: "abc".into(),
        loaded_models: vec![],
        loading_models: Vec::new(),
        models: vec![ModelStatus { queue_depth: 0 }],
        gpus: vec![GpuStatus {
            memory_used_bytes: 0,
            memory_total_bytes: 4000,
        }],
        queue_depth: None,
        pending_cost: None,
        inflight_batches: None,
        memory_used_bytes: None,
        memory_total_bytes: None,
        saturated: false,
        terminated: false,
        numerical_process_inventory: None,
        unsupported_models: Vec::new(),
    }
}

async fn sync_static_queue_pool(pm: &PoolManager, name: &str, profile: &str) {
    let mut gpus = std::collections::HashMap::new();
    gpus.insert(profile.to_string(), 0);
    pm.sync_static_pools(&[crate::types::pool::PoolSpec {
        name: name.to_string(),
        queue_pool: name.to_string(),
        bundle: None,
        gpus,
        gpu_caps: std::collections::HashMap::new(),
        ttl_seconds: None,
        minimum_worker_count: 0,
        pinned_models: Vec::new(),
    }])
    .await
    .unwrap();
}

fn route(pool: &str, gpu: &str) -> PoolResolution {
    PoolResolution::Route(QueueRoute {
        pool_name: pool.to_string(),
        machine_profile: gpu.to_string(),
    })
}

#[tokio::test]
async fn test_resolve_effective_pool_returns_provisioning_when_empty_and_no_gpu() {
    // No workers at all. Caller sends no `X-SIE-MACHINE-PROFILE`.
    // Before the fix this returned `Pool("default")` and the gateway
    // published to a nonexistent consumer. After the fix we emit
    // `Provisioning` so the caller returns its surface-specific
    // provisioning response and records pending demand for KEDA.
    let reg = pool_registry();
    let out = resolve_effective_pool(&reg, None, "default", "", "", "").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    // No GPU expressed → exact_gpu_match is definitionally false.
    assert!(!out.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_returns_provisioning_when_no_gpu_match() {
    // Worker exists but for a different GPU and a different bundle.
    // Nothing matches → provision.
    let reg = pool_registry();
    reg.update_worker("http://w1:8080", worker_msg("default", "a100", "pool-a"))
        .await;
    let out = resolve_effective_pool(&reg, None, "premium", "l4", "", "").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert!(!out.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_ignores_isolated_pool_when_unpinned() {
    // Bare `gpu` traffic belongs to the default pool. A healthy
    // worker in a caller-created isolation pool must not receive
    // unpinned traffic just because it matches `(bundle, gpu)`.
    let reg = pool_registry();
    reg.update_worker(
        "http://w1:8080",
        worker_msg("default", "l4-spot", "eval-l4"),
    )
    .await;

    let out = resolve_effective_pool(&reg, None, "default", "l4-spot", "", "").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert!(!out.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_provisions_when_gpu_mismatch() {
    // Client pinned `l4` but the cluster only has an `a100` worker on
    // the same bundle. Machine profile is now part of the queue lane, so
    // the gateway must return provisioning for the exact cold lane rather
    // than silently routing to a different profile.
    let reg = pool_registry();
    reg.update_worker("http://w1:8080", worker_msg("default", "a100", "default"))
        .await;
    let pm = PoolManager::new(vec!["l4".into(), "a100".into()]);
    let out = resolve_effective_pool(&reg, Some(&pm), "default", "l4", "", "").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert!(!out.exact_gpu_match);
    assert_eq!(out.pending_demand_profiles, vec!["l4".to_string()]);
}

#[tokio::test]
async fn test_resolve_effective_pool_lowercases_explicit_gpu_pending_demand_profiles() {
    // KEDA ScaledObject queries use lowercased machine_profile labels. Keep
    // explicit-GPU cold demand on that same label shape even when callers or
    // profile aliases pass mixed-case values through routing.
    let reg = pool_registry();
    let pm = PoolManager::new(vec!["RTX6000".into()]);

    let default_pool = resolve_effective_pool(&reg, Some(&pm), "sglang", "RTX6000", "", "").await;
    assert_eq!(default_pool.resolution, PoolResolution::Provisioning);
    assert_eq!(
        default_pool.pending_demand_profiles,
        vec!["rtx6000".to_string()]
    );

    let mut gpus = std::collections::HashMap::new();
    gpus.insert("RTX6000".to_string(), 0);
    pm.create_pool("tenant-a", gpus, None, None, 0, vec![])
        .await
        .unwrap();
    let pinned_pool =
        resolve_effective_pool(&reg, Some(&pm), "sglang", "RTX6000", "tenant-a", "").await;
    assert_eq!(pinned_pool.resolution, PoolResolution::Provisioning);
    assert_eq!(
        pinned_pool.pending_demand_profiles,
        vec!["rtx6000".to_string()]
    );
}

#[tokio::test]
async fn test_resolve_effective_pool_returns_pool_when_worker_matches_no_gpu() {
    // Common default-routing flow: no GPU header, one worker on the
    // requested bundle → route to its pool directly (no provisioning error).
    let reg = pool_registry();
    reg.update_worker(
        "http://w1:8080",
        worker_msg("default", "l4-spot", "default"),
    )
    .await;
    let out = resolve_effective_pool(&reg, None, "default", "", "", "").await;
    assert_eq!(out.resolution, route("default", "l4-spot"));
    // No GPU preference → no demand tracking applicable.
    assert!(!out.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_reports_exact_gpu_match_when_tuple_exists() {
    // Exact (bundle, gpu) worker exists → `exact_gpu_match` is
    // `true` and the caller skips the demand-tracking write.
    let reg = pool_registry();
    reg.update_worker(
        "http://w1:8080",
        worker_msg("default", "l4-spot", "default"),
    )
    .await;
    let out = resolve_effective_pool(&reg, None, "default", "l4-spot", "", "").await;
    assert_eq!(out.resolution, route("default", "l4-spot"));
    assert!(out.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_honours_explicit_pool_name() {
    // Caller pinned only a pool. The new subject shape also needs a
    // concrete machine-profile token, so an empty registry cannot be
    // published to safely.
    let reg = pool_registry();
    let out = resolve_effective_pool(&reg, None, "default", "", "my-bench", "").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert!(!out.exact_gpu_match);
    assert!(out.pending_demand_profiles.is_empty());
}

#[tokio::test]
async fn test_resolve_effective_pool_unknown_api_pool_fails_closed() {
    let reg = pool_registry();
    reg.update_worker(
        "http://w1:8080",
        worker_msg("default", "l4-spot", "customer-acme"),
    )
    .await;
    let pm = PoolManager::new(vec!["l4-spot".into()]);

    let out =
        resolve_effective_pool(&reg, Some(&pm), "default", "l4-spot", "customer-acme", "").await;

    assert_eq!(
        out.resolution,
        PoolResolution::PoolNotFound("customer-acme".to_string())
    );
    assert_eq!(out.admission_pool, "customer-acme");
    assert_eq!(out.demand_pool, DEFAULT_POOL_NAME);
    assert!(out.pending_demand_profiles.is_empty());
    assert!(!out.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_infers_cold_profile_from_single_profile_pool() {
    // A tenant pool with exactly one configured machine profile can scale
    // from a pool-only request: the gateway still returns provisioning, but
    // pending_demand gets the concrete profile label KEDA queries.
    let reg = pool_registry();
    let pm = PoolManager::new(vec!["l4".into()]);
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4".to_string(), 0);
    pm.create_pool("my-bench", gpus, None, None, 0, vec![])
        .await
        .unwrap();

    let out = resolve_effective_pool(&reg, Some(&pm), "default", "", "my-bench", "").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert!(!out.exact_gpu_match);
    assert_eq!(out.pending_demand_profiles, vec!["l4".to_string()]);
}

#[tokio::test]
async fn test_resolve_effective_pool_fans_out_demand_across_ambiguous_pool_profiles() {
    // A pool-only cold request cannot name one profile of a multi-profile
    // pool, so demand fans out to every profile (sorted) — each candidate
    // cold lane can then scale from zero and a capable one serves the work.
    let reg = pool_registry();
    let pm = PoolManager::new(vec!["l4".into(), "a100".into()]);
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4".to_string(), 0);
    gpus.insert("a100".to_string(), 0);
    pm.create_pool("my-bench", gpus, None, None, 0, vec![])
        .await
        .unwrap();

    let out = resolve_effective_pool(&reg, Some(&pm), "default", "", "my-bench", "").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert!(!out.exact_gpu_match);
    assert_eq!(
        out.pending_demand_profiles,
        vec!["a100".to_string(), "l4".to_string()]
    );
}

#[tokio::test]
async fn test_resolve_effective_pool_fans_out_default_pool_demand_when_gpu_agnostic() {
    // The scale-from-zero case from issue 1681: an unpinned, gpu-agnostic
    // request for a bundle the multi-profile default pool serves. The
    // default pool is implicit, so its cold lanes are the cluster's
    // configured profiles; with no worker yet, demand fans out to each so
    // every candidate lane can scale from zero and a capable one comes up.
    let reg = pool_registry();
    let pm = PoolManager::new(vec!["RTX6000".into(), "l4".into()]);

    let out = resolve_effective_pool(&reg, Some(&pm), "sglang", "", "", "").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert!(!out.exact_gpu_match);
    // Sorted + lowercased to match the KEDA machine_profile labels.
    assert_eq!(
        out.pending_demand_profiles,
        vec!["l4".to_string(), "rtx6000".to_string()]
    );
}

#[tokio::test]
async fn test_resolve_effective_pool_provisions_explicit_pool_when_only_other_pool_exists() {
    // Explicit pool + GPU names a cold lane. A default or unrelated
    // isolation worker cannot consume the pinned pool's stream, so the
    // gateway must return a retryable provisioning error instead of
    // publishing to a lane with no active consumer.
    let reg = pool_registry();
    reg.update_worker("http://w1:8080", worker_msg("default", "l4-spot", "pool-a"))
        .await;
    let pm = PoolManager::new(vec!["l4-spot".into()]);
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4-spot".to_string(), 0);
    pm.create_pool("my-bench", gpus, None, None, 0, vec![])
        .await
        .unwrap();
    let out = resolve_effective_pool(&reg, Some(&pm), "default", "l4-spot", "my-bench", "").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert!(!out.exact_gpu_match);
    assert_eq!(out.pending_demand_profiles, vec!["l4-spot".to_string()]);
}

#[tokio::test]
async fn test_resolve_effective_pool_pinned_pool_reports_match_inside_same_pool() {
    let reg = pool_registry();
    reg.update_worker(
        "http://w1:8080",
        worker_msg("default", "l4-spot", "my-bench"),
    )
    .await;
    let out = resolve_effective_pool(&reg, None, "default", "l4-spot", "my-bench", "").await;
    assert_eq!(out.resolution, route("my-bench", "l4-spot"));
    assert!(out.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_api_pool_routes_to_default_backing_queue() {
    let reg = pool_registry();
    reg.update_worker(
        "http://w1:8080",
        worker_msg("default", "l4-spot", DEFAULT_POOL_NAME),
    )
    .await;
    let pm = PoolManager::new(vec!["l4-spot".into()]);
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4-spot".to_string(), 1);
    pm.create_pool("my-bench", gpus, None, None, 0, vec![])
        .await
        .unwrap();

    let out = resolve_effective_pool(&reg, Some(&pm), "default", "l4-spot", "my-bench", "").await;
    assert_eq!(out.resolution, route(DEFAULT_POOL_NAME, "l4-spot"));
    assert_eq!(out.admission_pool, "my-bench");
    assert_eq!(out.demand_pool, DEFAULT_POOL_NAME);
    assert!(out.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_pool_only_respects_single_profile_api_pool() {
    let reg = pool_registry();
    reg.update_worker(
        "http://w1:8080",
        worker_msg("default", "a100", DEFAULT_POOL_NAME),
    )
    .await;
    let pm = PoolManager::new(vec!["l4".into(), "a100".into()]);
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4".to_string(), 1);
    pm.create_pool("tenant-l4", gpus, None, None, 0, vec![])
        .await
        .unwrap();

    let out = resolve_effective_pool(&reg, Some(&pm), "default", "", "tenant-l4", "").await;

    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert_eq!(out.admission_pool, "tenant-l4");
    assert_eq!(out.demand_pool, DEFAULT_POOL_NAME);
    assert_eq!(out.pending_demand_profiles, vec!["l4".to_string()]);
}

#[tokio::test]
async fn test_resolve_effective_pool_api_pool_routes_to_custom_backing_queue() {
    let reg = pool_registry();
    reg.update_worker(
        "http://w1:8080",
        worker_msg("default", "l4-spot", "customer-queue"),
    )
    .await;
    let pm = PoolManager::new(vec!["l4-spot".into()]);
    sync_static_queue_pool(&pm, "customer-queue", "l4-spot").await;
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4-spot".to_string(), 1);
    pm.create_pool_with_caps_on_queue(
        "tenant-a",
        "customer-queue",
        gpus,
        std::collections::HashMap::new(),
        None,
        None,
        0,
        vec![],
    )
    .await
    .unwrap();

    let out = resolve_effective_pool(&reg, Some(&pm), "default", "l4-spot", "tenant-a", "").await;
    assert_eq!(out.resolution, route("customer-queue", "l4-spot"));
    assert_eq!(out.admission_pool, "tenant-a");
    assert_eq!(out.demand_pool, "customer-queue");
    assert!(out.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_api_pool_uses_custom_backing_queue_for_cold_demand() {
    let reg = pool_registry();
    let pm = PoolManager::new(vec!["l4-spot".into()]);
    sync_static_queue_pool(&pm, "customer-queue", "l4-spot").await;
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4-spot".to_string(), 1);
    pm.create_pool_with_caps_on_queue(
        "tenant-a",
        "customer-queue",
        gpus,
        std::collections::HashMap::new(),
        None,
        None,
        0,
        vec![],
    )
    .await
    .unwrap();

    let out = resolve_effective_pool(&reg, Some(&pm), "default", "l4-spot", "tenant-a", "").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert_eq!(out.admission_pool, "tenant-a");
    assert_eq!(out.demand_pool, "customer-queue");
    assert_eq!(out.pending_demand_profiles, vec!["l4-spot".to_string()]);
    assert!(!out.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_pinned_pool_with_missing_gpu_tuple_reports_no_match() {
    // Caller pinned a pool AND expressed a GPU preference, but no
    // worker matches the exact tuple. Return provisioning and record
    // demand for KEDA instead of publishing into a cold stream.
    let reg = pool_registry();
    reg.update_worker("http://w1:8080", worker_msg("default", "a100", "pool-a"))
        .await;
    let pm = PoolManager::new(vec!["l4".into(), "a100".into()]);
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4".to_string(), 0);
    pm.create_pool("my-bench", gpus, None, None, 0, vec![])
        .await
        .unwrap();
    let out = resolve_effective_pool(&reg, Some(&pm), "default", "l4", "my-bench", "").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert!(!out.exact_gpu_match);
    assert_eq!(out.pending_demand_profiles, vec!["l4".to_string()]);
}

#[tokio::test]
async fn test_resolve_effective_pool_provisions_when_hash_is_stale() {
    let reg = pool_registry();
    reg.update_worker(
        "http://w1:8080",
        worker_msg("default", "l4-spot", "default"),
    )
    .await;
    let out = resolve_effective_pool(&reg, None, "default", "l4-spot", "", "new-hash").await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert!(!out.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_provisions_a_model_its_lane_cannot_serve() {
    let reg = pool_registry();
    let mut earlier = worker_msg("default", "l4-spot", "default");
    earlier.bundle_config_hash = "h1".into();
    earlier.unsupported_models = vec!["org/new-family".into()];
    reg.update_worker("http://w1:8080", earlier).await;

    let served =
        resolve_effective_pool_for_model(&reg, None, "default", "", "", "h1", "BAAI/bge-m3").await;
    assert!(matches!(served.resolution, PoolResolution::Route(_)));

    let excluded = resolve_effective_pool_for_model(
        &reg,
        None,
        "default",
        "l4-spot",
        "",
        "h1",
        "org/new-family",
    )
    .await;
    assert_eq!(excluded.resolution, PoolResolution::Provisioning);
    assert!(!excluded.exact_gpu_match);
}

#[tokio::test]
async fn test_resolve_effective_pool_pinned_pool_provisions_when_hash_mismatch() {
    let reg = pool_registry();
    reg.update_worker(
        "http://w1:8080",
        worker_msg("default", "l4-spot", "default"),
    )
    .await;
    let pm = PoolManager::new(vec!["l4-spot".into()]);
    let mut gpus = std::collections::HashMap::new();
    gpus.insert("l4-spot".to_string(), 0);
    pm.create_pool("my-bench", gpus, None, None, 0, vec![])
        .await
        .unwrap();
    let out = resolve_effective_pool(
        &reg,
        Some(&pm),
        "default",
        "l4-spot",
        "my-bench",
        "new-hash",
    )
    .await;
    assert_eq!(out.resolution, PoolResolution::Provisioning);
    assert!(!out.exact_gpu_match);
    assert_eq!(out.pending_demand_profiles, vec!["l4-spot".to_string()]);
}

// ── grammar routing: dispatch vs display model ─────────────────
//
// The chat (`proxy_chat`) and native generate (`queue_mode_proxy`)
// handlers route a grammar-constrained request to the model's declared
// `:no-spec` `grammar_profile` variant for DISPATCH (NATS subject + work
// item) while keeping the requested base id for DISPLAY (response body,
// `record_generation_success`, audit log). Both read
// `info_extras.grammar_profile` off the resolved model, then call
// `route_grammar_to_profile`. These tests exercise that exact composition
// against a live `ModelRegistry`, one level above the
// `ModelRegistry::grammar_route_variant` unit test (which checks the
// registry lookup in isolation). A full handler call cannot observe the
// dispatch id — it is internal to the NATS publish, which the queue-only
// gateway skips when `work_publisher` is `None`.

/// An empty `ModelRegistry` with a `default` bundle advertising the
/// `sentence_transformer` adapter — callers add their model configs. The
/// temp dirs are read at construction only, so they can drop here.
fn empty_registry() -> crate::state::model_registry::ModelRegistry {
    let bundles_dir = tempfile::TempDir::new().unwrap();
    let models_dir = tempfile::TempDir::new().unwrap();
    std::fs::write(
        bundles_dir.path().join("default.yaml"),
        "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
    )
    .unwrap();
    crate::state::model_registry::ModelRegistry::new(bundles_dir.path(), models_dir.path(), true)
}

#[tokio::test]
async fn non_streaming_model_rejects_stream_with_exact_parameter() {
    use crate::types::model::{ModelConfig, ProfileConfig};

    let registry = empty_registry();
    let profiles = [(
        "default".to_string(),
        ProfileConfig {
            kv_budget_tokens: None,
            max_output_tokens: None,
            grammar_profile: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            adapter_path: Some("sie_server.adapters.sentence_transformer:Adapter".to_string()),
            max_batch_tokens: Some(4096),
            compute_precision: None,
            adapter_options: None,
            extends: None,
        },
    )]
    .into_iter()
    .collect();
    let tasks =
        serde_saphyr::from_str("generate:\n  capabilities:\n    streaming: false\n").unwrap();
    registry
        .add_model_config(ModelConfig {
            name: "org/buffered".to_string(),
            hf_revision: None,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool: None,
            profiles,
            inputs: None,
            max_sequence_length: None,
            tasks: Some(tasks),
        })
        .unwrap();

    let response = unsupported_streaming_response(&registry, "org/buffered", "org/buffered", true)
        .expect("streaming must be rejected");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["error"]["code"], oai_code::UNSUPPORTED_FIELD);
    assert_eq!(value["error"]["param"], "stream");
    assert!(
        unsupported_streaming_response(&registry, "org/buffered", "org/buffered", false,).is_none()
    );
}

fn grammar_routed_registry() -> crate::state::model_registry::ModelRegistry {
    use crate::types::model::{ModelConfig, ProfileConfig};
    use std::collections::HashMap as StdHashMap;

    let registry = empty_registry();
    let mk = || ProfileConfig {
        kv_budget_tokens: None,
        max_output_tokens: None,
        grammar_profile: None,
        chat_template_kwargs: None,
        reasoning_effort: None,
        adapter_path: Some("sie_server.adapters.sentence_transformer:Adapter".to_string()),
        max_batch_tokens: Some(4096),
        compute_precision: None,
        adapter_options: None,
        extends: None,
    };
    let mut profiles = StdHashMap::new();
    profiles.insert("default".to_string(), mk());
    // A non-`default` profile expands into the `org/g:no-spec` variant
    // entry that grammar routing dispatches to.
    let mut no_spec = mk();
    no_spec.adapter_options = Some(serde_json::json!({
        "loadtime": {"speculative": {"enabled": false}},
    }));
    profiles.insert("no-spec".to_string(), no_spec);
    // `tasks.generate.grammar_profile: no-spec` is what surfaces on
    // `info_extras.grammar_profile` — the field the handlers read.
    let tasks: serde_json::Value = serde_saphyr::from_str(
        "generate:\n  grammar_profile: no-spec\n  capabilities:\n    grammar: [json_schema]\n",
    )
    .unwrap();
    registry
        .add_model_config(ModelConfig {
            name: "org/g".to_string(),
            hf_revision: None,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool: None,
            profiles,
            inputs: None,
            max_sequence_length: None,
            tasks: Some(tasks),
        })
        .unwrap();
    registry
}

/// Mirror the handler routing step: route the requested model in place.
/// The variant is resolved off the base model inside
/// `route_grammar_to_profile`. Returns `(display_id, dispatch_id)`.
fn route_like_handler(
    registry: &crate::state::model_registry::ModelRegistry,
    requested: &str,
) -> (String, String) {
    let display = requested.to_string();
    let mut dispatch = display.clone();
    route_grammar_to_profile(registry, &mut dispatch).expect("grammar route resolves");
    (display, dispatch)
}

#[test]
fn test_grammar_request_dispatches_variant_display_stays_base() {
    let registry = grammar_routed_registry();
    // Precondition: the declared profile surfaces for the handlers to read.
    assert_eq!(
        registry
            .get_model_info("org/g")
            .and_then(|m| m.info_extras.grammar_profile.clone())
            .as_deref(),
        Some("no-spec"),
    );

    let (display, dispatch) = route_like_handler(&registry, "org/g");
    // DISPATCH id is rewritten to the `:no-spec` variant; the DISPLAY id
    // (response body / metrics / audit) stays the requested base model.
    assert_eq!(dispatch, "org/g:no-spec");
    assert_eq!(display, "org/g");
}

#[test]
fn test_grammar_request_on_variant_id_does_not_double_route() {
    // A request that already names the variant must not re-route to
    // `org/g:no-spec:no-spec`: the variant entry clears its own
    // `grammar_profile` routing hint, so display == dispatch.
    let registry = grammar_routed_registry();
    let (display, dispatch) = route_like_handler(&registry, "org/g:no-spec");
    assert_eq!(dispatch, "org/g:no-spec");
    assert_eq!(display, "org/g:no-spec");
}

#[test]
fn test_non_grammar_model_keeps_base_dispatch() {
    // A model that declares no `grammar_profile` never rewrites: the
    // dispatch id equals the display id.
    use crate::types::model::{ModelConfig, ProfileConfig};
    use std::collections::HashMap as StdHashMap;

    let registry = grammar_routed_registry();
    let mut profiles = StdHashMap::new();
    profiles.insert(
        "default".to_string(),
        ProfileConfig {
            kv_budget_tokens: None,
            max_output_tokens: None,
            grammar_profile: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            adapter_path: Some("sie_server.adapters.sentence_transformer:Adapter".to_string()),
            max_batch_tokens: Some(4096),
            compute_precision: None,
            adapter_options: None,
            extends: None,
        },
    );
    registry
        .add_model_config(ModelConfig {
            name: "org/plain".to_string(),
            hf_revision: None,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool: None,
            profiles,
            inputs: None,
            max_sequence_length: None,
            tasks: None,
        })
        .unwrap();

    let (display, dispatch) = route_like_handler(&registry, "org/plain");
    assert_eq!(dispatch, "org/plain");
    assert_eq!(display, "org/plain");
}

#[test]
fn test_grammar_gate_validates_against_narrowed_variant_adapters() {
    // The gate-ordering fix routes a grammar request to the `:no-spec`
    // variant BEFORE the LoRA gate runs, so the gate validates against the
    // variant's *narrowed* per-profile allow-list, not the base. Here the
    // `default` profile serves adapter `a1` and `no-spec` serves `a2`. A
    // grammar request dispatches to `org/g2:no-spec`, whose allow-list must
    // REJECT `a1` (served only by the base default profile) and accept `a2`.
    // Gating the base — the pre-fix behaviour — would wrongly accept `a1`.
    use crate::types::model::{ModelConfig, ProfileConfig};
    use std::collections::HashMap as StdHashMap;

    let registry = empty_registry();
    let default_profile = ProfileConfig {
        kv_budget_tokens: None,
        max_output_tokens: None,
        grammar_profile: None,
        chat_template_kwargs: None,
        reasoning_effort: None,
        adapter_path: Some("sie_server.adapters.sentence_transformer:Adapter".to_string()),
        max_batch_tokens: Some(4096),
        compute_precision: None,
        adapter_options: Some(serde_json::json!({
            "loadtime": { "lora_paths": { "a1": "org/a1" } }
        })),
        extends: None,
    };
    let nospec_profile = ProfileConfig {
        kv_budget_tokens: None,
        max_output_tokens: None,
        grammar_profile: None,
        chat_template_kwargs: None,
        reasoning_effort: None,
        adapter_path: Some("sie_server.adapters.sentence_transformer:Adapter".to_string()),
        max_batch_tokens: Some(4096),
        compute_precision: None,
        adapter_options: Some(serde_json::json!({
            "loadtime": {
                "lora_paths": { "a2": "org/a2" },
                "speculative": { "enabled": false }
            }
        })),
        extends: None,
    };
    let mut profiles = StdHashMap::new();
    profiles.insert("default".to_string(), default_profile);
    profiles.insert("no-spec".to_string(), nospec_profile);
    let tasks: serde_json::Value =
        serde_saphyr::from_str("generate:\n  grammar_profile: no-spec\n").unwrap();
    registry
        .add_model_config(ModelConfig {
            name: "org/g2".to_string(),
            hf_revision: None,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool: None,
            profiles,
            inputs: None,
            max_sequence_length: None,
            tasks: Some(tasks),
        })
        .unwrap();

    let (display, dispatch) = route_like_handler(&registry, "org/g2");
    assert_eq!(display, "org/g2");
    assert_eq!(dispatch, "org/g2:no-spec");

    let base_info = registry.get_model_info(&display).unwrap();
    let variant_info = registry.get_model_info(&dispatch).unwrap();
    // Base default profile serves `a1` — gating the base would accept it.
    assert!(matches!(
        validate_lora_for_profile(&base_info, "default", "a1"),
        LoraValidation::Ok
    ));
    // The routed variant's narrowed allow-list rejects `a1`, accepts `a2`.
    assert!(matches!(
        validate_lora_for_profile(&variant_info, "default", "a1"),
        LoraValidation::UnknownAdapter
    ));
    assert!(matches!(
        validate_lora_for_profile(&variant_info, "default", "a2"),
        LoraValidation::Ok
    ));
}

/// A model whose declared `grammar_profile: ghost` names a profile that is
/// not defined, so no `org/g3:ghost` variant entry is minted.
fn ghost_grammar_registry() -> crate::state::model_registry::ModelRegistry {
    use crate::types::model::{ModelConfig, ProfileConfig};
    use std::collections::HashMap as StdHashMap;

    let registry = empty_registry();
    let mut profiles = StdHashMap::new();
    profiles.insert(
        "default".to_string(),
        ProfileConfig {
            kv_budget_tokens: None,
            max_output_tokens: None,
            grammar_profile: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            adapter_path: Some("sie_server.adapters.sentence_transformer:Adapter".to_string()),
            max_batch_tokens: Some(4096),
            compute_precision: None,
            adapter_options: None,
            extends: None,
        },
    );
    let tasks: serde_json::Value = serde_saphyr::from_str(
        "generate:\n  grammar_profile: ghost\n  capabilities:\n    grammar: [json_schema]\n",
    )
    .unwrap();
    registry
        .add_model_config(ModelConfig {
            name: "org/g3".to_string(),
            hf_revision: None,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool: None,
            profiles,
            inputs: None,
            max_sequence_length: None,
            tasks: Some(tasks),
        })
        .unwrap();
    registry
}

#[test]
fn test_grammar_variant_absent_rejects_instead_of_serving_base() {
    // Safety contract: a declared `grammar_profile` whose variant is not in
    // the registry is refused, because the requested profile does not
    // honour the grammar backend.
    let registry = ghost_grammar_registry();

    // The declared (but undefined) profile is still surfaced...
    assert_eq!(
        registry
            .get_model_info("org/g3")
            .and_then(|m| m.info_extras.grammar_profile.clone())
            .as_deref(),
        Some("ghost"),
    );
    // ...and routing refuses because `org/g3:ghost` does not exist. The
    // dispatch id is left untouched.
    let mut dispatch = "org/g3".to_string();
    let unavailable = route_grammar_to_profile(&registry, &mut dispatch)
        .expect_err("a missing grammar-safe variant must not serve the grammar");
    assert_eq!(unavailable.grammar_profile, "ghost");
    assert_eq!(dispatch, "org/g3");
}

#[tokio::test]
async fn test_grammar_variant_absent_rejects_native_and_chat_requests() {
    let pool_manager = Arc::new(PoolManager::new(vec!["l4".to_string()]));
    pool_manager.create_default_pool().await;
    let mut state = admission_test_state(pool_manager);
    state.model_registry = Arc::new(ghost_grammar_registry());
    let probe = Arc::new(GenerationTargetProbe::default());
    state.work_publisher = Some(probe.clone());
    let state = Arc::new(state);

    let native = proxy_request(
        State(Arc::clone(&state)),
        json_request(
            "/v1/generate/org%2Fg3",
            serde_json::json!({
                "prompt": "hello",
                "max_new_tokens": 4,
                "grammar": {"json_schema": {"type": "object"}}
            }),
        ),
        "generate",
    )
    .await;
    let chat = proxy_chat(
        State(Arc::clone(&state)),
        json_request(
            "/v1/chat/completions",
            serde_json::json!({
                "model": "org/g3",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "schema": {"type": "object"}}
                }
            }),
        ),
    )
    .await;

    for (response, param) in [(native, "grammar"), (chat, "response_format")] {
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{param}");
        let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            value["error"]["code"],
            oai_code::UNSUPPORTED_FIELD,
            "{param}"
        );
        assert_eq!(value["error"]["param"], param);
        assert!(
            value["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("'ghost'")),
            "{value}"
        );
    }
    assert_eq!(probe.target_count(), 0);
}

// ── /v1/chat/completions parsing + body composition ────────────

fn _chat_body_min(model: &str) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_completion_tokens": 32,
    })
}

fn _expect_chat_ok(body: serde_json::Value) -> ChatRequestParams {
    match chat_params_from_json(&body) {
        ChatParamsResult::Ok(p) => p,
        ChatParamsResult::Err(resp) => {
            panic!("expected Ok, got error response: {:?}", resp.status())
        }
    }
}

async fn _expect_chat_err(body: serde_json::Value) -> serde_json::Value {
    let resp = match chat_params_from_json(&body) {
        ChatParamsResult::Ok(_) => panic!("expected Err, got Ok"),
        ChatParamsResult::Err(r) => r,
    };
    let body = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .expect("read body");
    serde_json::from_slice(&body).expect("body is JSON")
}

#[test]
fn test_chat_params_from_json_happy_path() {
    let p = _expect_chat_ok(_chat_body_min("Qwen/Qwen3-4B-Instruct-2507"));
    assert_eq!(p.model, "Qwen/Qwen3-4B-Instruct-2507");
    assert_eq!(p.messages.len(), 1);
    assert_eq!(p.messages[0].role, "user");
    assert_eq!(p.messages[0].content, "Hi");
    assert_eq!(p.max_new_tokens, 32);
}

// ── tools: strict function tools and forced tool_choice route like grammars ──

fn _chat_body_with_tool(strict: serde_json::Value) -> serde_json::Value {
    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([{
        "type": "function",
        "function": {
            "name": "search",
            "strict": strict,
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    }]);
    body
}

#[test]
fn test_chat_tools_require_grammar_for_strict_tools_and_forced_choices() {
    let cases = [
        (serde_json::json!(true), None, true),
        (
            serde_json::json!(true),
            Some(serde_json::json!("auto")),
            true,
        ),
        (
            serde_json::json!(true),
            Some(serde_json::json!("none")),
            false,
        ),
        (serde_json::json!(false), None, false),
        (
            serde_json::json!(false),
            Some(serde_json::json!("auto")),
            false,
        ),
        (
            serde_json::json!(false),
            Some(serde_json::json!("required")),
            true,
        ),
        (
            serde_json::Value::Null,
            Some(serde_json::json!({"type": "function", "function": {"name": "search"}})),
            true,
        ),
    ];
    for (strict, tool_choice, expected) in cases {
        let mut body = _chat_body_with_tool(strict.clone());
        if let Some(choice) = tool_choice.clone() {
            body["tool_choice"] = choice;
        }
        let params = _expect_chat_ok(body);
        assert_eq!(
            params.tools_require_grammar(),
            expected,
            "strict={strict} tool_choice={tool_choice:?}"
        );
        assert_eq!(params.constrains_decoding(), expected);
    }
    assert!(!_expect_chat_ok(_chat_body_min("m")).constrains_decoding());
}

#[tokio::test]
async fn test_chat_tools_strict_must_be_boolean() {
    let err = _expect_chat_err(_chat_body_with_tool(serde_json::json!("yes"))).await;
    assert_eq!(err["error"]["param"], "tools[0].function.strict");
    assert_eq!(err["error"]["code"], oai_code::INVALID_REQUEST);
}

// ── schema_in_prompt: json_schema response formats shown to the model ──

#[test]
fn test_chat_schema_in_prompt_is_forwarded_and_defaults_to_the_profile() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({
        "type": "json_schema",
        "json_schema": {"name": "cvss", "schema": {"type": "object", "properties": {
            "weakness": {"type": "string", "enum": ["cross-site scripting", "SQL injection"]}
        }}},
    });
    let default = _expect_chat_ok(body.clone()).into_work_params();
    let generate = default.generate.expect("generate params");
    assert_eq!(generate.schema_in_prompt, None);
    assert!(matches!(
        generate.grammar,
        Some(publisher::GrammarSpec::JsonSchema { .. })
    ));
    let wire = serde_json::to_value(&generate).unwrap();
    assert!(wire.get("schema_in_prompt").is_none());

    for (value, expected) in [
        (serde_json::json!(false), Some(false)),
        (serde_json::json!(true), Some(true)),
        (serde_json::Value::Null, None),
    ] {
        body["schema_in_prompt"] = value;
        let generate = _expect_chat_ok(body.clone())
            .into_work_params()
            .generate
            .expect("generate params");
        assert_eq!(generate.schema_in_prompt, expected);
    }
    body["schema_in_prompt"] = serde_json::json!(false);
    let generate = _expect_chat_ok(body).into_work_params().generate.unwrap();
    let wire = serde_json::to_value(&generate).unwrap();
    assert_eq!(wire["schema_in_prompt"], serde_json::json!(false));
}

#[tokio::test]
async fn test_chat_schema_in_prompt_must_be_a_boolean() {
    let mut body = _chat_body_min("m");
    body["schema_in_prompt"] = serde_json::json!("no");
    let err = _expect_chat_err(body).await;
    assert_eq!(err["error"]["param"], "schema_in_prompt");
    assert_eq!(err["error"]["code"], "invalid_request");
}

// ── include_reasoning: public reasoning on chat completions ──

#[test]
fn test_chat_include_reasoning_is_forwarded_and_defaults_to_private() {
    let mut body = _chat_body_min("m");
    let generate = _expect_chat_ok(body.clone())
        .into_work_params()
        .generate
        .expect("generate params");
    assert_eq!(generate.include_reasoning, None);
    let wire = serde_json::to_value(&generate).unwrap();
    assert!(wire.get("include_reasoning").is_none());

    for (value, expected) in [
        (serde_json::json!(true), Some(true)),
        (serde_json::json!(false), Some(false)),
        (serde_json::Value::Null, None),
    ] {
        body["include_reasoning"] = value;
        let generate = _expect_chat_ok(body.clone())
            .into_work_params()
            .generate
            .expect("generate params");
        assert_eq!(generate.include_reasoning, expected);
    }
    body["include_reasoning"] = serde_json::json!(true);
    let generate = _expect_chat_ok(body).into_work_params().generate.unwrap();
    let wire = serde_json::to_value(&generate).unwrap();
    assert_eq!(wire["include_reasoning"], serde_json::json!(true));
}

#[test]
fn test_chat_reasoning_effort_is_forwarded_and_absent_by_default() {
    let mut body = _chat_body_min("m");
    let generate = _expect_chat_ok(body.clone())
        .into_work_params()
        .generate
        .expect("generate params");
    assert_eq!(generate.reasoning_effort, None);
    assert!(serde_json::to_value(&generate)
        .unwrap()
        .get("reasoning_effort")
        .is_none());

    body["reasoning_effort"] = serde_json::Value::Null;
    let generate = _expect_chat_ok(body.clone())
        .into_work_params()
        .generate
        .unwrap();
    assert_eq!(generate.reasoning_effort, None);

    for value in REASONING_EFFORT_VALUES {
        body["reasoning_effort"] = serde_json::json!(value);
        let generate = _expect_chat_ok(body.clone())
            .into_work_params()
            .generate
            .unwrap();
        assert_eq!(generate.reasoning_effort.as_deref(), Some(*value));
        let wire = serde_json::to_value(&generate).unwrap();
        assert_eq!(wire["reasoning_effort"], serde_json::json!(value));
    }
}

#[tokio::test]
async fn test_chat_reasoning_effort_outside_openais_values_is_malformed() {
    let vectors: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../conformance/openai_generation/reasoning_effort_vectors.json"
    ))
    .unwrap();
    for value in vectors["malformed"].as_array().unwrap() {
        let mut body = _chat_body_min("m");
        body["reasoning_effort"] = value.clone();
        let err = _expect_chat_err(body).await;
        assert_eq!(err["error"]["param"], "reasoning_effort", "{value}");
        assert_eq!(err["error"]["code"], "invalid_request", "{value}");
        assert_eq!(
            err["error"]["message"], vectors["malformed_message"],
            "{value}"
        );
    }
}

#[tokio::test]
async fn test_chat_include_reasoning_must_be_a_boolean() {
    let mut body = _chat_body_min("m");
    body["include_reasoning"] = serde_json::json!("yes");
    let err = _expect_chat_err(body).await;
    assert_eq!(err["error"]["param"], "include_reasoning");
    assert_eq!(err["error"]["code"], "invalid_request");
}

#[test]
fn test_native_generate_keeps_the_grammar_out_of_the_prompt() {
    let body = serde_json::json!({
        "prompt": "Pick one.",
        "max_new_tokens": 8,
        "grammar": {"json_schema": {"type": "object", "properties": {
            "label": {"type": "string", "enum": ["a", "b"]}
        }}},
    });
    let params = _expect_generate_ok(&body);
    assert_eq!(params.schema_in_prompt, Some(false));
}

// ── chat response_format regex/EBNF + developer role (roadmap 1.7) ──

#[test]
fn test_chat_response_format_regex_builds_regex_grammar() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({"type": "regex", "regex": "^(yes|no)$"});
    let p = _expect_chat_ok(body);
    let Some(publisher::GrammarSpec::Regex { value, .. }) = p.grammar else {
        panic!("expected Regex grammar");
    };
    assert_eq!(value, "^(yes|no)$");
}

#[test]
fn test_chat_response_format_grammar_builds_ebnf_grammar() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({
        "type": "grammar",
        "grammar": "root ::= \"red\" | \"green\"",
        "syntax": "ebnf",
    });
    let p = _expect_chat_ok(body);
    let Some(publisher::GrammarSpec::Ebnf { value, .. }) = p.grammar else {
        panic!("expected Ebnf grammar");
    };
    assert!(value.contains("root ::="));
}

#[test]
fn test_chat_response_format_grammar_defaults_syntax_to_ebnf() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({"type": "grammar", "grammar": "root ::= \"x\""});
    let p = _expect_chat_ok(body);
    assert!(matches!(
        p.grammar,
        Some(publisher::GrammarSpec::Ebnf { .. })
    ));
}

#[tokio::test]
async fn test_chat_response_format_regex_requires_regex_field() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({"type": "regex"});
    let err = _expect_chat_err(body).await;
    assert_eq!(err["error"]["param"], "response_format.regex");
    assert_eq!(err["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_chat_response_format_regex_rejects_overlength() {
    let mut body = _chat_body_min("m");
    let big = "a".repeat(crate::handlers::grammar::MAX_REGEX_LEN + 1);
    body["response_format"] = serde_json::json!({"type": "regex", "regex": big});
    let err = _expect_chat_err(body).await;
    assert_eq!(err["error"]["param"], "grammar.regex");
}

#[tokio::test]
async fn test_chat_response_format_grammar_rejects_bad_syntax() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({
        "type": "grammar", "grammar": "root ::= \"x\"", "syntax": "peg",
    });
    let err = _expect_chat_err(body).await;
    assert_eq!(err["error"]["param"], "response_format.syntax");
}

#[tokio::test]
async fn test_chat_response_format_unknown_type_still_rejected() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({"type": "yaml"});
    let err = _expect_chat_err(body).await;
    assert_eq!(err["error"]["code"], "unsupported_field");
}

#[test]
fn test_chat_params_normalizes_developer_role_to_system() {
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "developer", "content": "You are terse."},
        {"role": "user", "content": "Hi"},
    ]);
    let p = _expect_chat_ok(body);
    assert_eq!(p.messages[0].role, "system");
    assert_eq!(p.messages[0].content, "You are terse.");
    assert_eq!(p.messages[1].role, "user");
}

#[tokio::test]
async fn test_chat_params_rejects_unknown_role() {
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([{"role": "wizard", "content": "Hi"}]);
    let err = _expect_chat_err(body).await;
    assert_eq!(err["error"]["code"], "invalid_request");
}

/// ``tools`` with the OpenAI shape parses and surfaces on
/// :class:`ChatRequestParams` so the chat handler can plumb it
/// into ``GenerateParams``.
#[test]
fn test_chat_params_from_json_accepts_tools() {
    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Lookup weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]);
    let p = _expect_chat_ok(body);
    assert!(p.tools.is_some());
    assert_eq!(p.tools.as_ref().unwrap().len(), 1);
}

/// ``tools[].function.parameters`` runs through the JSON-Schema
/// safety walker — an unresolved ``$ref`` is rejected with a 400
/// that names the reason and the offending path.
#[tokio::test]
async fn test_chat_params_from_json_rejects_invalid_tool_schema() {
    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([{
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {
                "type": "object",
                "properties": {"x": {"$ref": "#/$defs/Foo"}},
            },
        },
    }]);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(
        v["error"]["message"],
        "tools[0].function.parameters: unresolved internal '$ref' \"#/$defs/Foo\""
    );
    assert_eq!(
        v["error"]["param"],
        "tools[0].function.parameters.properties.x.$ref"
    );
}

/// Tool parameters are not compiled into a grammar, so a schema whose
/// ``$ref`` expansion would exceed the grammar caps is accepted as long
/// as the schema as sent is within them.
#[test]
fn test_chat_params_from_json_accepts_tool_schema_with_large_ref_expansion() {
    let parameters = crate::handlers::test_support::schema_with_shared_definition(150, 40, 1);
    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([{
        "type": "function",
        "function": {"name": "f", "parameters": parameters},
    }]);
    let p = _expect_chat_ok(body);
    assert_eq!(
        p.tools.as_ref().unwrap()[0]["function"]["parameters"],
        parameters
    );
}

/// Empty ``tools`` array — OpenAI returns 400 in that case.
#[tokio::test]
async fn test_chat_params_from_json_rejects_empty_tools() {
    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([]);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "tools");
}

/// The legacy ``functions`` / ``function_call`` keys are still
/// rejected with a deprecation hint pointing at the new ``tools``
/// / ``tool_choice`` keys.
#[tokio::test]
async fn test_chat_params_from_json_rejects_legacy_function_call() {
    let mut body = _chat_body_min("m");
    body["functions"] = serde_json::json!([{"name": "f"}]);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "unsupported_field");
    assert_eq!(v["error"]["param"], "functions");
    let msg = v["error"]["message"].as_str().unwrap_or("");
    assert!(msg.contains("tools"), "msg should mention tools: {msg}");
}

/// ``tool_choice`` accepts the three literal strings and the
/// structured ``{type: function, function: {name}}`` shape; rejects
/// unknown variants.
#[test]
fn test_chat_params_from_json_validates_tool_choice() {
    // Each variant requires ``tools`` to be present.
    let tools = serde_json::json!([{
        "type": "function",
        "function": {"name": "f"},
    }]);
    for choice in ["auto", "none", "required"] {
        let mut body = _chat_body_min("m");
        body["tools"] = tools.clone();
        body["tool_choice"] = serde_json::json!(choice);
        let p = _expect_chat_ok(body);
        assert_eq!(p.tool_choice.as_ref().unwrap(), &serde_json::json!(choice));
    }
    let mut body = _chat_body_min("m");
    body["tools"] = tools.clone();
    body["tool_choice"] = serde_json::json!({
        "type": "function",
        "function": {"name": "f"},
    });
    let p = _expect_chat_ok(body);
    assert!(p.tool_choice.is_some());
}

#[tokio::test]
async fn test_chat_params_from_json_rejects_unknown_tool_choice_string() {
    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([{
        "type": "function",
        "function": {"name": "f"},
    }]);
    body["tool_choice"] = serde_json::json!("sometimes");
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "tool_choice");
}

#[tokio::test]
async fn test_chat_params_from_json_rejects_tool_choice_without_tools() {
    let mut body = _chat_body_min("m");
    body["tool_choice"] = serde_json::json!("auto");
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "tool_choice");
}

#[tokio::test]
async fn test_chat_params_rejects_forced_tool_choice_with_response_format() {
    // tool_choice="required" and response_format both constrain
    // decoding; the combination is rejected up front.
    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([{ "type": "function", "function": {"name": "f"} }]);
    body["tool_choice"] = serde_json::json!("required");
    body["response_format"] = serde_json::json!({
        "type": "json_schema",
        "json_schema": {"schema": {"type": "object"}}
    });
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "tool_choice");
}

#[tokio::test]
async fn test_chat_params_rejects_named_tool_choice_with_response_format() {
    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([{ "type": "function", "function": {"name": "f"} }]);
    body["tool_choice"] = serde_json::json!({"type": "function", "function": {"name": "f"}});
    body["response_format"] = serde_json::json!({
        "type": "json_schema",
        "json_schema": {"schema": {"type": "object"}}
    });
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "tool_choice");
}

#[test]
fn test_chat_params_allows_auto_tool_choice_with_response_format() {
    // "auto"/"none" don't force a grammar, so they're compatible
    // with response_format.
    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([{ "type": "function", "function": {"name": "f"} }]);
    body["tool_choice"] = serde_json::json!("auto");
    body["response_format"] = serde_json::json!({
        "type": "json_schema",
        "json_schema": {"schema": {"type": "object"}}
    });
    let p = _expect_chat_ok(body);
    assert!(p.tool_choice.is_some());
    assert!(p.grammar.is_some());
}

#[test]
fn test_chat_params_from_json_accepts_parallel_tool_calls() {
    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([{
        "type": "function",
        "function": {"name": "f"},
    }]);
    body["parallel_tool_calls"] = serde_json::json!(false);
    let p = _expect_chat_ok(body);
    assert_eq!(p.parallel_tool_calls, Some(false));
}

#[tokio::test]
async fn test_chat_params_from_json_rejects_non_bool_parallel_tool_calls() {
    let mut body = _chat_body_min("m");
    body["parallel_tool_calls"] = serde_json::json!("yes");
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "parallel_tool_calls");
}

/// Penalties in range parse and surface on :class:`ChatRequestParams`
/// so the chat handler can plumb them into ``GenerateParams``.
#[test]
fn test_chat_params_from_json_accepts_penalties_in_range() {
    let mut body = _chat_body_min("m");
    body["frequency_penalty"] = serde_json::json!(0.5);
    body["presence_penalty"] = serde_json::json!(-1.5);
    let p = _expect_chat_ok(body);
    assert_eq!(p.frequency_penalty, Some(0.5));
    assert_eq!(p.presence_penalty, Some(-1.5));
}

#[test]
fn test_chat_params_from_json_accepts_zero_penalties() {
    let mut body = _chat_body_min("m");
    body["frequency_penalty"] = serde_json::json!(0);
    body["presence_penalty"] = serde_json::json!(0.0);
    let p = _expect_chat_ok(body);
    assert_eq!(p.frequency_penalty, Some(0.0));
    assert_eq!(p.presence_penalty, Some(0.0));
}

/// Out-of-range high — OpenAI's contract is ``[-2.0, 2.0]``; values
/// above 2.0 surface as 400 invalid_request with the offending param.
#[tokio::test]
async fn test_chat_params_from_json_rejects_penalty_above_range() {
    let mut body = _chat_body_min("m");
    body["frequency_penalty"] = serde_json::json!(2.5);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "frequency_penalty");
    let msg = v["error"]["message"].as_str().unwrap_or("");
    assert!(msg.contains("[-2.0, 2.0]"), "msg: {msg}");
}

/// Out-of-range low.
#[tokio::test]
async fn test_chat_params_from_json_rejects_penalty_below_range() {
    let mut body = _chat_body_min("m");
    body["presence_penalty"] = serde_json::json!(-2.1);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "presence_penalty");
}

/// Non-numeric penalty rejects with the same param attribution.
#[tokio::test]
async fn test_chat_params_from_json_rejects_non_numeric_penalty() {
    let mut body = _chat_body_min("m");
    body["frequency_penalty"] = serde_json::json!("nope");
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "frequency_penalty");
}

/// ``top_k`` (integer ≥ 1) and ``repetition_penalty`` (float in
/// ``(0.0, 2.0]``) are common non-OpenAI sampling knobs (Together /
/// Fireworks / vLLM). They parse and surface on
/// :class:`ChatRequestParams` so the chat handler plumbs them into
/// ``GenerateParams``.
#[test]
fn test_chat_params_from_json_accepts_top_k_and_repetition_penalty() {
    let mut body = _chat_body_min("m");
    body["top_k"] = serde_json::json!(10);
    body["repetition_penalty"] = serde_json::json!(1.1);
    let p = _expect_chat_ok(body);
    assert_eq!(p.top_k, Some(10));
    assert_eq!(p.repetition_penalty, Some(1.1));
}

/// ``top_k`` below 1 is meaningless — reject with param attribution.
#[tokio::test]
async fn test_chat_params_from_json_rejects_top_k_below_one() {
    let mut body = _chat_body_min("m");
    body["top_k"] = serde_json::json!(0);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "top_k");
}

/// Non-integer ``top_k`` rejects.
#[tokio::test]
async fn test_chat_params_from_json_rejects_non_integer_top_k() {
    let mut body = _chat_body_min("m");
    body["top_k"] = serde_json::json!("nope");
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "top_k");
}

/// ``min_tokens`` non-negative integer parses through.
#[test]
fn test_chat_params_from_json_accepts_min_tokens() {
    let mut body = _chat_body_min("m");
    body["min_tokens"] = serde_json::json!(10);
    let p = _expect_chat_ok(body);
    assert_eq!(p.min_tokens, Some(10));
}

/// ``min_tokens`` negative rejects with param attribution.
#[tokio::test]
async fn test_chat_params_from_json_rejects_negative_min_tokens() {
    let mut body = _chat_body_min("m");
    body["min_tokens"] = serde_json::json!(-1);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "min_tokens");
}

/// ``chat_template_kwargs`` as an object parses and round-trips.
#[test]
fn test_chat_params_from_json_accepts_chat_template_kwargs_object() {
    let mut body = _chat_body_min("m");
    body["chat_template_kwargs"] = serde_json::json!({
        "enable_thinking": false,
        "guardian_config": {"risk_name": "harm"}
    });
    let p = _expect_chat_ok(body);
    assert_eq!(
        p.chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("enable_thinking")),
        Some(&serde_json::json!(false))
    );
}

/// ``chat_template_kwargs`` non-object rejects.
#[tokio::test]
async fn test_chat_params_from_json_rejects_non_object_chat_template_kwargs() {
    let mut body = _chat_body_min("m");
    body["chat_template_kwargs"] = serde_json::json!("oops");
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "chat_template_kwargs");
}

/// Arbitrary tokenizer kwargs reject instead of crossing the queue.
#[tokio::test]
async fn test_chat_params_from_json_rejects_unknown_chat_template_kwarg() {
    let mut body = _chat_body_min("m");
    body["chat_template_kwargs"] = serde_json::json!({"arbitrary_tokenizer_kwarg": true});
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "unsupported_field");
    assert_eq!(
        v["error"]["param"],
        "chat_template_kwargs.arbitrary_tokenizer_kwarg"
    );
}

/// Accepted template kwargs keep their declared scalar types.
#[tokio::test]
async fn test_chat_params_from_json_rejects_non_boolean_enable_thinking() {
    let mut body = _chat_body_min("m");
    body["chat_template_kwargs"] = serde_json::json!({"enable_thinking": "false"});
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "chat_template_kwargs.enable_thinking");
}

/// Granite Guardian config is closed to its one declared risk selector.
#[tokio::test]
async fn test_chat_params_from_json_rejects_unknown_guardian_config_kwarg() {
    let mut body = _chat_body_min("m");
    body["chat_template_kwargs"] = serde_json::json!({
        "guardian_config": {"risk_name": "harm", "extra": true}
    });
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "unsupported_field");
    assert_eq!(
        v["error"]["param"],
        "chat_template_kwargs.guardian_config.extra"
    );
}

/// ``repetition_penalty`` outside ``(0.0, 2.0]`` rejects (both ends).
#[tokio::test]
async fn test_chat_params_from_json_rejects_repetition_penalty_out_of_range() {
    let mut body = _chat_body_min("m");
    body["repetition_penalty"] = serde_json::json!(3.0);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "repetition_penalty");

    let mut body0 = _chat_body_min("m");
    body0["repetition_penalty"] = serde_json::json!(0);
    let v0 = _expect_chat_err(body0).await;
    assert_eq!(v0["error"]["param"], "repetition_penalty");
}

/// ``logprobs: true`` is accepted (request parses, no field surfaced
/// on :class:`ChatRequestParams`) — the worker does not emit
/// logprobs, so the request is silently honoured by ignoring the
/// knob. Same for ``top_logprobs``.
#[test]
fn test_chat_params_from_json_accepts_logprobs_true() {
    let mut body = _chat_body_min("m");
    body["logprobs"] = serde_json::json!(true);
    body["top_logprobs"] = serde_json::json!(5);
    let _p = _expect_chat_ok(body);
}

/// ``logprobs: false`` and ``top_logprobs: 0`` (the defaults) also
/// parse cleanly — guards against an over-zealous future refactor
/// that requires the field to be absent.
#[test]
fn test_chat_params_from_json_accepts_logprobs_false() {
    let mut body = _chat_body_min("m");
    body["logprobs"] = serde_json::json!(false);
    body["top_logprobs"] = serde_json::json!(0);
    let _p = _expect_chat_ok(body);
}

// ── response_format translation ────────────────────────────────

/// Loose JSON mode (``json_object``) is now accepted and
/// translated to a built-in generic JSON schema. The resulting
/// grammar is labelled ``"json_object"`` so cache observability
/// surfaces the loose mode distinctly from caller-supplied
/// schemas.
#[test]
fn test_chat_params_from_json_response_format_json_object_accepts() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({"type": "json_object"});
    let p = _expect_chat_ok(body);
    match p.grammar {
        Some(publisher::GrammarSpec::JsonSchema {
            ref value,
            ref label,
            strict,
        }) => {
            assert_eq!(label.as_deref(), Some("json_object"));
            assert_eq!(strict, None);
            assert_eq!(value["type"], "object");
            assert_eq!(value["additionalProperties"], true);
        }
        other => panic!("expected JsonSchema grammar with json_object label, got {other:?}"),
    }
}

#[test]
fn test_chat_params_from_json_response_format_json_schema_parses() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({
        "type": "json_schema",
        "json_schema": {
            "name": "math_response",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "number"}},
                "required": ["answer"],
            },
        }
    });
    let p = _expect_chat_ok(body);
    match p.grammar {
        Some(publisher::GrammarSpec::JsonSchema { label, strict, .. }) => {
            assert_eq!(label.as_deref(), Some("math_response"));
            assert_eq!(strict, Some(true));
        }
        other => panic!("expected JsonSchema grammar, got {other:?}"),
    }
}

#[tokio::test]
async fn test_chat_params_from_json_response_format_missing_schema_returns_400() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({
        "type": "json_schema",
        "json_schema": {"name": "x", "strict": true},
    });
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "response_format.json_schema.schema");
}

#[tokio::test]
async fn test_chat_params_from_json_response_format_invalid_schema_returns_400() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({
        "type": "json_schema",
        "json_schema": {
            "name": "x",
            "strict": true,
            "schema": {"type": "object", "properties": {"a": {"type": "objekt"}}},
        },
    });
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(
        v["error"]["param"],
        "response_format.json_schema.schema.properties.a.type"
    );
    assert_eq!(
        v["error"]["message"],
        "'type' \"objekt\" is not a JSON Schema type; expected one of array, boolean, integer, null, number, object, string"
    );
}

#[tokio::test]
async fn test_chat_params_from_json_tool_invalid_parameters_returns_400() {
    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([
        {"type": "function", "function": {"name": "ok", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "bad", "parameters": {"type": "objekt"}}},
    ]);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "tools[1].function.parameters.type");
    assert_eq!(
        v["error"]["message"],
        "tools[1].function.parameters: 'type' \"objekt\" is not a JSON Schema type; expected one of array, boolean, integer, null, number, object, string"
    );

    let mut body = _chat_body_min("m");
    body["tools"] = serde_json::json!([
        {"type": "function", "function": {"name": "bad", "parameters": {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": "a",
        }}},
    ]);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["param"], "tools[0].function.parameters.required");
}

#[test]
fn test_chat_params_from_json_valid_schemas_still_pass() {
    let mut body = _chat_body_min("m");
    body["stream"] = serde_json::json!(true);
    body["tools"] = serde_json::json!([
        {"type": "function", "function": {"name": "no_params"}},
        {"type": "function", "function": {"name": "empty_params", "parameters": {}}},
        {"type": "function", "function": {"name": "strict_tool", "strict": true, "parameters": {
            "type": "object",
            "properties": {
                "unit": {"type": ["string", "null"], "enum": ["c", "f", null]},
                "where": {"$ref": "#/$defs/Place"},
            },
            "required": ["unit", "where"],
            "additionalProperties": false,
            "$defs": {"Place": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}},
        }}},
    ]);
    body["response_format"] = serde_json::json!({
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "answer": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "place": {"$ref": "#/$defs/Place"},
                },
                "required": ["answer", "place"],
                "additionalProperties": false,
                "$defs": {"Place": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}},
            },
        },
    });
    let p = _expect_chat_ok(body);
    assert_eq!(p.tools.as_ref().map(Vec::len), Some(3));
    assert!(p.grammar.is_some());
}

#[tokio::test]
async fn test_chat_params_from_json_response_format_unknown_type_returns_400() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({"type": "ebnf"});
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "unsupported_field");
    assert_eq!(v["error"]["param"], "response_format.type");
    assert_eq!(
        v["error"]["message"],
        "'response_format.type' = \"ebnf\" is not supported; supported types: \
             \"json_schema\", \"json_object\", \"regex\", \"grammar\""
    );
    assert_eq!(v["error"]["type"], "invalid_request_error");
}

/// A missing or non-string `response_format.type` names the same list.
#[tokio::test]
async fn test_chat_response_format_missing_type_lists_supported_types() {
    for response_format in [json!({}), json!({"type": 5}), json!({"type": null})] {
        let mut body = _chat_body_min("m");
        body["response_format"] = response_format.clone();
        let v = _expect_chat_err(body).await;
        assert_eq!(v["error"]["code"], "invalid_request", "{response_format}");
        assert_eq!(v["error"]["param"], "response_format.type");
        assert_eq!(
            v["error"]["message"],
            "'response_format.type' is required; supported types: \
                 \"json_schema\", \"json_object\", \"regex\", \"grammar\""
        );
    }
}

/// Every type the refusal lists is one the translator accepts.
#[test]
fn test_chat_response_format_listed_types_are_accepted() {
    for &kind in RESPONSE_FORMAT_TYPES {
        let response_format = match kind {
            "json_schema" => json!({
                "type": kind,
                "json_schema": {"name": "x", "schema": {"type": "object"}},
            }),
            "regex" => json!({"type": kind, "regex": "^(yes|no)$"}),
            "grammar" => json!({"type": kind, "grammar": "root ::= \"yes\""}),
            _ => json!({"type": kind}),
        };
        let mut body = _chat_body_min("m");
        body["response_format"] = response_format;
        let params = _expect_chat_ok(body);
        assert!(params.grammar.is_some(), "{kind}");
    }
}

/// The grammar safety walker applies to the chat translator too, after
/// internal ``$ref`` entries inside ``json_schema.schema`` are inlined.
#[test]
fn test_chat_params_from_json_response_format_dereferences_dollar_ref() {
    let mut body = _chat_body_min("m");
    body["response_format"] = serde_json::json!({
        "type": "json_schema",
        "json_schema": {
            "schema": {
                "$defs": {
                    "Step": {
                        "type": "object",
                        "properties": {
                            "explanation": {"type": "string"},
                            "output": {"type": "string"}
                        },
                        "required": ["explanation", "output"],
                        "additionalProperties": false
                    }
                },
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/Step"}
                    },
                    "single": {
                        "$ref": "#/$defs/Step",
                        "description": "one step"
                    },
                    "final_answer": {"type": "string"}
                },
                "required": ["steps", "single", "final_answer"],
                "additionalProperties": false
            },
        }
    });
    let p = _expect_chat_ok(body);
    match p.grammar {
        Some(publisher::GrammarSpec::JsonSchema { value, .. }) => {
            assert_eq!(
                value["properties"]["steps"]["items"]["properties"]["explanation"]["type"],
                "string"
            );
            assert_eq!(
                value["properties"]["steps"]["items"]["additionalProperties"],
                false
            );
            let single_all_of = value["properties"]["single"]["allOf"]
                .as_array()
                .expect("Pydantic ref sibling should be preserved as allOf");
            assert_eq!(
                single_all_of[0]["properties"]["explanation"]["type"],
                "string"
            );
            assert_eq!(single_all_of[1]["description"], "one step");
            assert_eq!(value["additionalProperties"], false);
            let encoded = serde_json::to_string(&value).unwrap();
            assert!(
                !encoded.contains("\"$ref\"") && !encoded.contains("\"$defs\""),
                "schema should be dereferenced: {encoded}"
            );
        }
        other => panic!("expected JsonSchema grammar, got {other:?}"),
    }
}

#[test]
fn test_chat_params_from_json_max_completion_tokens_takes_precedence() {
    let body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8,
        "max_completion_tokens": 64,
    });
    let p = _expect_chat_ok(body);
    assert_eq!(p.max_new_tokens, 64);
}

#[test]
fn test_chat_params_from_json_falls_back_to_max_tokens() {
    let body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 16,
    });
    let p = _expect_chat_ok(body);
    assert_eq!(p.max_new_tokens, 16);
}

#[test]
fn test_chat_params_from_json_defaults_max_tokens_when_absent() {
    // OpenAI-compat: a request that omits BOTH max_completion_tokens
    // and max_tokens must NOT 400 — it defaults. Generic clients
    // (Open WebUI, the openai SDK with no explicit cap) rely on this.
    let body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Hi"}],
    });
    let p = _expect_chat_ok(body);
    // Assert the no-token path resolved to the configured default
    // rather than hard-coding the literal, so the test tracks the
    // single source of truth in `default_max_tokens()`.
    assert_eq!(p.max_new_tokens as u64, default_max_tokens());
    assert!(p.max_new_tokens > 0);
}

#[tokio::test]
async fn test_chat_params_from_json_rejects_invalid_role() {
    // ``tool`` is now a valid role (multi-turn tool use); use a
    // genuinely-unknown role to exercise the rejection path.
    let body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "function", "content": "noop"}],
        "max_completion_tokens": 8,
    });
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "messages[0].role");
}

#[tokio::test]
async fn test_chat_params_from_json_accepts_tool_roundtrip() {
    // assistant message with tool_calls (content null) + a tool
    // result message must both parse.
    let body = serde_json::json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "weather in Tokyo?"},
            {"role": "assistant", "content": serde_json::Value::Null,
             "tool_calls": [{"id": "call_1", "type": "function",
               "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\":18}"}
        ],
        "max_completion_tokens": 8,
    });
    let p = _expect_chat_ok(body);
    assert_eq!(p.messages.len(), 3);
    assert!(p.messages[1].tool_calls.is_some());
    assert_eq!(p.messages[2].tool_call_id.as_deref(), Some("call_1"));
}

#[tokio::test]
async fn test_chat_params_from_json_ignores_metadata_store_service_tier() {
    let baseline = format!("{:?}", _expect_chat_ok(_chat_body_min("m")));
    let mut body = _chat_body_min("m");
    body["metadata"] = serde_json::json!({"run": "eval-7"});
    body["store"] = serde_json::json!(true);
    body["service_tier"] = serde_json::json!("auto");
    assert_eq!(format!("{:?}", _expect_chat_ok(body)), baseline);
    // ``null`` is the SDK's "unset" and is accepted too.
    for fname in ["metadata", "store", "service_tier"] {
        let mut body = _chat_body_min("m");
        body[fname] = serde_json::Value::Null;
        assert_eq!(format!("{:?}", _expect_chat_ok(body)), baseline);
    }

    for (fname, wrong) in [
        ("metadata", serde_json::json!("run")),
        ("store", serde_json::json!("yes")),
        ("service_tier", serde_json::json!(1)),
    ] {
        let mut body = _chat_body_min("m");
        body[fname] = wrong;
        let v = _expect_chat_err(body).await;
        assert_eq!(v["error"]["code"], "invalid_request");
        assert_eq!(v["error"]["param"], fname);
    }
}

#[tokio::test]
async fn test_chat_params_from_json_still_rejects_out_of_scope_openai_fields() {
    for fname in [
        "functions",
        "function_call",
        "modalities",
        "audio",
        "prediction",
        "verbosity",
    ] {
        let mut body = _chat_body_min("m");
        body[fname] = serde_json::json!({});
        let v = _expect_chat_err(body).await;
        assert_eq!(v["error"]["code"], "unsupported_field");
        assert_eq!(v["error"]["param"], fname);
    }
}

#[tokio::test]
async fn test_chat_params_from_json_rejects_unknown_field() {
    let mut body = _chat_body_min("m");
    body["wat"] = serde_json::json!(true);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "unsupported_field");
    assert_eq!(v["error"]["param"], "wat");
}

/// Phase: SSE streaming — ``stream: true`` is now accepted and
/// round-trips into :attr:`ChatRequestParams.stream`. The handler
/// branches to the SSE response builder on this flag. Regression
/// guard against a future refactor that drops the field.
#[test]
fn test_chat_params_from_json_accepts_stream_true() {
    let mut body = _chat_body_min("m");
    body["stream"] = serde_json::json!(true);
    let p = _expect_chat_ok(body);
    assert!(p.stream);
    // Default for include_usage when stream_options is absent.
    assert!(!p.stream_include_usage);
}

/// ``stream: false`` (and absent) keeps the aggregating path.
#[test]
fn test_chat_params_from_json_stream_false_default() {
    let p = _expect_chat_ok(_chat_body_min("m"));
    assert!(!p.stream);
    let mut body = _chat_body_min("m");
    body["stream"] = serde_json::json!(false);
    let p = _expect_chat_ok(body);
    assert!(!p.stream);
}

/// ``stream`` must be boolean; non-boolean values reject.
#[tokio::test]
async fn test_chat_params_from_json_rejects_non_bool_stream() {
    let mut body = _chat_body_min("m");
    body["stream"] = serde_json::json!("yes");
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "stream");
}

/// ``stream_options.include_usage`` round-trips when present.
#[test]
fn test_chat_params_from_json_accepts_stream_options_include_usage() {
    let mut body = _chat_body_min("m");
    body["stream"] = serde_json::json!(true);
    body["stream_options"] = serde_json::json!({"include_usage": true});
    let p = _expect_chat_ok(body);
    assert!(p.stream);
    assert!(p.stream_include_usage);
}

/// Unknown keys inside ``stream_options`` reject explicitly with
/// ``param: "stream_options.<key>"``.
#[tokio::test]
async fn test_chat_params_from_json_rejects_stream_options_unknown_keys() {
    let mut body = _chat_body_min("m");
    body["stream"] = serde_json::json!(true);
    body["stream_options"] = serde_json::json!({"foo": 1});
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "unsupported_field");
    assert_eq!(v["error"]["param"], "stream_options.foo");
}

/// Non-boolean ``include_usage`` rejects as invalid_request.
#[tokio::test]
async fn test_chat_params_from_json_rejects_non_bool_include_usage() {
    let mut body = _chat_body_min("m");
    body["stream_options"] = serde_json::json!({"include_usage": "yes"});
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "stream_options.include_usage");
}

#[test]
fn test_chat_params_from_json_plumbs_routing_and_cache_keys() {
    let mut body = _chat_body_min("m");
    body["routing_key"] = serde_json::json!("user-42");
    body["prompt_cache_key"] = serde_json::json!("cache-abc");
    let p = _expect_chat_ok(body);
    assert_eq!(p.routing_key.as_deref(), Some("user-42"));
    assert_eq!(p.prompt_cache_key.as_deref(), Some("cache-abc"));
}

#[tokio::test]
async fn test_chat_params_from_json_safety_identifier_silent() {
    // ``safety_identifier`` is accepted (not rejected) but not
    // surfaced anywhere we can observe. The test just verifies the
    // request still parses.
    let mut body = _chat_body_min("m");
    body["safety_identifier"] = serde_json::json!("user-anon-1");
    let _p = _expect_chat_ok(body);
}

/// ``seed`` round-trips onto :class:`ChatRequestParams.seed` so the
/// chat handler can plumb it through to the worker's SGLang
/// ``sampling_params.sampling_seed``.
#[test]
fn test_chat_params_from_json_seed_round_trips() {
    let mut body = _chat_body_min("m");
    body["seed"] = serde_json::json!(42);
    let p = _expect_chat_ok(body);
    assert_eq!(p.seed, Some(42));
}

/// Negative signed seeds are preserved on the worker wire.
#[test]
fn test_chat_params_from_json_seed_negative_accepted() {
    let mut body = _chat_body_min("m");
    body["seed"] = serde_json::json!(-1);
    let p = _expect_chat_ok(body);
    assert_eq!(p.seed, Some(-1));
}

/// ``seed: null`` is explicitly allowed by OpenAI's spec.
#[test]
fn test_chat_params_from_json_seed_null_accepted() {
    let mut body = _chat_body_min("m");
    body["seed"] = serde_json::Value::Null;
    let p = _expect_chat_ok(body);
    assert_eq!(p.seed, None);
}

/// ``logit_bias`` parses to a sorted map and round-trips onto
/// the params for the worker to forward to SGLang.
#[test]
fn test_chat_params_from_json_logit_bias_round_trips() {
    let mut body = _chat_body_min("m");
    body["logit_bias"] = serde_json::json!({"1234": 5.0, "5678": -2.5});
    let p = _expect_chat_ok(body);
    let map = p.logit_bias.expect("logit_bias should be Some");
    assert_eq!(map.get("1234"), Some(&5.0));
    assert_eq!(map.get("5678"), Some(&-2.5));
}

/// Out-of-range bias values reject as invalid_request.
#[tokio::test]
async fn test_chat_params_from_json_rejects_logit_bias_out_of_range() {
    let mut body = _chat_body_min("m");
    body["logit_bias"] = serde_json::json!({"1234": 150.0});
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "logit_bias");
}

/// Non-numeric token-id keys reject.
#[tokio::test]
async fn test_chat_params_from_json_rejects_logit_bias_non_int_keys() {
    let mut body = _chat_body_min("m");
    body["logit_bias"] = serde_json::json!({"hello": 1.0});
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "logit_bias");
}

/// ``logprobs: true`` + ``top_logprobs: 5`` round-trip onto the
/// params so the worker can request per-token alternates from SGLang.
#[test]
fn test_chat_params_from_json_logprobs_round_trips() {
    let mut body = _chat_body_min("m");
    body["logprobs"] = serde_json::json!(true);
    body["top_logprobs"] = serde_json::json!(5);
    let p = _expect_chat_ok(body);
    assert_eq!(p.logprobs, Some(true));
    assert_eq!(p.top_logprobs, Some(5));
}

/// ``top_logprobs`` without ``logprobs: true`` is OpenAI-illegal —
/// reject with the offending param.
#[tokio::test]
async fn test_chat_params_from_json_rejects_top_logprobs_without_logprobs() {
    let mut body = _chat_body_min("m");
    body["top_logprobs"] = serde_json::json!(3);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "top_logprobs");
}

/// ``top_logprobs`` above OpenAI's ``20`` cap rejects.
#[tokio::test]
async fn test_chat_params_from_json_rejects_top_logprobs_above_cap() {
    let mut body = _chat_body_min("m");
    body["logprobs"] = serde_json::json!(true);
    body["top_logprobs"] = serde_json::json!(21);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "top_logprobs");
}

/// ``n=1`` (the only currently-implemented value) parses and round-
/// trips onto :class:`ChatRequestParams.n`. The wire shape is in
/// place; gateway-side fan-out for larger values remains deferred.
#[test]
fn test_chat_params_from_json_n_equals_one_ok() {
    let mut body = _chat_body_min("m");
    body["n"] = serde_json::json!(1);
    let p = _expect_chat_ok(body);
    assert_eq!(p.n, Some(1));
}

/// Non-streaming ``n>1`` is accepted (roadmap 1.5): the value parses and
/// surfaces on :class:`ChatRequestParams.n` for forwarding to the worker,
/// which runs the candidates server-side and returns a multi-entry
/// ``choices`` array.
#[test]
fn test_chat_params_from_json_n_gt_one_non_stream_accepted() {
    let mut body = _chat_body_min("m");
    body["n"] = serde_json::json!(3);
    let p = _expect_chat_ok(body);
    assert_eq!(p.n, Some(3));
}

#[test]
fn test_chat_params_accepts_lora_adapter() {
    let mut body = _chat_body_min("m");
    body["lora_adapter"] = serde_json::json!("acme-support");
    let p = _expect_chat_ok(body);
    assert_eq!(p.lora_adapter.as_deref(), Some("acme-support"));
}

#[test]
fn test_chat_params_accepts_text_content_parts() {
    // OpenAI multimodal content as an array of text parts → concatenated.
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": [
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "world"},
        ]}
    ]);
    let p = _expect_chat_ok(body);
    assert_eq!(p.messages[0].content, "Hello world");
}

#[tokio::test]
async fn test_chat_params_rejects_remote_image_url() {
    // Remote (http/https) image URLs are not fetched at the gateway —
    // clients must inline images as base64 data URIs.
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        ]}
    ]);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "messages[0].content[1].image_url");
}

#[test]
fn test_chat_params_accepts_image_data_uri() {
    // A base64 ``data:`` URI is decoded into ``ChatMessage.images``; the
    // text part lands in ``content``. (Capability gating happens later in
    // ``proxy_chat`` after model resolution, not here.)
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
        ]}
    ]);
    let p = _expect_chat_ok(body);
    assert_eq!(p.messages[0].content, "what is this?");
    let images = p.messages[0].images.as_ref().expect("images populated");
    assert_eq!(images.len(), 1);
    // ``data`` is the base64 payload string (decodes to b"hello"); kept as
    // a string so it survives the sidecar's serde_json::Value.
    assert_eq!(images[0].data, "aGVsbG8=");
    assert_eq!(images[0].format.as_deref(), Some("png"));
}

fn _mp4_b64() -> String {
    use base64::Engine as _;
    let mut bytes = vec![0u8, 0, 0, 0x18];
    bytes.extend_from_slice(b"ftypisom");
    bytes.extend_from_slice(&[0u8; 12]);
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

#[test]
fn test_chat_params_accepts_video_data_uri_with_ordered_parts() {
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": format!("data:video/mp4;base64,{}", _mp4_b64())}},
            {"type": "text", "text": "what happens first?"},
        ]}
    ]);
    let p = _expect_chat_ok(body);
    assert_eq!(p.messages[0].content, "what happens first?");
    assert!(p.messages[0].images.is_none());
    let videos = p.messages[0].videos.as_ref().expect("videos populated");
    assert_eq!(videos.len(), 1);
    assert_eq!(videos[0].data, _mp4_b64());
    assert_eq!(videos[0].format.as_deref(), Some("mp4"));
    let parts = p.messages[0]
        .content_parts
        .as_ref()
        .expect("content_parts for video msg");
    assert!(matches!(parts[0], publisher::ContentPart::Video));
    assert!(
        matches!(&parts[1], publisher::ContentPart::Text { text } if text == "what happens first?")
    );
}

#[tokio::test]
async fn test_chat_params_rejects_invalid_video_parts() {
    use base64::Engine as _;
    let hls = base64::engine::general_purpose::STANDARD
        .encode(b"#EXTM3U\n#EXTINF:1,\nhttp://169.254.169.254/a.ts\n");
    let mp4 = _mp4_b64();
    let cases = [
        serde_json::json!({"url": "https://example.com/clip.mp4"}),
        serde_json::json!(format!("data:video/mp4;base64,{mp4}")),
        serde_json::json!({"url": format!("data:video/mp4;base64,{mp4}"), "max_dynamic_patch": 64}),
        serde_json::json!({"url": format!("data:video/;base64,{mp4}")}),
        serde_json::json!({"url": format!("data:image/png;base64,{mp4}")}),
        serde_json::json!({"url": format!("data:video/mp4,{mp4}")}),
        serde_json::json!({"url": format!("data:video/mp4;base64, {mp4}")}),
        serde_json::json!({"url": format!("data:video/mp4;base64,{hls}")}),
        serde_json::json!({"url": ""}),
    ];
    for video_url in cases {
        let mut body = _chat_body_min("m");
        body["messages"] = serde_json::json!([
            {"role": "user", "content": [
                {"type": "text", "text": "x"},
                {"type": "video_url", "video_url": video_url.clone()},
            ]}
        ]);
        let v = _expect_chat_err(body).await;
        assert_eq!(v["error"]["code"], "invalid_request", "{video_url}");
        assert_eq!(
            v["error"]["param"], "messages[0].content[1].video_url",
            "{video_url}"
        );
    }
}

#[tokio::test]
async fn test_chat_params_rejects_second_video() {
    let url = format!("data:video/mp4;base64,{}", _mp4_b64());
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": [{"type": "video_url", "video_url": {"url": url}}]},
        {"role": "user", "content": [{"type": "video_url", "video_url": {"url": url}}]},
    ]);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["param"], "messages[1].content[0].video_url");
    assert!(v["error"]["message"]
        .as_str()
        .unwrap()
        .contains("too many videos"));
}

#[test]
fn test_chat_params_preserves_interleaved_content_parts() {
    // #1294: text↔image interleaving must survive into ``content_parts`` in
    // the original order, while ``images`` stays a flat in-order list and
    // ``content`` stays the concatenated text (back-compat).
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": [
            {"type": "text", "text": "Page 1:"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1nQQ=="}},
            {"type": "text", "text": "Page 2:"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1nQg=="}},
            {"type": "text", "text": "which has a cat?"},
        ]}
    ]);
    let p = _expect_chat_ok(body);
    // Flat fields unchanged: concatenated text + in-order image bytes.
    assert_eq!(p.messages[0].content, "Page 1:Page 2:which has a cat?");
    let images = p.messages[0].images.as_ref().expect("images populated");
    assert_eq!(images.len(), 2);
    assert_eq!(images[0].data, "aW1nQQ==");
    assert_eq!(images[1].data, "aW1nQg==");
    // Ordered layout records the interleaving the worker renders in place.
    let parts = p.messages[0]
        .content_parts
        .as_ref()
        .expect("content_parts populated for vision msg");
    assert_eq!(parts.len(), 5);
    assert!(matches!(&parts[0], publisher::ContentPart::Text { text } if text == "Page 1:"));
    assert!(matches!(parts[1], publisher::ContentPart::Image));
    assert!(matches!(&parts[2], publisher::ContentPart::Text { text } if text == "Page 2:"));
    assert!(matches!(parts[3], publisher::ContentPart::Image));
    assert!(
        matches!(&parts[4], publisher::ContentPart::Text { text } if text == "which has a cat?")
    );
}

#[test]
fn test_chat_params_text_only_has_no_content_parts() {
    // Text-only messages must NOT carry content_parts (no wire bloat, no
    // behavior change) — the images-first/legacy render path stays in use.
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([{"role": "user", "content": "hello"}]);
    let p = _expect_chat_ok(body);
    assert!(p.messages[0].content_parts.is_none());
    // A multipart array with NO image also stays content_parts-free.
    let mut body2 = _chat_body_min("m");
    body2["messages"] = serde_json::json!([
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
    ]);
    let p2 = _expect_chat_ok(body2);
    assert_eq!(p2.messages[0].content, "ab");
    assert!(p2.messages[0].content_parts.is_none());
}

#[tokio::test]
async fn test_chat_params_rejects_too_many_images() {
    let mut body = _chat_body_min("m");
    let mut parts = vec![serde_json::json!({"type": "text", "text": "describe"})];
    for _ in 0..17 {
        parts.push(serde_json::json!({
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,aGk="}
        }));
    }
    body["messages"] = serde_json::json!([{"role": "user", "content": parts}]);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert!(v["error"]["message"]
        .as_str()
        .unwrap()
        .contains("too many images"));
}

#[test]
fn test_decode_image_data_uri_variants() {
    // Returns the base64 payload string + format. Bare-string url form +
    // object form both work.
    let (data, fmt) =
        decode_image_data_uri(&serde_json::json!("data:image/jpeg;base64,aGk=")).unwrap();
    assert_eq!(data, "aGk="); // decodes to b"hi"
    assert_eq!(fmt.as_deref(), Some("jpeg"));
    let (data2, _) =
        decode_image_data_uri(&serde_json::json!({"url": "data:image/png;base64,aGVsbG8="}))
            .unwrap();
    assert_eq!(data2, "aGVsbG8="); // decodes to b"hello"
                                   // Remote URL, missing base64 marker, and bad base64 all reject.
    assert!(decode_image_data_uri(&serde_json::json!("https://x/y.png")).is_err());
    assert!(decode_image_data_uri(&serde_json::json!("data:image/png,aGk=")).is_err());
    assert!(decode_image_data_uri(&serde_json::json!("data:image/png;base64,!!!")).is_err());
    // Non-image media types reject (must be image/*).
    assert!(decode_image_data_uri(&serde_json::json!("data:text/plain;base64,aGk=")).is_err());
    assert!(decode_image_data_uri(&serde_json::json!("data:;base64,aGk=")).is_err());
}

#[test]
fn test_chat_params_accepts_best_of() {
    let mut body = _chat_body_min("m");
    body["n"] = serde_json::json!(2);
    body["best_of"] = serde_json::json!(5);
    let p = _expect_chat_ok(body);
    assert_eq!(p.best_of, Some(5));
    assert_eq!(p.n, Some(2));
}

#[tokio::test]
async fn test_chat_params_rejects_best_of_less_than_n() {
    let mut body = _chat_body_min("m");
    body["n"] = serde_json::json!(4);
    body["best_of"] = serde_json::json!(2);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "best_of");
}

#[tokio::test]
async fn test_chat_params_rejects_best_of_with_stream() {
    let mut body = _chat_body_min("m");
    body["best_of"] = serde_json::json!(3);
    body["stream"] = serde_json::json!(true);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "unsupported_field");
    assert_eq!(v["error"]["param"], "best_of");
}

#[tokio::test]
async fn test_chat_params_rejects_non_string_lora_adapter() {
    let mut body = _chat_body_min("m");
    body["lora_adapter"] = serde_json::json!(123);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "lora_adapter");
}

/// Streaming + n>1 is now accepted: the worker fans candidates out as
/// per-`choice_index` SSE delta chunks.
#[test]
fn test_chat_params_from_json_n_gt_one_with_stream_accepted() {
    let mut body = _chat_body_min("m");
    body["n"] = serde_json::json!(2);
    body["stream"] = serde_json::json!(true);
    let p = _expect_chat_ok(body);
    assert_eq!(p.n, Some(2));
    assert!(p.stream);
}

/// `n>1` body builder: a `StreamOutcome` carrying multiple `candidates`
/// produces a multi-entry `choices` array (one per candidate, each with
/// its own index/content/finish_reason); `usage` is the aggregate.
#[test]
fn test_build_chat_completion_body_emits_multi_candidate_choices() {
    use crate::queue::streaming::{CandidateData, StreamOutcome, UsageBlock};
    let outcome = StreamOutcome {
        text: String::new(),
        finish_reason: "stop".to_string(),
        usage: Some(UsageBlock {
            upstream_usage: None,
            gpu_second: None,
            images: None,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            prompt_tokens: 5,
            completion_tokens: 9,
            total_tokens: 14,
        }),
        attempt_id: "att".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: vec![
            CandidateData {
                text: "Alpha".to_string(),
                finish_reason: Some("stop".to_string()),
                logprobs: None,
                tool_calls: None,
                reasoning_content: None,
            },
            CandidateData {
                text: "Beta".to_string(),
                finish_reason: Some("length".to_string()),
                logprobs: None,
                tool_calls: None,
                reasoning_content: None,
            },
        ],
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let bytes = build_chat_completion_body("m", "req", &outcome, false).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let choices = v["choices"].as_array().expect("choices array");
    assert_eq!(choices.len(), 2);
    assert_eq!(choices[0]["index"], 0);
    assert_eq!(choices[0]["message"]["content"], "Alpha");
    assert_eq!(choices[0]["message"]["role"], "assistant");
    assert_eq!(choices[0]["finish_reason"], "stop");
    assert_eq!(choices[1]["index"], 1);
    assert_eq!(choices[1]["message"]["content"], "Beta");
    assert_eq!(choices[1]["finish_reason"], "length");
    // Aggregate usage (worker sums completion across candidates).
    assert_eq!(v["usage"]["completion_tokens"], 9);
    assert_eq!(v["usage"]["prompt_tokens"], 5);
}

/// H5 non-streaming: the multi-candidate body builder surfaces per-
/// candidate ``tool_calls`` on ``choices[i].message`` with
/// ``content: null``, matching OpenAI's non-streaming spec.
#[test]
fn test_build_chat_completion_body_per_candidate_tool_calls() {
    use crate::queue::streaming::{CandidateData, StreamOutcome, UsageBlock};
    let outcome = StreamOutcome {
        text: String::new(),
        finish_reason: "tool_calls".to_string(),
        usage: Some(UsageBlock {
            upstream_usage: None,
            gpu_second: None,
            images: None,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            prompt_tokens: 6,
            completion_tokens: 12,
            total_tokens: 18,
        }),
        attempt_id: "att".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: vec![
            CandidateData {
                text: String::new(),
                finish_reason: Some("tool_calls".to_string()),
                logprobs: None,
                tool_calls: Some(vec![serde_json::json!({
                    "id": "call_x",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"Tokyo\"}"
                    }
                })]),
                reasoning_content: None,
            },
            CandidateData {
                text: "plain answer".to_string(),
                finish_reason: Some("stop".to_string()),
                logprobs: None,
                tool_calls: None,
                reasoning_content: None,
            },
        ],
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let bytes = build_chat_completion_body("m", "req-tc", &outcome, false).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let c0 = &v["choices"][0];
    assert!(c0["message"]["content"].is_null());
    assert_eq!(
        c0["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(c0["finish_reason"], "tool_calls");
    let c1 = &v["choices"][1];
    assert_eq!(c1["message"]["content"], "plain answer");
    assert!(c1["message"].get("tool_calls").is_none());
    assert_eq!(c1["finish_reason"], "stop");
}

/// M4: per-candidate logprobs on the non-streaming ``n>1`` body — each
/// ``choices[i].logprobs`` is the OpenAI ``{content, refusal}`` envelope
/// built from that candidate's own slice (no longer ``null``).
#[test]
fn test_build_chat_completion_body_per_candidate_logprobs() {
    use crate::queue::streaming::{CandidateData, StreamOutcome, UsageBlock};
    let cand_lp = vec![serde_json::json!({
        "token": "x",
        "logprob": -1.0,
        "bytes": [120],
        "top_logprobs": [],
    })];
    let outcome = StreamOutcome {
        text: String::new(),
        finish_reason: "stop".to_string(),
        usage: Some(UsageBlock {
            upstream_usage: None,
            gpu_second: None,
            images: None,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            prompt_tokens: 3,
            completion_tokens: 4,
            total_tokens: 7,
        }),
        attempt_id: "att".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: vec![CandidateData {
            text: "x".to_string(),
            finish_reason: Some("stop".to_string()),
            logprobs: Some(cand_lp),
            tool_calls: None,
            reasoning_content: None,
        }],
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let bytes = build_chat_completion_body("m", "req-lp", &outcome, false).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let lps = &v["choices"][0]["logprobs"];
    assert!(!lps.is_null(), "candidate logprobs must surface (M4)");
    assert_eq!(lps["content"][0]["token"], "x");
}

// ── /v1/chat/completions M1 hardening (sampler + token cap types) ──
//
// Present-but-wrong-type sampler / max_tokens values must now 400
// rather than silently falling back to the default.

#[tokio::test]
async fn test_chat_rejects_string_max_completion_tokens() {
    let mut body = _chat_body_min("m");
    body["max_completion_tokens"] = serde_json::json!("16");
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["param"], "max_completion_tokens");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_chat_rejects_negative_max_completion_tokens() {
    let mut body = _chat_body_min("m");
    body["max_completion_tokens"] = serde_json::json!(-1);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["param"], "max_completion_tokens");
}

#[tokio::test]
async fn test_chat_rejects_float_max_completion_tokens() {
    let mut body = _chat_body_min("m");
    body["max_completion_tokens"] = serde_json::json!(1.5);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["param"], "max_completion_tokens");
}

#[tokio::test]
async fn test_chat_rejects_string_max_tokens_legacy() {
    let mut body = _chat_body_min("m");
    body["max_tokens"] = serde_json::json!("16");
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["param"], "max_tokens");
}

#[test]
fn test_chat_accepts_null_max_completion_tokens_falls_to_default() {
    // Explicit null must not 400 — falls back to the default.
    let mut body = _chat_body_min("m");
    body["max_completion_tokens"] = serde_json::Value::Null;
    let p = _expect_chat_ok(body);
    assert!(p.max_new_tokens > 0);
}

#[tokio::test]
async fn test_chat_rejects_string_temperature() {
    let mut body = _chat_body_min("m");
    body["temperature"] = serde_json::json!("0.5");
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["param"], "temperature");
}

#[tokio::test]
async fn test_chat_rejects_bool_temperature() {
    let mut body = _chat_body_min("m");
    body["temperature"] = serde_json::json!(true);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["param"], "temperature");
}

#[tokio::test]
async fn test_chat_rejects_string_top_p() {
    let mut body = _chat_body_min("m");
    body["top_p"] = serde_json::json!("0.9");
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["param"], "top_p");
}

#[test]
fn test_chat_accepts_null_temperature() {
    let mut body = _chat_body_min("m");
    body["temperature"] = serde_json::Value::Null;
    let p = _expect_chat_ok(body);
    assert!(p.temperature.is_none());
}

// ── /v1/chat/completions M13 hardening (tool-history shape) ────────
//
// Malformed tool_calls entries, misplaced tool_call_id, and lossy
// content-part validation must now surface as 400.

fn _chat_assistant_with_tool_calls(tcs: serde_json::Value) -> serde_json::Value {
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": serde_json::Value::Null, "tool_calls": tcs},
    ]);
    body
}

#[tokio::test]
async fn test_chat_rejects_tool_calls_entry_missing_id() {
    let body = _chat_assistant_with_tool_calls(serde_json::json!([
        {"type": "function", "function": {"name": "f", "arguments": "{}"}}
    ]));
    let v = _expect_chat_err(body).await;
    assert!(v["error"]["param"].as_str().unwrap().ends_with(".id"));
}

#[tokio::test]
async fn test_chat_rejects_tool_calls_entry_wrong_type() {
    let body = _chat_assistant_with_tool_calls(serde_json::json!([
        {"id": "abc", "type": "not_a_function", "function": {"name": "f", "arguments": "{}"}}
    ]));
    let v = _expect_chat_err(body).await;
    assert!(v["error"]["param"].as_str().unwrap().ends_with(".type"));
}

#[tokio::test]
async fn test_chat_rejects_tool_calls_entry_missing_function_object() {
    let body = _chat_assistant_with_tool_calls(serde_json::json!([
        {"id": "abc", "type": "function"}
    ]));
    let v = _expect_chat_err(body).await;
    assert!(v["error"]["param"].as_str().unwrap().ends_with(".function"));
}

#[tokio::test]
async fn test_chat_rejects_tool_calls_entry_missing_function_name() {
    let body = _chat_assistant_with_tool_calls(serde_json::json!([
        {"id": "abc", "type": "function", "function": {"arguments": "{}"}}
    ]));
    let v = _expect_chat_err(body).await;
    assert!(v["error"]["param"]
        .as_str()
        .unwrap()
        .ends_with("function.name"));
}

#[tokio::test]
async fn test_chat_rejects_tool_calls_entry_non_string_arguments() {
    // OpenAI ships arguments as a JSON-string; an object must reject.
    let body = _chat_assistant_with_tool_calls(serde_json::json!([
        {"id": "abc", "type": "function", "function": {"name": "f", "arguments": {"k": 1}}}
    ]));
    let v = _expect_chat_err(body).await;
    assert!(v["error"]["param"]
        .as_str()
        .unwrap()
        .ends_with("function.arguments"));
}

#[test]
fn test_chat_accepts_well_formed_tool_calls() {
    let body = _chat_assistant_with_tool_calls(serde_json::json!([
        {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    ]));
    let p = _expect_chat_ok(body);
    assert!(p.messages[1].tool_calls.is_some());
}

#[tokio::test]
async fn test_chat_rejects_tool_call_id_on_user_role() {
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": "hi", "tool_call_id": "call_1"},
    ]);
    let v = _expect_chat_err(body).await;
    assert!(v["error"]["param"]
        .as_str()
        .unwrap()
        .ends_with(".tool_call_id"));
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_chat_rejects_missing_tool_call_id_on_tool_role() {
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": serde_json::Value::Null, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ]},
        {"role": "tool", "content": "result"},
    ]);
    let v = _expect_chat_err(body).await;
    assert!(v["error"]["param"]
        .as_str()
        .unwrap()
        .ends_with(".tool_call_id"));
}

#[test]
fn test_chat_accepts_tool_call_id_on_tool_role() {
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": serde_json::Value::Null, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ]},
        {"role": "tool", "content": "result", "tool_call_id": "call_1"},
    ]);
    let p = _expect_chat_ok(body);
    assert_eq!(p.messages[2].tool_call_id.as_deref(), Some("call_1"));
}

#[tokio::test]
async fn test_chat_rejects_text_part_with_missing_text() {
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": [{"type": "text"}]},
    ]);
    let v = _expect_chat_err(body).await;
    assert!(v["error"]["param"].as_str().unwrap().ends_with(".text"));
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_chat_rejects_text_part_with_non_string_text() {
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": [{"type": "text", "text": 42}]},
    ]);
    let v = _expect_chat_err(body).await;
    assert!(v["error"]["param"].as_str().unwrap().ends_with(".text"));
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_chat_rejects_content_part_with_missing_type() {
    let mut body = _chat_body_min("m");
    body["messages"] = serde_json::json!([
        {"role": "user", "content": [{"text": "hi"}]},
    ]);
    let v = _expect_chat_err(body).await;
    assert!(v["error"]["param"].as_str().unwrap().ends_with(".type"));
}

// ── /v1/completions ──────────────────────────────────────────────

fn _completions_body_min(model: &str) -> serde_json::Value {
    serde_json::json!({"model": model, "prompt": "Once upon a time"})
}

async fn _completions_err(body: serde_json::Value) -> serde_json::Value {
    let resp = match completions_params_from_json(&body) {
        CompletionsParamsResult::Ok(_) => panic!("expected Err"),
        CompletionsParamsResult::Err(r) => r,
    };
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[test]
fn test_completions_params_ok_defaults() {
    match completions_params_from_json(&_completions_body_min("m")) {
        CompletionsParamsResult::Ok(p) => {
            assert_eq!(p.model, "m");
            assert_eq!(p.prompt, "Once upon a time");
            assert_eq!(p.max_new_tokens, 16); // OpenAI default
        }
        CompletionsParamsResult::Err(_) => panic!("expected Ok"),
    }
}

#[test]
fn test_completions_params_parses_sampling() {
    let mut body = _completions_body_min("m");
    body["max_tokens"] = serde_json::json!(64);
    body["temperature"] = serde_json::json!(0.5);
    body["stop"] = serde_json::json!(["\n\n"]);
    match completions_params_from_json(&body) {
        CompletionsParamsResult::Ok(p) => {
            assert_eq!(p.max_new_tokens, 64);
            assert_eq!(p.temperature, Some(0.5));
            assert_eq!(p.stop.as_deref(), Some(&["\n\n".to_string()][..]));
        }
        CompletionsParamsResult::Err(_) => panic!("expected Ok"),
    }
}

/// ``stream_options.include_usage`` on /v1/completions. A streamed response
/// cannot carry usage in headers, so this flag is the only surface on which
/// a streamed completion reports what it consumed.
#[test]
fn test_completions_params_accepts_stream_options_include_usage() {
    let mut body = _completions_body_min("m");
    assert!(matches!(
        completions_params_from_json(&body),
        CompletionsParamsResult::Ok(ref p) if !p.stream_include_usage
    ));
    body["stream"] = serde_json::json!(true);
    body["stream_options"] = serde_json::json!({"include_usage": true});
    match completions_params_from_json(&body) {
        CompletionsParamsResult::Ok(p) => {
            assert!(p.stream);
            assert!(p.stream_include_usage);
        }
        CompletionsParamsResult::Err(_) => panic!("expected Ok"),
    }
}

#[tokio::test]
async fn test_completions_rejects_stream_options_unknown_keys_and_types() {
    let mut body = _completions_body_min("m");
    body["stream_options"] = serde_json::json!({"foo": 1});
    let v = _completions_err(body.clone()).await;
    assert_eq!(v["error"]["param"], "stream_options.foo");

    body["stream_options"] = serde_json::json!({"include_usage": "yes"});
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "stream_options.include_usage");
}

#[tokio::test]
async fn test_completions_missing_model() {
    let v = _completions_err(serde_json::json!({"prompt": "hi"})).await;
    assert_eq!(v["error"]["param"], "model");
}

#[tokio::test]
async fn test_completions_missing_prompt() {
    let v = _completions_err(serde_json::json!({"model": "m"})).await;
    assert_eq!(v["error"]["param"], "prompt");
}

#[test]
fn test_completions_accepts_stream() {
    let mut body = _completions_body_min("m");
    body["stream"] = serde_json::json!(true);
    match completions_params_from_json(&body) {
        CompletionsParamsResult::Ok(p) => assert!(p.stream),
        CompletionsParamsResult::Err(_) => panic!("expected Ok"),
    }
}

#[tokio::test]
async fn test_completions_rejects_n_gt_one() {
    let mut body = _completions_body_min("m");
    body["n"] = serde_json::json!(2);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "n");
}

#[tokio::test]
async fn test_completions_rejects_batched_array_prompt() {
    let mut body = _completions_body_min("m");
    body["prompt"] = serde_json::json!(["a", "b"]);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "prompt");
    assert_eq!(v["error"]["code"], "unsupported_field");
}

#[test]
fn test_build_text_completion_body_shape() {
    let outcome = crate::queue::streaming::StreamOutcome {
        text: "a continuation".to_string(),
        finish_reason: "length".to_string(),
        usage: Some(crate::queue::streaming::UsageBlock {
            upstream_usage: None,
            gpu_second: None,
            images: None,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            prompt_tokens: 4,
            completion_tokens: 16,
            total_tokens: 20,
        }),
        attempt_id: "att".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let bytes = build_text_completion_body("m", "req-1", &outcome).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["object"], "text_completion");
    assert!(v["id"].as_str().unwrap().starts_with("cmpl-"));
    assert_eq!(v["choices"][0]["text"], "a continuation");
    assert_eq!(v["choices"][0]["index"], 0);
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    // H3: ``logprobs`` is rejected at the input parser, so the
    // response body no longer carries an always-null ``logprobs``.
    assert!(
        v["choices"][0]
            .as_object()
            .unwrap()
            .get("logprobs")
            .is_none(),
        "'logprobs' should not appear in /v1/completions responses",
    );
    assert_eq!(v["usage"]["total_tokens"], 20);
    assert!(v["system_fingerprint"].is_string());
}

// ── /v1/completions H3 hardening ─────────────────────────────────
//
// Strict allow-list + present-but-wrong-type rejection. These cases
// previously silently coerced or dropped — they must now 400.

#[tokio::test]
async fn test_completions_rejects_echo() {
    let mut body = _completions_body_min("m");
    body["echo"] = serde_json::json!(true);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "echo");
    assert_eq!(v["error"]["code"], "unsupported_field");
}

#[tokio::test]
async fn test_completions_rejects_suffix() {
    let mut body = _completions_body_min("m");
    body["suffix"] = serde_json::json!("...");
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "suffix");
    assert_eq!(v["error"]["code"], "unsupported_field");
}

#[tokio::test]
async fn test_completions_rejects_logprobs() {
    let mut body = _completions_body_min("m");
    body["logprobs"] = serde_json::json!(5);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "logprobs");
    assert_eq!(v["error"]["code"], "unsupported_field");
}

#[tokio::test]
async fn test_completions_rejects_best_of() {
    let mut body = _completions_body_min("m");
    body["best_of"] = serde_json::json!(3);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "best_of");
    assert_eq!(v["error"]["code"], "unsupported_field");
}

#[tokio::test]
async fn test_completions_rejects_unknown_top_level_field() {
    let mut body = _completions_body_min("m");
    body["foo_bar"] = serde_json::json!(1);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "foo_bar");
    assert_eq!(v["error"]["code"], "unsupported_field");
}

#[tokio::test]
async fn test_completions_rejects_non_bool_stream_string() {
    let mut body = _completions_body_min("m");
    body["stream"] = serde_json::json!("true");
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "stream");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_completions_rejects_non_bool_stream_int() {
    let mut body = _completions_body_min("m");
    body["stream"] = serde_json::json!(1);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "stream");
}

#[test]
fn test_completions_accepts_n_one() {
    // n:1 is a no-op accept (it's the implicit default).
    let mut body = _completions_body_min("m");
    body["n"] = serde_json::json!(1);
    match completions_params_from_json(&body) {
        CompletionsParamsResult::Ok(_) => {}
        CompletionsParamsResult::Err(_) => panic!("expected Ok for n=1"),
    }
}

#[tokio::test]
async fn test_completions_rejects_n_zero() {
    let mut body = _completions_body_min("m");
    body["n"] = serde_json::json!(0);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "n");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_completions_rejects_non_integer_n_string() {
    let mut body = _completions_body_min("m");
    body["n"] = serde_json::json!("2");
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "n");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_completions_rejects_non_integer_n_float() {
    let mut body = _completions_body_min("m");
    body["n"] = serde_json::json!(1.5);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "n");
}

#[tokio::test]
async fn test_completions_rejects_negative_max_tokens() {
    let mut body = _completions_body_min("m");
    body["max_tokens"] = serde_json::json!(-1);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "max_tokens");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_completions_rejects_string_max_tokens() {
    let mut body = _completions_body_min("m");
    body["max_tokens"] = serde_json::json!("16");
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "max_tokens");
}

#[test]
fn test_completions_accepts_null_max_tokens() {
    // Explicit null must not 400 — it falls back to the default.
    let mut body = _completions_body_min("m");
    body["max_tokens"] = serde_json::Value::Null;
    match completions_params_from_json(&body) {
        CompletionsParamsResult::Ok(p) => assert_eq!(p.max_new_tokens, 16),
        CompletionsParamsResult::Err(_) => panic!("expected Ok"),
    }
}

#[tokio::test]
async fn test_completions_rejects_string_temperature() {
    let mut body = _completions_body_min("m");
    body["temperature"] = serde_json::json!("0.5");
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "temperature");
}

#[tokio::test]
async fn test_completions_rejects_negative_temperature() {
    let mut body = _completions_body_min("m");
    body["temperature"] = serde_json::json!(-0.1);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "temperature");
}

#[tokio::test]
async fn test_completions_rejects_top_p_out_of_range() {
    let mut body = _completions_body_min("m");
    body["top_p"] = serde_json::json!(1.5);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "top_p");
}

#[tokio::test]
async fn test_completions_rejects_string_top_p() {
    let mut body = _completions_body_min("m");
    body["top_p"] = serde_json::json!("0.9");
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "top_p");
}

#[tokio::test]
async fn test_completions_rejects_mixed_stop_array() {
    let mut body = _completions_body_min("m");
    body["stop"] = serde_json::json!(["a", 1]);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "stop");
    assert_eq!(v["error"]["code"], "invalid_request");
}

#[tokio::test]
async fn test_completions_rejects_string_frequency_penalty() {
    let mut body = _completions_body_min("m");
    body["frequency_penalty"] = serde_json::json!("0.5");
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "frequency_penalty");
}

#[tokio::test]
async fn test_completions_rejects_out_of_range_presence_penalty() {
    let mut body = _completions_body_min("m");
    body["presence_penalty"] = serde_json::json!(3.0);
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "presence_penalty");
}

#[tokio::test]
async fn test_completions_rejects_string_seed() {
    let mut body = _completions_body_min("m");
    body["seed"] = serde_json::json!("42");
    let v = _completions_err(body).await;
    assert_eq!(v["error"]["param"], "seed");
}

#[test]
fn test_completions_preserves_negative_seed() {
    let mut body = _completions_body_min("m");
    body["seed"] = serde_json::json!(-1);
    match completions_params_from_json(&body) {
        CompletionsParamsResult::Ok(params) => assert_eq!(params.seed, Some(-1)),
        CompletionsParamsResult::Err(_) => panic!("expected Ok"),
    }
}

/// `temperature` on every generation body parser (chat, completions,
/// native generate; streaming and non-streaming share them):
/// any finite number >= 0 is accepted, as the worker accepts it, and a
/// negative, non-finite-looking or non-numeric value is a 400 naming the
/// param and the range.
#[tokio::test]
async fn test_temperature_range_is_the_same_on_every_generation_parser() {
    type Accepted = fn(&serde_json::Value) -> Option<f32>;
    let parsers: [(&str, serde_json::Value, Accepted); 3] = [
        ("chat", _chat_body_min("m"), |body| {
            _expect_chat_ok(body.clone()).temperature
        }),
        (
            "completions",
            _completions_body_min("m"),
            |body| match completions_params_from_json(body) {
                CompletionsParamsResult::Ok(p) => p.temperature,
                CompletionsParamsResult::Err(_) => panic!("completions refused {body}"),
            },
        ),
        (
            "generate",
            json!({"prompt": "hi", "max_new_tokens": 8}),
            |body| _expect_generate_ok(body).temperature,
        ),
    ];
    for (route, base, accepted) in parsers {
        for stream in [false, true] {
            for (value, want) in [
                (json!(0), 0.0_f32),
                (json!(0.0), 0.0),
                (json!(1), 1.0),
                (json!(2.0), 2.0),
                (json!(100.5), 100.5),
            ] {
                let mut body = base.clone();
                body["stream"] = json!(stream);
                body["temperature"] = value.clone();
                assert_eq!(accepted(&body), Some(want), "{route} {value}");
            }
            for value in [
                json!(-0.01),
                json!(-1),
                json!(1e39),
                json!("0.5"),
                json!(true),
                json!([0.5]),
            ] {
                let mut body = base.clone();
                body["stream"] = json!(stream);
                body["temperature"] = value.clone();
                let err = match route {
                    "chat" => _expect_chat_err(body).await,
                    "completions" => _completions_err(body).await,
                    _ => _expect_generate_err(&body).await,
                };
                assert_eq!(err["error"]["param"], "temperature", "{route} {value}");
                assert_eq!(err["error"]["code"], "invalid_request", "{route} {value}");
                assert_eq!(
                    err["error"]["message"], "'temperature' must be a finite number >= 0",
                    "{route} {value}"
                );
            }
        }
    }
}

/// ``n=0`` rejects as invalid_request (must be positive).
#[tokio::test]
async fn test_chat_params_from_json_rejects_n_zero() {
    let mut body = _chat_body_min("m");
    body["n"] = serde_json::json!(0);
    let v = _expect_chat_err(body).await;
    assert_eq!(v["error"]["code"], "invalid_request");
    assert_eq!(v["error"]["param"], "n");
}

#[test]
fn test_chat_params_from_json_accepts_stop_string_or_array() {
    let mut body = _chat_body_min("m");
    body["stop"] = serde_json::json!("</s>");
    let p = _expect_chat_ok(body);
    assert_eq!(p.stop.as_deref(), Some(&["</s>".to_string()][..]));

    let mut body = _chat_body_min("m");
    body["stop"] = serde_json::json!(["a", "b"]);
    let p = _expect_chat_ok(body);
    assert_eq!(p.stop.as_deref().unwrap().len(), 2);
}

#[test]
fn test_build_chat_completion_body_composes_openai_shape() {
    let outcome = crate::queue::streaming::StreamOutcome {
        text: "Hi there!".to_string(),
        finish_reason: "stop".to_string(),
        usage: Some(crate::queue::streaming::UsageBlock {
            upstream_usage: None,
            gpu_second: None,
            images: None,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            prompt_tokens: 5,
            completion_tokens: 3,
            total_tokens: 8,
        }),
        attempt_id: "att-xyz".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let bytes = build_chat_completion_body("Qwen/Qwen3-4B-Instruct-2507", "req-1", &outcome, false)
        .expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["model"], "Qwen/Qwen3-4B-Instruct-2507");
    assert_eq!(v["id"], "chatcmpl-req-1");
    assert_eq!(v["choices"][0]["index"], 0);
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(v["choices"][0]["message"]["content"], "Hi there!");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    // OpenAI always includes `logprobs` (null when not requested).
    assert!(v["choices"][0]["logprobs"].is_null());
    // OpenAI response envelope always carries `system_fingerprint`;
    // it is now a meaningful, non-null per-(model, build) value.
    assert!(
        v.as_object().unwrap().contains_key("system_fingerprint"),
        "system_fingerprint must be present in the blocking body"
    );
    let fp = v["system_fingerprint"]
        .as_str()
        .expect("non-null fingerprint");
    assert!(
        fp.starts_with("fp_"),
        "fingerprint must be the fp_ form, got {fp}"
    );
    assert_eq!(v["usage"]["prompt_tokens"], 5);
    assert_eq!(v["usage"]["completion_tokens"], 3);
    assert_eq!(v["usage"]["total_tokens"], 8);
}

#[test]
fn test_system_fingerprint_is_stable_and_model_sensitive() {
    let a = system_fingerprint("Qwen/Qwen3-4B-Instruct-2507");
    // Stable for a fixed (model, gateway build).
    assert_eq!(a, system_fingerprint("Qwen/Qwen3-4B-Instruct-2507"));
    assert!(a.starts_with("fp_"));
    // Changes when the model changes (different backend config).
    assert_ne!(a, system_fingerprint("BAAI/bge-m3"));
}

/// ``content_filter`` and ``function_call`` are valid OpenAI finish
/// reasons emitted by the worker (see
/// ``queue::streaming::is_known_finish_reason``). They must pass
/// through unchanged rather than collapse to ``stop`` — otherwise a
/// safety-stopped completion is silently reported to the client as a
/// clean stop.
#[test]
fn test_map_chat_finish_reason_preserves_content_filter() {
    assert_eq!(map_chat_finish_reason("content_filter"), "content_filter");
    assert_eq!(map_chat_finish_reason("function_call"), "function_call");
}

/// When the worker returned per-token logprobs the non-streaming body
/// surfaces them in the OpenAI ``{content: [...], refusal: null}``
/// shape on ``choices[0].logprobs`` — previously hardcoded null.
#[test]
fn test_build_chat_completion_body_emits_logprobs() {
    let outcome = crate::queue::streaming::StreamOutcome {
        text: "Hi".to_string(),
        finish_reason: "stop".to_string(),
        usage: Some(crate::queue::streaming::UsageBlock {
            upstream_usage: None,
            gpu_second: None,
            images: None,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            prompt_tokens: 1,
            completion_tokens: 1,
            total_tokens: 2,
        }),
        attempt_id: "a".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: Some(vec![serde_json::json!({
            "token": "Hi",
            "logprob": -0.5,
            "bytes": [72, 105],
            "top_logprobs": [],
        })]),
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let bytes = build_chat_completion_body("m", "r", &outcome, false).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let lp = &v["choices"][0]["logprobs"];
    assert!(lp["content"].is_array(), "logprobs.content must be present");
    assert_eq!(lp["content"][0]["token"], "Hi");
    assert_eq!(lp["content"][0]["logprob"], -0.5);
    assert!(lp["refusal"].is_null());
}

/// No logprobs requested → ``choices[0].logprobs`` stays null.
#[test]
fn test_build_chat_completion_body_logprobs_null_when_absent() {
    let outcome = crate::queue::streaming::StreamOutcome {
        text: "Hi".to_string(),
        finish_reason: "stop".to_string(),
        usage: Some(crate::queue::streaming::UsageBlock {
            upstream_usage: None,
            gpu_second: None,
            images: None,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            prompt_tokens: 1,
            completion_tokens: 1,
            total_tokens: 2,
        }),
        attempt_id: "a".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let bytes = build_chat_completion_body("m", "r", &outcome, false).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(v["choices"][0]["logprobs"].is_null());
}

/// The buffered chat body reports the worker's reasoning count whether or
/// not the request asked for the reasoning text, and leaves the counts
/// that settle a request untouched.
#[test]
fn test_build_chat_completion_body_reports_reasoning_tokens() {
    let usage: crate::queue::streaming::UsageBlock = serde_json::from_value(json!({
        "prompt_tokens": 4,
        "completion_tokens": 9,
        "total_tokens": 13,
        "completion_tokens_details": {"reasoning_tokens": 6},
    }))
    .expect("decodes");
    let outcome = crate::queue::streaming::StreamOutcome {
        text: "Hi".to_string(),
        finish_reason: "length".to_string(),
        usage: Some(usage),
        attempt_id: "a".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    for include_reasoning in [false, true] {
        let bytes = build_chat_completion_body("m", "r", &outcome, include_reasoning).expect("ok");
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            v["usage"],
            json!({
                "prompt_tokens": 4,
                "completion_tokens": 9,
                "total_tokens": 13,
                "completion_tokens_details": {"reasoning_tokens": 6},
            })
        );
    }
}

#[test]
fn test_build_chat_completion_body_surfaces_reasoning_only_when_collected() {
    use crate::queue::streaming::CandidateData;
    let mut outcome = crate::queue::streaming::StreamOutcome {
        text: "Hi".to_string(),
        finish_reason: "stop".to_string(),
        usage: Some(crate::queue::streaming::UsageBlock {
            upstream_usage: None,
            gpu_second: None,
            images: None,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            prompt_tokens: 1,
            completion_tokens: 1,
            total_tokens: 2,
        }),
        attempt_id: "a".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let bytes = build_chat_completion_body("m", "r", &outcome, true).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(v["choices"][0]["message"]
        .get("reasoning_content")
        .is_none());

    outcome.reasoning.insert(0, "why".to_string());
    let bytes = build_chat_completion_body("m", "r", &outcome, true).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["choices"][0]["message"]["reasoning_content"], "why");
    assert_eq!(v["choices"][0]["message"]["content"], "Hi");

    let bytes = build_chat_completion_body("m", "r", &outcome, false).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(v["choices"][0]["message"]
        .get("reasoning_content")
        .is_none());

    outcome.candidates = vec![
        CandidateData {
            text: "Alpha".to_string(),
            finish_reason: Some("stop".to_string()),
            logprobs: None,
            tool_calls: None,
            reasoning_content: Some("because".to_string()),
        },
        CandidateData {
            text: "Beta".to_string(),
            finish_reason: Some("stop".to_string()),
            logprobs: None,
            tool_calls: None,
            reasoning_content: None,
        },
    ];
    let bytes = build_chat_completion_body("m", "r", &outcome, true).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["choices"][0]["message"]["reasoning_content"], "because");
    assert!(v["choices"][1]["message"]
        .get("reasoning_content")
        .is_none());

    let bytes = build_chat_completion_body("m", "r", &outcome, false).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(v["choices"][0]["message"]
        .get("reasoning_content")
        .is_none());
}

/// When the worker observed tool-call deltas across the stream
/// the aggregated chat-completion body surfaces them on
/// ``choices[0].message.tool_calls`` with ``finish_reason:
/// "tool_calls"``. ``message.content`` is JSON ``null`` (not the
/// empty string) to match OpenAI's contract.
#[test]
fn test_chat_completion_body_aggregates_tool_calls() {
    let outcome = crate::queue::streaming::StreamOutcome {
        text: String::new(),
        finish_reason: "tool_calls".to_string(),
        usage: Some(crate::queue::streaming::UsageBlock {
            upstream_usage: None,
            gpu_second: None,
            images: None,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            prompt_tokens: 7,
            completion_tokens: 11,
            total_tokens: 18,
        }),
        attempt_id: "att".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: Some(vec![crate::queue::streaming::AggregatedToolCall {
            index: 0,
            id: "call_xyz".to_string(),
            kind: "function".to_string(),
            name: "get_weather".to_string(),
            arguments: r#"{"city":"Paris"}"#.to_string(),
        }]),
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let bytes = build_chat_completion_body("m", "req-tc", &outcome, false).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    let msg = &v["choices"][0]["message"];
    assert_eq!(msg["role"], "assistant");
    assert!(msg["content"].is_null());
    let calls = msg["tool_calls"].as_array().expect("tool_calls array");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "call_xyz");
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Paris"}"#);
}

#[tokio::test]
async fn test_build_chat_completion_body_missing_usage_500() {
    let outcome = crate::queue::streaming::StreamOutcome {
        text: "ok".to_string(),
        finish_reason: "stop".to_string(),
        usage: None,
        attempt_id: "att".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let resp =
        build_chat_completion_body("m", "req-1", &outcome, false).expect_err("missing usage");
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = axum::body::to_bytes(resp.into_body(), 16 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["code"], "malformed_worker_response");
}

#[test]
fn test_map_chat_finish_reason_collapses_to_openai_vocab() {
    assert_eq!(map_chat_finish_reason("stop"), "stop");
    assert_eq!(map_chat_finish_reason("length"), "length");
    // SIE-native ``cancelled`` / ``error`` aren't valid OpenAI
    // finish reasons; they collapse to ``stop`` so SDKs that
    // strictly validate the enum still parse the response. (Error
    // outcomes never reach the success body path.)
    assert_eq!(map_chat_finish_reason("cancelled"), "stop");
    assert_eq!(map_chat_finish_reason("weird-future-value"), "stop");
}

// ── Fix 5: 429 rate_limit_error for KV-saturated + pool-full path

#[tokio::test]
async fn test_build_streaming_error_response_provisioning_is_provisioning() {
    let err = StreamingDriverErr::Provisioning {
        requested_model: "acme/m".to_string(),
        estimate: provisioning_estimate_of(280),
    };
    let resp = build_streaming_error_response(&err, RouteKind::Compatibility);
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(resp.headers().get("retry-after").unwrap(), "280");
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        err_code::PROVISIONING
    );

    let body = axum::body::to_bytes(resp.into_body(), 16 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["type"], oai_type::SERVER_ERROR);
    assert_eq!(v["error"]["code"], oai_code::PROVISIONING);
    assert_eq!(
        v["error"]["message"],
        "Capacity for model 'acme/m' is starting. Retry after the number of seconds in Retry-After."
    );
}

#[tokio::test]
async fn test_build_streaming_publish_failed_for_sse_is_transport_failure() {
    let resp = build_streaming_publish_failed_for_sse(
        "backpressure: lane is full",
        Some(BACKPRESSURE_RETRY_AFTER),
    );
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        resp.headers().get("retry-after").unwrap(),
        BACKPRESSURE_RETRY_AFTER
    );
    assert!(resp.headers().get("x-sie-error-code").is_none());

    let body = axum::body::to_bytes(resp.into_body(), 16 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["type"], oai_type::SERVER_ERROR);
    assert_eq!(v["error"]["code"], oai_code::TRANSPORT_FAILURE);
}

/// ``rate_limit_exceeded`` worker code maps to 429 with the OpenAI
/// ``rate_limit_error`` envelope ``type`` and the
/// ``rate_limit_exceeded`` ``code`` discriminator. The
/// :func:`build_streaming_error_response` helper also stamps a
/// ``Retry-After: 1`` header so the SDK retries with bounded
/// backoff.
#[tokio::test]
async fn test_build_streaming_error_response_rate_limit_returns_429() {
    let err = StreamingDriverErr::WorkerError {
        code: "rate_limit_exceeded".to_string(),
        message: "KV cache saturated and pool republish failed".to_string(),
        param: None,
        retry_after_s: None,
        request_id: "req-rl-1".to_string(),
        attempt_id: "att-rl-1".to_string(),
        reason: None,
    };
    let resp = build_streaming_error_response(&err, RouteKind::Compatibility);
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    // Retry-After header is mandatory on 429 per the OpenAI contract.
    let retry = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok());
    assert_eq!(retry, Some("1"), "missing Retry-After header on 429");
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        err_code::RATE_LIMIT
    );
    let body = axum::body::to_bytes(resp.into_body(), 16 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    // OpenAI envelope: {"error": {"message", "type", "param", "code"}}
    let err_obj = v.get("error").expect("error envelope");
    assert_eq!(err_obj["type"], "rate_limit_error");
    assert_eq!(err_obj["code"], "rate_limit_exceeded");
    // ``param`` is non-field-specific for this failure mode.
    assert!(err_obj["param"].is_null(), "param must be null on 429");
    // SIE-native attempt_id is preserved alongside the envelope so
    // SIE-aware SDKs can correlate retries.
    assert_eq!(err_obj["attempt_id"], "att-rl-1");
}

/// A remote worker whose rate or concurrency cap for its upstream is
/// reached answers `rate_limit_exceeded` with the limiter's wait and the
/// `upstream_busy` class: a 429 that keeps both.
#[tokio::test]
async fn test_upstream_cap_refusal_returns_429_with_the_workers_wait() {
    let err = StreamingDriverErr::WorkerError {
        code: oai_code::RATE_LIMIT_EXCEEDED.to_string(),
        message: "the request rate cap for the upstream is reached, please retry".to_string(),
        param: None,
        retry_after_s: Some(9),
        request_id: "req-cap-1".to_string(),
        attempt_id: "att-cap-1".to_string(),
        reason: Some(UpstreamFailureReason::Busy),
    };
    let resp = build_streaming_error_response(&err, RouteKind::Compatibility);
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(resp.headers().get("retry-after").unwrap(), "9");
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        err_code::RATE_LIMIT
    );
    let body = axum::body::to_bytes(resp.into_body(), 16 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["type"], oai_type::RATE_LIMIT);
    assert_eq!(v["error"]["code"], oai_code::RATE_LIMIT_EXCEEDED);
    assert_eq!(v["error"]["reason"], "upstream_busy");
    assert_eq!(
        v["error"]["message"],
        "the request rate cap for the upstream is reached, please retry"
    );
}

#[tokio::test]
async fn test_oversized_generate_payload_worker_error_returns_413() {
    let err = StreamingDriverErr::WorkerError {
        code: PAYLOAD_TOO_LARGE_ERROR_CODE.to_string(),
        message: "referenced payload exceeds the worker size limit".to_string(),
        param: None,
        retry_after_s: None,
        request_id: "req-large-1".to_string(),
        attempt_id: "att-large-1".to_string(),
        reason: None,
    };
    let response = build_streaming_error_response(&err, RouteKind::Compatibility);

    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        response.headers().get("x-sie-error-code").unwrap(),
        PAYLOAD_TOO_LARGE_ERROR_CODE
    );
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["error"]["type"], oai_type::INVALID_REQUEST);
    assert_eq!(value["error"]["code"], oai_code::INVALID_REQUEST);
    assert_eq!(value["error"]["attempt_id"], "att-large-1");
}

#[tokio::test]
async fn test_an_input_too_long_generation_worker_error_returns_400() {
    let err = StreamingDriverErr::WorkerError {
        code: INPUT_TOO_LONG_ERROR_CODE.to_string(),
        message: "the rendered prompt exceeds the model's input limit".to_string(),
        param: Some("prompt".to_string()),
        retry_after_s: None,
        request_id: "req-too-long-1".to_string(),
        attempt_id: "att-too-long-1".to_string(),
        reason: None,
    };
    // The native generate route keeps the body it has always sent.
    let response = build_streaming_error_response(&err, RouteKind::Native);

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(response.headers().get("retry-after").is_none());
    assert!(response.headers().get("x-sie-error-code").is_none());
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["error"]["code"], INPUT_TOO_LONG_ERROR_CODE);
    assert_eq!(value["error"]["type"], "context_length_exceeded");
    assert_eq!(
        value["error"]["message"],
        "the rendered prompt exceeds the model's input limit"
    );
    assert_eq!(value["error"]["attempt_id"], "att-too-long-1");
}

#[tokio::test]
async fn test_streaming_unsupported_field_preserves_exact_parameter() {
    let err = StreamingDriverErr::WorkerError {
        code: oai_code::UNSUPPORTED_FIELD.to_string(),
        message: "top_k is unavailable".to_string(),
        param: Some("top_k".to_string()),
        retry_after_s: None,
        request_id: "req-unsupported-1".to_string(),
        attempt_id: "att-unsupported-1".to_string(),
        reason: None,
    };
    let response = build_streaming_error_response(&err, RouteKind::Compatibility);

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(response.headers().get("retry-after").is_none());
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["error"]["code"], oai_code::UNSUPPORTED_FIELD);
    assert_eq!(value["error"]["param"], "top_k");
    assert_eq!(value["error"]["attempt_id"], "att-unsupported-1");
}

/// The cold-start quota refusal must reach the wire with NO Retry-After:
/// the blanket 429 header block previously stamped `Retry-After: 1` on it,
/// re-creating the exact auto-retry hot loop the hourly ceiling exists to
/// prevent (review finding) — and the envelope code must be the typed
/// refusal, never a generic `inference_error`.
#[tokio::test]
async fn test_streaming_cold_start_refusal_is_429_without_retry_after() {
    let err = StreamingDriverErr::WorkerError {
        code: COLD_START_RATE_LIMITED_ERROR_CODE.to_string(),
        message: "org exceeded its sealed cold-starts-per-hour ceiling".to_string(),
        param: None,
        retry_after_s: None,
        request_id: "req-cold-1".to_string(),
        attempt_id: "att-cold-1".to_string(),
        reason: None,
    };
    let resp = build_streaming_error_response(&err, RouteKind::Compatibility);

    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(resp.headers().get("retry-after").is_none());
    let body = axum::body::to_bytes(resp.into_body(), 16 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["type"], oai_type::RATE_LIMIT);
    assert_eq!(v["error"]["code"], COLD_START_RATE_LIMITED_ERROR_CODE);
}

/// The worker's typed ``empty_model_output`` terminal (#3136) must reach
/// buffered consumers verbatim — not flattened to the generic
/// ``inference_error`` fallback — with the same 500 / ``server_error`` /
/// no-Retry-After convention buffered inference errors already use
/// (terminal, not a capacity state).
#[tokio::test]
async fn test_streaming_empty_model_output_code_preserved_on_buffered_path() {
    let err = StreamingDriverErr::WorkerError {
        code: oai_code::EMPTY_MODEL_OUTPUT.to_string(),
        message: "model produced no visible output text".to_string(),
        param: None,
        retry_after_s: None,
        request_id: "req-empty-1".to_string(),
        attempt_id: "att-empty-1".to_string(),
        reason: None,
    };
    let resp = build_streaming_error_response(&err, RouteKind::Compatibility);

    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    // Terminal code: never a retry hint.
    assert!(resp.headers().get("retry-after").is_none());
    assert_eq!(
        resp.headers().get("x-sie-request-id").unwrap(),
        "req-empty-1"
    );
    let body = axum::body::to_bytes(resp.into_body(), 16 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["type"], oai_type::SERVER_ERROR);
    assert_eq!(v["error"]["code"], oai_code::EMPTY_MODEL_OUTPUT);
    assert_eq!(v["error"]["attempt_id"], "att-empty-1");
    // The retry classifier must keep treating it as terminal.
    assert_eq!(
        worker_error_retry_after(oai_code::EMPTY_MODEL_OUTPUT, None),
        None
    );
}

#[tokio::test]
async fn test_streaming_model_load_failed_uses_terminal_sdk_contract() {
    let err = StreamingDriverErr::WorkerError {
        code: MODEL_LOAD_FAILED_ERROR_CODE.to_string(),
        message: "SENSITIVE_WORKER_FAILURE_SENTINEL".to_string(),
        param: None,
        retry_after_s: None,
        request_id: "req-load-failed-1".to_string(),
        attempt_id: "att-load-failed-1".to_string(),
        reason: None,
    };
    let resp = build_streaming_error_response(&err, RouteKind::Compatibility);

    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        resp.headers().get("x-sie-error-code").unwrap(),
        MODEL_LOAD_FAILED_ERROR_CODE
    );
    assert_eq!(
        resp.headers().get("x-sie-request-id").unwrap(),
        "req-load-failed-1"
    );
    assert!(resp.headers().get("retry-after").is_none());

    let body = axum::body::to_bytes(resp.into_body(), 16 * 1024)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["error"]["code"], MODEL_LOAD_FAILED_ERROR_CODE);
    assert_eq!(value["error"]["message"], MODEL_LOAD_FAILED_PUBLIC_MESSAGE);
    assert_eq!(value["error"]["error_class"], MODEL_LOAD_FAILED_ERROR_CODE);
    assert_eq!(value["error"]["attempts"], 1);
    assert_eq!(value["error"]["permanent"], true);
    assert!(!String::from_utf8_lossy(&body).contains("SENSITIVE_WORKER_FAILURE_SENTINEL"));
}

#[tokio::test]
async fn test_streaming_unknown_worker_error_fails_closed() {
    let err = StreamingDriverErr::WorkerError {
        code: "SENSITIVE_WORKER_ERROR_CODE_SENTINEL".to_string(),
        message: "SENSITIVE_WORKER_FAILURE_SENTINEL".to_string(),
        param: None,
        retry_after_s: None,
        request_id: "req-unknown-1".to_string(),
        attempt_id: "att-unknown-1".to_string(),
        reason: None,
    };
    let resp = build_streaming_error_response(&err, RouteKind::Compatibility);

    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(resp.headers().get("retry-after").is_none());
    let body = axum::body::to_bytes(resp.into_body(), 16 * 1024)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["error"]["code"], "inference_error");
    assert_eq!(
        value["error"]["message"],
        crate::queue::streaming::UNKNOWN_WORKER_ERROR_PUBLIC_MESSAGE
    );
    let serialized = String::from_utf8_lossy(&body);
    assert!(!serialized.contains("SENSITIVE_WORKER_ERROR_CODE_SENTINEL"));
    assert!(!serialized.contains("SENSITIVE_WORKER_FAILURE_SENTINEL"));
}

#[tokio::test]
async fn test_buffered_worker_inference_error_sanitizes_untrusted_message() {
    let sentinel = "SENSITIVE_BACKEND_SENTINEL";
    let err = StreamingDriverErr::WorkerError {
        code: "inference_error".to_string(),
        message: sentinel.to_string(),
        param: Some(sentinel.to_string()),
        retry_after_s: None,
        request_id: "req-sensitive-1".to_string(),
        attempt_id: "att-sensitive-1".to_string(),
        reason: None,
    };

    let response = build_streaming_error_response(&err, RouteKind::Compatibility);

    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        value["error"]["message"],
        "internal error during generation"
    );
    assert!(value["error"]["param"].is_null());
    assert!(!value.to_string().contains(sentinel));
}

#[tokio::test]
async fn test_buffered_unknown_worker_error_sanitizes_untrusted_message() {
    let sentinel = "SENSITIVE_WORKER_ERROR_CODE_SENTINEL";
    let err = StreamingDriverErr::WorkerError {
        code: sentinel.to_string(),
        message: sentinel.to_string(),
        param: Some(sentinel.to_string()),
        retry_after_s: None,
        request_id: "req-future-1".to_string(),
        attempt_id: "att-future-1".to_string(),
        reason: None,
    };

    let response = build_streaming_error_response(&err, RouteKind::Compatibility);

    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["error"]["code"], "inference_error");
    assert_eq!(
        value["error"]["message"],
        crate::queue::streaming::UNKNOWN_WORKER_ERROR_PUBLIC_MESSAGE
    );
    assert!(value["error"]["param"].is_null());
    assert!(!value.to_string().contains(sentinel));
}

async fn assert_streaming_worker_error_is_retryable(code: &'static str, retry_after: &'static str) {
    let err = StreamingDriverErr::WorkerError {
        code: code.to_string(),
        message: "Retryable worker error; retry later.".to_string(),
        param: None,
        retry_after_s: None,
        request_id: "req-retry-1".to_string(),
        attempt_id: "att-retry-1".to_string(),
        reason: None,
    };
    let resp = build_streaming_error_response(&err, RouteKind::Compatibility);

    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(resp.headers().get("retry-after").unwrap(), retry_after);
    assert_eq!(resp.headers().get("x-sie-error-code").unwrap(), code);
    let body = axum::body::to_bytes(resp.into_body(), 16 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let err_obj = v.get("error").expect("error envelope");
    assert_eq!(err_obj["type"], oai_type::SERVER_ERROR);
    assert_eq!(err_obj["code"], code);
    assert_eq!(err_obj["attempt_id"], "att-retry-1");
}

#[tokio::test]
async fn test_build_streaming_error_response_retryable_worker_errors_return_503() {
    assert_streaming_worker_error_is_retryable(
        RESOURCE_EXHAUSTED_ERROR_CODE,
        RESOURCE_EXHAUSTED_RETRY_AFTER,
    )
    .await;
    assert_streaming_worker_error_is_retryable(MODEL_LOADING_ERROR_CODE, MODEL_LOADING_RETRY_AFTER)
        .await;
    assert_streaming_worker_error_is_retryable(LORA_LOADING_ERROR_CODE, LORA_LOADING_RETRY_AFTER)
        .await;
}

#[tokio::test]
async fn test_resource_exhausted_uses_worker_configured_retry_hint() {
    let err = StreamingDriverErr::WorkerError {
        code: RESOURCE_EXHAUSTED_ERROR_CODE.to_string(),
        message: "scheduler full".to_string(),
        param: Some("SENSITIVE_CAPACITY_PARAM".to_string()),
        retry_after_s: Some(12),
        request_id: "req-retry-configured".to_string(),
        attempt_id: "att-retry-configured".to_string(),
        reason: None,
    };

    let response = build_streaming_error_response(&err, RouteKind::Compatibility);

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers().get("retry-after").unwrap(), "12");
    assert_eq!(
        response.headers().get("x-sie-error-code").unwrap(),
        RESOURCE_EXHAUSTED_ERROR_CODE
    );
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(value["error"]["param"].is_null());
}

#[tokio::test]
async fn test_model_loading_uses_the_workers_retry_hint() {
    for (retry_after_s, retry_after) in [(Some(7), "7"), (None, MODEL_LOADING_RETRY_AFTER)] {
        let err = StreamingDriverErr::WorkerError {
            code: MODEL_LOADING_ERROR_CODE.to_string(),
            message: "the upstream is not ready, please retry".to_string(),
            param: None,
            retry_after_s,
            request_id: "req-loading".to_string(),
            attempt_id: "att-loading".to_string(),
            reason: None,
        };

        let response = build_streaming_error_response(&err, RouteKind::Compatibility);

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.headers().get("retry-after").unwrap(), retry_after);
        assert_eq!(
            response.headers().get("x-sie-error-code").unwrap(),
            MODEL_LOADING_ERROR_CODE
        );
    }
}

/// HTTP status mapping unit test — guards against an off-by-one
/// edit that drops the 429 mapping without touching
/// ``build_streaming_error_response``.
#[test]
fn test_worker_error_http_status_rate_limit_is_429() {
    assert_eq!(
        worker_error_http_status("rate_limit_exceeded"),
        StatusCode::TOO_MANY_REQUESTS
    );
}

#[test]
fn test_worker_error_http_status_model_load_failed_is_502() {
    assert_eq!(
        worker_error_http_status(MODEL_LOAD_FAILED_ERROR_CODE),
        StatusCode::BAD_GATEWAY
    );
}

/// The sealed cold-start quota refusal (#2426) is a deliberate 429 with
/// a rate-limit envelope type — never a generic server error — and stays
/// off the retryable lists (no Retry-After: an hourly quota must not
/// invite auto-retry storms).
#[test]
fn test_cold_start_rate_limited_maps_to_429_not_500() {
    assert_eq!(
        worker_error_http_status(COLD_START_RATE_LIMITED_ERROR_CODE),
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_eq!(
        worker_error_openai_type(COLD_START_RATE_LIMITED_ERROR_CODE),
        oai_type::RATE_LIMIT
    );
    assert!(worker_error_retry_after(COLD_START_RATE_LIMITED_ERROR_CODE, None).is_none());
}

/// Envelope ``type`` mapping unit test.
#[test]
fn test_worker_error_openai_type_rate_limit() {
    assert_eq!(
        worker_error_openai_type("rate_limit_exceeded"),
        oai_type::RATE_LIMIT
    );
}

/// The shared retry classifier maps each retryable worker code to its
/// `Retry-After` + canonical code and returns `None` for terminal codes.
/// Locks the single source of truth the streaming and unary error paths
/// share (see `worker_error_retry_after`).
#[test]
fn test_worker_error_retry_after_maps_retryable_codes() {
    assert_eq!(
        worker_error_retry_after(RESOURCE_EXHAUSTED_ERROR_CODE, None),
        Some((
            RESOURCE_EXHAUSTED_RETRY_AFTER.to_string(),
            RESOURCE_EXHAUSTED_ERROR_CODE
        ))
    );
    assert_eq!(
        worker_error_retry_after(MODEL_LOADING_ERROR_CODE, None),
        Some((
            MODEL_LOADING_RETRY_AFTER.to_string(),
            MODEL_LOADING_ERROR_CODE
        ))
    );
    assert_eq!(
        worker_error_retry_after(LORA_LOADING_ERROR_CODE, None),
        Some((
            LORA_LOADING_RETRY_AFTER.to_string(),
            LORA_LOADING_ERROR_CODE
        ))
    );
    assert_eq!(
        worker_error_retry_after(QUEUE_FULL_ERROR_CODE, None),
        Some((QUEUE_FULL_RETRY_AFTER.to_string(), QUEUE_FULL_ERROR_CODE))
    );
    assert_eq!(
        worker_error_retry_after(QUEUE_FULL_ERROR_CODE, Some(12)),
        Some(("12".to_string(), QUEUE_FULL_ERROR_CODE))
    );
    assert_eq!(
        worker_error_retry_after(MODEL_LOADING_ERROR_CODE, Some(12)),
        Some(("12".to_string(), MODEL_LOADING_ERROR_CODE))
    );
    assert_eq!(
        worker_error_retry_after(LORA_LOADING_ERROR_CODE, Some(1)),
        Some(("1".to_string(), LORA_LOADING_ERROR_CODE))
    );
    assert_eq!(
        worker_error_retry_after(LORA_LOADING_ERROR_CODE, Some(61)),
        Some((
            LORA_LOADING_RETRY_AFTER.to_string(),
            LORA_LOADING_ERROR_CODE
        ))
    );
    assert_eq!(
        worker_error_retry_after(oai_code::RATE_LIMIT_EXCEEDED, Some(12)),
        Some(("12".to_string(), err_code::RATE_LIMIT))
    );
    for hint in [None, Some(0), Some(61)] {
        assert_eq!(
            worker_error_retry_after(oai_code::RATE_LIMIT_EXCEEDED, hint),
            Some((
                RATE_LIMIT_EXCEEDED_RETRY_AFTER.to_string(),
                err_code::RATE_LIMIT
            ))
        );
    }
    assert_eq!(
        worker_error_http_status(QUEUE_FULL_ERROR_CODE),
        StatusCode::SERVICE_UNAVAILABLE
    );
    // Terminal / non-retryable codes carry no retry hint.
    assert_eq!(worker_error_retry_after("invalid_request", None), None);
    assert_eq!(
        worker_error_retry_after("transport_failure", Some(12)),
        None
    );
    assert_eq!(
        worker_error_retry_after(RESOURCE_EXHAUSTED_ERROR_CODE, Some(12)),
        Some(("12".to_string(), RESOURCE_EXHAUSTED_ERROR_CODE))
    );
    for invalid in [0, 61] {
        assert_eq!(
            worker_error_retry_after(RESOURCE_EXHAUSTED_ERROR_CODE, Some(invalid)),
            Some((
                RESOURCE_EXHAUSTED_RETRY_AFTER.to_string(),
                RESOURCE_EXHAUSTED_ERROR_CODE
            ))
        );
        assert_eq!(
            worker_error_retry_after(MODEL_LOADING_ERROR_CODE, Some(invalid)),
            Some((
                MODEL_LOADING_RETRY_AFTER.to_string(),
                MODEL_LOADING_ERROR_CODE
            ))
        );
    }
}

/// Regression guard: the non-streaming aggregating path (the
/// `stream: false` default) still composes the OpenAI
/// ``chat.completion`` body exactly as before, character for
/// character — no accidental SSE-style envelope leakage into
/// the buffered response.
#[test]
fn test_stream_false_chat_completion_body_unchanged() {
    let outcome = crate::queue::streaming::StreamOutcome {
        text: "Hi".to_string(),
        finish_reason: "stop".to_string(),
        usage: Some(crate::queue::streaming::UsageBlock {
            upstream_usage: None,
            gpu_second: None,
            images: None,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            prompt_tokens: 1,
            completion_tokens: 1,
            total_tokens: 2,
        }),
        attempt_id: "att".to_string(),
        ttft_ms: None,
        tpot_ms: None,
        error: None,
        origin: crate::queue::streaming::StreamOutcomeOrigin::WorkerTerminal,
        tool_calls: None,
        logprobs: None,
        candidates: Vec::new(),
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        reasoning: Default::default(),
    };
    let bytes = build_chat_completion_body("m", "req-x", &outcome, false).expect("ok");
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    // Non-streaming uses `chat.completion`, not `chat.completion.chunk`.
    assert_eq!(v["object"], "chat.completion");
    // And the message is fully assembled (no `delta` field).
    assert_eq!(v["choices"][0]["message"]["content"], "Hi");
    assert!(v["choices"][0].get("delta").is_none());
}

// ── Declared LoRA selection on encode, extract and score ───────

const LORA_MODEL: &str = "\
sie_id: acme/lora
hf_id: acme/lora
tasks:
  encode:
    dense:
      dim: 2
  score: {}
  extract: {}
profiles:
  default:
    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter
    max_batch_tokens: 4096
  banking:
    extends: default
    adapter_options:
      runtime:
        lora_id: org/banking-lora
  tuned:
    extends: default
    adapter_options:
      runtime:
        lora: org/tuned-lora
  served:
    extends: default
    adapter_options:
      loadtime:
        lora_paths:
          legal: org/legal-lora
          pinned:
            id: org/pinned-lora
            revision: 0123456789abcdef0123456789abcdef01234567
  listed:
    extends: default
    adapter_options:
      loadtime:
        lora_paths:
          - org/listed-lora
";

#[tokio::test]
async fn undeclared_lora_option_accepts_only_what_the_selected_profile_declares() {
    let gateway = TestGateway::new(&[LORA_MODEL]).await;
    let entry = gateway
        .state
        .model_registry
        .get_model_info("acme/lora")
        .expect("model entry");

    for (profile, name, keys) in [
        (
            "banking",
            "org/banking-lora",
            &["lora_adapter", "lora", "lora_id"][..],
        ),
        (
            "served",
            "org/legal-lora",
            &["lora_adapter", "lora", "lora_id"][..],
        ),
        (
            "served",
            "org/pinned-lora",
            &["lora_adapter", "lora", "lora_id"][..],
        ),
        (
            "listed",
            "org/listed-lora",
            &["lora_adapter", "lora", "lora_id"][..],
        ),
        ("tuned", "org/tuned-lora", &["lora_adapter", "lora"][..]),
        ("served", "legal", &["lora_adapter", "lora"][..]),
        ("served", "pinned", &["lora_adapter", "lora"][..]),
    ] {
        for key in keys {
            let options = json!({ "profile": profile, *key: name });
            assert_eq!(
                undeclared_lora_option(Some(&options), || Some(entry.clone())),
                None,
                "{options}"
            );
        }
    }
    let not_looked_up = || -> Option<crate::types::model::ModelEntry> {
        panic!("no LoRA is selected, so the model is not looked up")
    };
    assert_eq!(
        undeclared_lora_option(Some(&json!({"lora": null, "lora_id": null})), not_looked_up),
        None
    );
    assert_eq!(
        undeclared_lora_option(Some(&json!({"profile": "banking"})), not_looked_up),
        None
    );
    assert_eq!(undeclared_lora_option(None, not_looked_up), None);
    assert_eq!(
        undeclared_lora_option(Some(&json!({"lora": "attacker/lora"})), || None),
        None
    );

    for (options, expected) in [
        (
            json!({"lora_id": "attacker/lora"}),
            ("options.lora_id", json!("attacker/lora")),
        ),
        (
            json!({"lora": "/srv/any/dir"}),
            ("options.lora", json!("/srv/any/dir")),
        ),
        (
            json!({"lora_id": "org/banking-lora"}),
            ("options.lora_id", json!("org/banking-lora")),
        ),
        (
            json!({"profile": "served", "lora_id": "org/banking-lora"}),
            ("options.lora_id", json!("org/banking-lora")),
        ),
        (
            json!({"profile": "missing", "lora": "legal"}),
            ("options.lora", json!("legal")),
        ),
        (
            json!({"profile": "served", "lora_id": "legal"}),
            ("options.lora_id", json!("legal")),
        ),
        (
            json!({"profile": "tuned", "lora_id": "org/tuned-lora"}),
            ("options.lora_id", json!("org/tuned-lora")),
        ),
        (json!({"lora": ""}), ("options.lora", json!(""))),
        (json!({"lora": 42}), ("options.lora", json!(42))),
        (
            json!({"profile": "served", "lora": "legal", "lora_id": "attacker/lora"}),
            ("options.lora_id", json!("attacker/lora")),
        ),
    ] {
        assert_eq!(
            undeclared_lora_option(Some(&options), || Some(entry.clone())),
            Some(expected),
            "{options}"
        );
    }
}

#[tokio::test]
async fn conflicting_lora_selectors_fail_before_dispatch_in_json_and_msgpack() {
    let gateway = TestGateway::new(&[LORA_MODEL]).await;
    gateway.add_worker("local-1", LOCAL_LANE, &[]).await;
    for endpoint in ["encode", "extract", "score"] {
        let options = json!({"profile": "served", "lora_adapter": null, "lora": "legal"});
        let body = if endpoint == "score" {
            json!({"query": {"text": "q"}, "items": [{"text": "x"}], "options": options})
        } else {
            json!({"items": [{"text": "x"}], "params": {"options": options}})
        };
        for msgpack in [false, true] {
            let request = Request::builder()
                .uri(format!("/v1/{endpoint}/acme/lora"))
                .header(
                    "content-type",
                    if msgpack {
                        "application/msgpack"
                    } else {
                        "application/json"
                    },
                )
                .body(Body::from(if msgpack {
                    rmp_serde::to_vec_named(&body).unwrap()
                } else {
                    serde_json::to_vec(&body).unwrap()
                }))
                .unwrap();
            let response =
                proxy_request(State(Arc::clone(&gateway.state)), request, endpoint).await;
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "{endpoint}/{msgpack}"
            );
        }
    }
    assert!(gateway.dispatcher.dispatched().is_empty());
}

#[tokio::test]
async fn binary_lora_selector_keys_fail_before_dispatch_with_supported_ancestors() {
    let gateway = TestGateway::new(&[LORA_MODEL]).await;
    gateway.add_worker("local-1", LOCAL_LANE, &[]).await;
    let binary = |key: &str| rmpv::Value::Binary(key.as_bytes().to_vec());
    for endpoint in ["encode", "extract", "score"] {
        for field in crate::handlers::lora::FIELDS {
            for invalid in [
                vec![(binary(field), rmpv::Value::F64(f64::NAN))],
                vec![(binary(field), " ".into())],
                vec![
                    (field.into(), "legal".into()),
                    (binary(field), rmpv::Value::Nil),
                ],
            ] {
                let mut options = vec![("profile".into(), "served".into())];
                options.extend(invalid);
                let options = rmpv::Value::Map(options);
                let mut body = vec![(
                    "items".into(),
                    rmpv::Value::Array(vec![rmpv::Value::Map(vec![("text".into(), "x".into())])]),
                )];
                if endpoint == "score" {
                    body.push((
                        "query".into(),
                        rmpv::Value::Map(vec![("text".into(), "q".into())]),
                    ));
                    // Score rejects binary map keys before LoRA validation.
                    body.push(("options".into(), options));
                } else {
                    body.push((
                        binary("params"),
                        rmpv::Value::Map(vec![
                            (binary("options"), options),
                            ("labels".into(), rmpv::Value::Array(vec!["a".into()])),
                        ]),
                    ));
                }
                let mut encoded = Vec::new();
                rmpv::encode::write_value(&mut encoded, &rmpv::Value::Map(body)).unwrap();
                let request = Request::builder()
                    .uri(format!("/v1/{endpoint}/acme/lora"))
                    .header("content-type", "application/msgpack")
                    .body(Body::from(encoded))
                    .unwrap();
                let response =
                    proxy_request(State(Arc::clone(&gateway.state)), request, endpoint).await;
                assert_eq!(
                    response.status(),
                    StatusCode::BAD_REQUEST,
                    "{endpoint}/{field}"
                );
                let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
                let value: Value = serde_json::from_slice(&body).unwrap();
                let expected = if endpoint == "score" {
                    "'options' field names must be MessagePack strings"
                } else {
                    "lora"
                };
                assert!(
                    value["detail"]["message"]
                        .as_str()
                        .is_some_and(|message| message
                            .to_ascii_lowercase()
                            .contains(&expected.to_ascii_lowercase())),
                    "{endpoint}/{field}: {value}"
                );
            }
        }
    }
    assert!(gateway.dispatcher.dispatched().is_empty());
}

#[tokio::test]
async fn an_undeclared_lora_is_refused_on_encode_extract_and_score_before_dispatch() {
    let gateway = TestGateway::new(&[LORA_MODEL]).await;
    gateway.add_worker("local-1", LOCAL_LANE, &[]).await;
    let requests = |options: Value| {
        [
            (
                "encode",
                json!({"items": [{"text": "x"}], "params": {"options": options.clone()}}),
            ),
            (
                "extract",
                json!({"items": [{"text": "x"}], "params": {"labels": ["a"], "options": options.clone()}}),
            ),
            (
                "score",
                json!({"query": {"text": "q"}, "items": [{"text": "x"}], "options": options}),
            ),
        ]
    };

    for (endpoint, body) in requests(json!({"lora_id": "attacker/lora"})) {
        let response = proxy_request(
            State(Arc::clone(&gateway.state)),
            json_request(&format!("/v1/{endpoint}/acme/lora"), body),
            endpoint,
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{endpoint}");
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["detail"]["code"], "INVALID_REQUEST", "{endpoint}");
        assert!(
            value["detail"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("attacker/lora")),
            "{endpoint}: {value}"
        );
    }
    assert_eq!(gateway.dispatcher.dispatched(), Vec::new());

    let msgpack = Request::builder()
        .uri("/v1/encode/acme/lora")
        .header("content-type", "application/msgpack")
        .body(Body::from(
            rmp_serde::to_vec_named(&json!({
                "items": [{"text": "x"}],
                "params": {"options": {"lora_id": "attacker/lora"}}
            }))
            .unwrap(),
        ))
        .unwrap();
    let response = proxy_request(State(Arc::clone(&gateway.state)), msgpack, "encode").await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST, "msgpack encode");
    assert_eq!(gateway.dispatcher.dispatched(), Vec::new());

    for (endpoint, body) in requests(json!({"profile": "served", "lora": "legal"})) {
        let response = proxy_request(
            State(Arc::clone(&gateway.state)),
            json_request(&format!("/v1/{endpoint}/acme/lora"), body),
            endpoint,
        )
        .await;
        assert_ne!(response.status(), StatusCode::BAD_REQUEST, "{endpoint}");
    }
    assert_eq!(gateway.dispatcher.dispatched().len(), 3);
}

// ── M10: per-profile LoRA adapter validation ───────────────────
//
// ``validate_lora_for_profile`` is the seam the chat and generate
// lora_adapter gates share. These tests pin down the per-profile
// scoping discipline: a request for profile A must reject an
// adapter that's only configured on profile B, even though the
// model's union ``info_extras.lora_adapters`` lists both.

fn entry_with_per_profile_adapters() -> crate::types::model::ModelEntry {
    use crate::types::model::{ModelEntry, ModelInfoExtras};
    let mut per_profile = std::collections::HashMap::new();
    per_profile.insert(
        "default".to_string(),
        vec!["a1".to_string(), "a2".to_string()],
    );
    per_profile.insert("a100".to_string(), vec!["b1".to_string()]);
    let info_extras = ModelInfoExtras {
        inputs: vec!["text".to_string()],
        outputs: vec!["tokens".to_string()],
        declared_tasks: None,
        dims: std::collections::HashMap::new(),
        max_sequence_length: None,
        revision: None,
        description: None,
        release_date: None,
        routing: None,
        max_output_tokens: None,
        profile_max_output_tokens: std::collections::HashMap::new(),
        context_length: None,
        profile_context_length: std::collections::HashMap::new(),
        reasoning_effort: None,
        profile_reasoning_effort: std::collections::HashMap::new(),
        declares_no_reasoning: false,
        grammar_capabilities: None,
        streaming_supported: None,
        chat_supported: None,
        grammar_profile: None,
        profile_parents: std::collections::HashMap::new(),
        tools_supported: None,
        code: false,
        sql: false,
        guard: false,
        // Union summary (back-compat). The gate must NOT consult this.
        lora_adapters: Some(vec!["a1".to_string(), "a2".to_string(), "b1".to_string()]),
        profile_lora_adapters: Some(per_profile),
    };
    ModelEntry {
        name: "acme/multi".to_string(),
        canonical_base_model: "acme/multi".to_string(),
        canonical_profile: "default".to_string(),
        pool: None,
        bundles: Vec::new(),
        adapter_modules: std::collections::HashSet::new(),
        profile_names: ["default".to_string(), "a100".to_string()]
            .iter()
            .cloned()
            .collect(),
        profile_configs: std::collections::HashMap::new(),
        info_extras,
    }
}

fn successful_item_result(
    payload: Value,
    units: Option<publisher::UnitCounts>,
) -> publisher::WorkResult {
    publisher::WorkResult {
        work_item_id: "request.0".to_string(),
        request_id: "request".to_string(),
        item_index: 0,
        success: true,
        result_msgpack: rmp_serde::to_vec_named(&payload).unwrap(),
        error: None,
        error_code: None,
        inference_ms: None,
        queue_ms: None,
        processing_ms: None,
        worker_id: None,
        tokenization_ms: None,
        postprocessing_ms: None,
        payload_fetch_ms: None,
        units,
        worker_direct: false,
        executed_bundle_config_hash: None,
        execution_identity_sha256: None,
        execution_binding_sha256: None,
        retry_after_s: None,
    }
}

#[test]
fn test_score_success_body_includes_authoritative_usage_json_and_msgpack() {
    let result = successful_item_result(
        json!([{"item_id": "0", "score": 0.75, "rank": 0}]),
        Some(publisher::UnitCounts {
            input_tokens: Some(19),
            pages: None,
            images: Some(2),
            audio_ms: None,
            pairs: None,
            content_input_tokens: None,
            gpu_second: None,
            output_tokens: None,
        }),
    );
    for use_msgpack in [false, true] {
        let body = build_queue_success_body("score", "reranker", &[&result], use_msgpack);
        let response: Value = if use_msgpack {
            rmp_serde::from_slice(&body).unwrap()
        } else {
            serde_json::from_slice(&body).unwrap()
        };
        assert_eq!(response["usage"]["input_tokens"], 19);
        assert_eq!(response["usage"]["images"], 2);
        assert_eq!(response["scores"][0]["item_id"], "0");
    }
}

#[test]
fn test_extract_success_body_counts_only_complete_worker_usage() {
    let result = |tokens: Option<u64>| {
        successful_item_result(
            json!({"id": "0", "data": {"decision": {"type": "noul", "noul": 0.8}}}),
            tokens.map(|input_tokens| publisher::UnitCounts {
                input_tokens: Some(input_tokens),
                ..Default::default()
            }),
        )
    };
    for use_msgpack in [false, true] {
        for (counts, expected) in [
            (vec![Some(19), Some(23)], Some(42)),
            (vec![Some(0)], Some(0)),
            (vec![Some(19), None], None),
            (vec![None], None),
            (vec![Some(u64::MAX), Some(1)], None),
        ] {
            let results: Vec<_> = counts.into_iter().map(result).collect();
            let refs: Vec<_> = results.iter().collect();
            let body = build_queue_success_body("extract", "decision", &refs, use_msgpack);
            let response: Value = if use_msgpack {
                rmp_serde::from_slice(&body).unwrap()
            } else {
                serde_json::from_slice(&body).unwrap()
            };
            assert_eq!(response["usage"]["input_tokens"].as_u64(), expected);
            assert_eq!(response["items"].as_array().unwrap().len(), results.len());
            assert_eq!(response["items"][0]["data"]["decision"]["noul"], 0.8);
        }
    }
}

/// A reranker that separates the caller's text from its prompt template
/// reports that part as `input_tokens_details.content_tokens`, only when
/// every result carries a count that fits inside its own input count.
#[test]
fn test_score_success_body_reports_content_tokens_only_when_every_result_has_them() {
    let result = |input: u64, content: Option<u64>| {
        successful_item_result(
            json!([{"item_id": "0", "score": 0.75, "rank": 0}]),
            Some(publisher::UnitCounts {
                input_tokens: Some(input),
                pairs: Some(1),
                content_input_tokens: content,
                ..Default::default()
            }),
        )
    };
    let complete = [result(80, Some(7)), result(90, Some(17))];
    let partial = [result(80, Some(7)), result(90, None)];
    let oversized = [result(80, Some(81))];
    for use_msgpack in [false, true] {
        let decode = |body: Vec<u8>| -> Value {
            if use_msgpack {
                rmp_serde::from_slice(&body).unwrap()
            } else {
                serde_json::from_slice(&body).unwrap()
            }
        };
        let refs: Vec<_> = complete.iter().collect();
        let response = decode(build_queue_success_body(
            "score",
            "reranker",
            &refs,
            use_msgpack,
        ));
        assert_eq!(response["usage"]["input_tokens"], 170);
        assert_eq!(
            response["usage"]["input_tokens_details"]["content_tokens"],
            24
        );
        for results in [&partial[..], &oversized[..]] {
            let refs: Vec<_> = results.iter().collect();
            let response = decode(build_queue_success_body(
                "score",
                "reranker",
                &refs,
                use_msgpack,
            ));
            assert!(response["usage"]["input_tokens"].as_u64().is_some());
            assert!(response["usage"].get("input_tokens_details").is_none());
        }
    }
}

/// The queue ingress reports the worker's own token count on `encode`, so
/// the two encode ingresses agree and `/v1/embeddings` has an exact number
/// to render on the managed path too.
#[test]
fn test_encode_success_body_includes_authoritative_usage_json_and_msgpack() {
    let result = successful_item_result(
        json!({"id": "0", "dense": {"dims": 2, "dtype": "float32", "values": [0.1, 0.2]}}),
        Some(publisher::UnitCounts {
            input_tokens: Some(19),
            pages: None,
            images: Some(2),
            audio_ms: None,
            pairs: None,
            content_input_tokens: None,
            gpu_second: None,
            output_tokens: None,
        }),
    );
    for use_msgpack in [false, true] {
        let body = build_queue_success_body("encode", "embedder", &[&result], use_msgpack);
        let response: Value = if use_msgpack {
            rmp_serde::from_slice(&body).unwrap()
        } else {
            serde_json::from_slice(&body).unwrap()
        };
        assert_eq!(response["usage"]["input_tokens"], 19);
        assert_eq!(response["usage"]["images"], 2);
        assert_eq!(response["items"][0]["id"], "0");
    }
}

/// A worker that authoritatively read no text reports `0`, not a missing
/// dimension: zero is a measurement, and the caller is entitled to read it.
#[test]
fn test_encode_success_body_reports_an_authoritative_zero() {
    let result = successful_item_result(
        json!({"id": "0"}),
        Some(publisher::UnitCounts {
            input_tokens: Some(0),
            pages: None,
            images: Some(3),
            audio_ms: None,
            pairs: None,
            content_input_tokens: None,
            gpu_second: None,
            output_tokens: None,
        }),
    );
    let body = build_queue_success_body("encode", "embedder", &[&result], false);
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(response["usage"]["input_tokens"], 0);
    assert_eq!(response["usage"]["images"], 3);
}

/// No units, no `usage`. Omission is the only honest rendering of "this
/// path could not count" — the alternative is an invented number.
#[test]
fn test_encode_success_body_omits_usage_without_worker_units() {
    let result = successful_item_result(json!({"id": "0"}), None);
    let body = build_queue_success_body("encode", "embedder", &[&result], false);
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert!(response.get("usage").is_none());
    assert_eq!(response["items"][0]["id"], "0");
}

/// `/v1/embeddings` reports the worker's count, NOT `chars / 4`.
///
/// The estimate for this input is 12 (48 characters); the worker measured
/// 7. The endpoint that carries the most traffic must not be the one whose
/// `usage` disagrees with the bill.
#[test]
fn test_embeddings_usage_prefers_the_worker_count_over_the_estimate() {
    let texts = vec!["x".repeat(48)];
    let estimate = estimate_embedding_tokens(&texts);
    assert_eq!(estimate, 12, "guard: the estimate is chars / 4");

    let usage = embeddings_usage(&json!({"usage": {"input_tokens": 7}}), estimate);
    assert_eq!(usage["prompt_tokens"], 7);
    assert_eq!(usage["total_tokens"], 7);
    assert_eq!(usage["sie_token_source"], "worker");
}

/// An authoritative zero survives the compat layer as `0` and stays
/// labelled exact — it must not fall through to the estimate, which can
/// never be zero (it floors at 1).
#[test]
fn test_embeddings_usage_reports_an_authoritative_zero() {
    let usage = embeddings_usage(&json!({"usage": {"input_tokens": 0}}), 12);
    assert_eq!(usage["prompt_tokens"], 0);
    assert_eq!(usage["total_tokens"], 0);
    assert_eq!(usage["sie_token_source"], "worker");
}

/// With no authoritative count the estimate is still emitted — dropping
/// `usage` would break every OpenAI client on a successful embedding — but
/// it says so.
#[test]
fn test_embeddings_usage_labels_the_character_estimate_fallback() {
    for encode_response in [
        json!({"items": []}),
        json!({"usage": {}}),
        json!({"usage": {"input_tokens": "seven"}}),
        json!({"usage": null}),
    ] {
        let usage = embeddings_usage(&encode_response, 12);
        assert_eq!(usage["prompt_tokens"], 12);
        assert_eq!(usage["total_tokens"], 12);
        assert_eq!(
            usage["sie_token_source"], "character_estimate",
            "an estimate presented as exact is the defect being fixed: {encode_response}",
        );
    }
}

#[test]
fn test_score_success_body_omits_unavailable_usage_fields() {
    let result = successful_item_result(
        json!([{"item_id": "0", "score": 0.75, "rank": 0}]),
        Some(publisher::UnitCounts {
            input_tokens: Some(19),
            pages: None,
            images: None,
            audio_ms: None,
            pairs: None,
            content_input_tokens: None,
            gpu_second: None,
            output_tokens: None,
        }),
    );
    let body = build_queue_success_body("score", "reranker", &[&result], false);
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(response["usage"]["input_tokens"], 19);
    assert!(response["usage"].get("images").is_none());
}

#[test]
fn test_score_usage_aggregation_rejects_partial_worker_counts() {
    let complete = successful_item_result(
        json!([]),
        Some(publisher::UnitCounts {
            input_tokens: Some(19),
            pages: None,
            images: Some(1),
            audio_ms: None,
            pairs: None,
            content_input_tokens: None,
            gpu_second: None,
            output_tokens: None,
        }),
    );
    let missing_tokens = successful_item_result(
        json!([]),
        Some(publisher::UnitCounts {
            input_tokens: None,
            pages: None,
            images: Some(1),
            audio_ms: None,
            pairs: None,
            content_input_tokens: None,
            gpu_second: None,
            output_tokens: None,
        }),
    );
    assert!(aggregate_result_usage(&[&complete, &missing_tokens]).is_none());
}

#[test]
fn test_score_usage_aggregation_rejects_overflow() {
    let maximum = successful_item_result(
        json!([]),
        Some(publisher::UnitCounts {
            input_tokens: Some(u64::MAX),
            pages: None,
            images: None,
            audio_ms: None,
            pairs: None,
            content_input_tokens: None,
            gpu_second: None,
            output_tokens: None,
        }),
    );
    let one = successful_item_result(
        json!([]),
        Some(publisher::UnitCounts {
            input_tokens: Some(1),
            pages: None,
            images: None,
            audio_ms: None,
            pairs: None,
            content_input_tokens: None,
            gpu_second: None,
            output_tokens: None,
        }),
    );
    assert!(aggregate_result_usage(&[&maximum, &one]).is_none());
}

#[test]
fn test_normalize_rerank_request_accepts_v1_and_v2_subsets() {
    let v1 = normalize_rerank_request(
        &json!({
            "model": "Qwen__Qwen3-Reranker-0.6B",
            "query": "query",
            "documents": ["first", "second"],
            "top_n": 1,
            "return_documents": true,
            "options": {"profile": "long", "max_seq_length": 512},
        }),
        RerankCompatibilityVersion::V1,
    )
    .unwrap();
    assert_eq!(v1.documents.len(), 2);
    assert_eq!(v1.top_n, Some(1));
    assert!(v1.return_documents);
    assert_eq!(v1.options["profile"], "long");
    assert_eq!(v1.options["max_seq_length"], 512);

    let v2 = normalize_rerank_request(
        &json!({
            "model": "Qwen__Qwen3-Reranker-0.6B",
            "query": "query",
            "documents": ["first", "second"],
            "top_n": 2,
            "max_tokens_per_doc": null,
            "priority": null,
            "options": {"profile": null, "max_seq_length": null},
        }),
        RerankCompatibilityVersion::V2,
    )
    .unwrap();
    assert_eq!(v2.documents.len(), 2);
    assert_eq!(v2.top_n, Some(2));
    assert!(!v2.return_documents);
    assert!(v2.options["profile"].is_null());
    assert!(v2.options["max_seq_length"].is_null());
}

#[test]
fn test_normalize_rerank_request_rejects_unknown_and_adversarial_fields() {
    for (version, body, expected) in [
        (
            RerankCompatibilityVersion::V1,
            json!({"model": "m", "query": "q", "documents": ["d"], "priority": 1}),
            "field 'priority' is not supported",
        ),
        (
            RerankCompatibilityVersion::V2,
            json!({"model": "m", "query": "q", "documents": ["d"], "priority": 1}),
            "field 'priority' is not supported; omit it or send null",
        ),
        (
            RerankCompatibilityVersion::V2,
            json!({"model": "m", "query": "q", "documents": ["d"], "max_tokens_per_doc": 512}),
            "field 'max_tokens_per_doc' is not supported; omit it or send null",
        ),
        (
            RerankCompatibilityVersion::V2,
            json!({"model": "m", "query": "q", "documents": ["d"], "return_documents": true}),
            "field 'return_documents' is not supported",
        ),
        (
            RerankCompatibilityVersion::V1,
            json!({"model": "m", "query": "q", "documents": ["d"], "top_n": true}),
            "'top_n' must be a positive integer",
        ),
        (
            RerankCompatibilityVersion::V1,
            json!({"model": "m", "query": "q", "documents": ["d"], "options": []}),
            "'options' must be an object",
        ),
        (
            RerankCompatibilityVersion::V1,
            json!({"model": "m", "query": "q", "documents": ["d"], "options": {"max_length": 512}}),
            "options field 'max_length' is not supported",
        ),
        (
            RerankCompatibilityVersion::V1,
            json!({"model": "m", "query": " ", "documents": ["d"]}),
            "'query' must be a non-blank string",
        ),
        (
            RerankCompatibilityVersion::V1,
            json!({"model": "m", "query": "q", "documents": [" \t"]}),
            "'documents' must contain only non-blank strings",
        ),
        (
            RerankCompatibilityVersion::V1,
            json!({"model": "m", "query": "q", "documents": ["d"], "options": {"profile": " "}}),
            "options.profile must be a non-blank string or null",
        ),
        (
            RerankCompatibilityVersion::V1,
            json!({"model": "m", "query": "q", "documents": ["d"], "options": {"max_seq_length": 0}}),
            "options.max_seq_length must be a positive platform-sized integer or null",
        ),
    ] {
        assert_eq!(
            normalize_rerank_request(&body, version).unwrap_err(),
            expected
        );
    }
}

#[test]
fn test_compatibility_model_uri_encodes_untrusted_model_delimiters() {
    for endpoint in ["encode", "score"] {
        let uri = compatibility_model_uri(endpoint, "/Qwen/model?pool=other#fragment").unwrap();
        assert!(uri.query().is_none());
        let prefix = format!("/v1/{endpoint}/");
        let raw_model = uri.path().strip_prefix(&prefix).unwrap();
        assert_eq!(
            decode_model_path(raw_model).unwrap(),
            "Qwen/model?pool=other#fragment"
        );
    }
    assert_eq!(
        compatibility_model_uri("score", "///").unwrap_err(),
        "'model' must contain a model id"
    );
}

#[test]
fn test_normalize_rerank_request_rejects_oversized_candidates() {
    let documents = vec![Value::String("d".to_string()); MAX_RERANK_DOCUMENTS + 1];
    let error = normalize_rerank_request(
        &json!({"model": "m", "query": "q", "documents": documents}),
        RerankCompatibilityVersion::V1,
    )
    .unwrap_err();
    assert!(error.contains("exceeds the maximum of 1000"));
}

#[test]
fn test_rerank_response_projects_top_n_documents_and_partial_usage() {
    let response = rerank_response_from_score(
        &json!({
            "model": "reranker",
            "scores": [
                {"item_id": "1", "score": 0.9, "rank": 0},
                {"item_id": "0", "score": 0.2, "rank": 1}
            ],
            "usage": {"input_tokens": 42}
        }),
        &["first".to_string(), "second".to_string()],
        Some(1),
        true,
    )
    .unwrap();
    assert_eq!(response["results"].as_array().unwrap().len(), 1);
    assert_eq!(response["results"][0]["index"], 1);
    assert_eq!(response["results"][0]["document"]["text"], "second");
    assert_eq!(response["usage"]["input_tokens"], 42);
    assert!(response["usage"].get("images").is_none());
}

#[test]
fn test_rerank_response_rejects_partial_or_duplicate_scores() {
    let documents = ["first".to_string(), "second".to_string()];
    for (native, expected) in [
        (
            json!({"model": "m", "scores": [{"item_id": "0", "score": 0.5, "rank": 0}], "usage": {"input_tokens": 4}}),
            "item count mismatch",
        ),
        (
            json!({"model": "m", "scores": [{"item_id": "0", "score": 0.5, "rank": 0}, {"item_id": "0", "score": 0.4, "rank": 1}], "usage": {"input_tokens": 4}}),
            "duplicate item_id",
        ),
    ] {
        let error = rerank_response_from_score(&native, &documents, None, false).unwrap_err();
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn test_rerank_response_omits_usage_when_the_score_reports_none() {
    let scores = json!([
        {"item_id": "1", "score": 0.9, "rank": 0},
        {"item_id": "0", "score": 0.2, "rank": 1}
    ]);
    for native in [
        json!({"model": "m", "scores": scores.clone()}),
        json!({"model": "m", "scores": scores.clone(), "usage": null}),
    ] {
        let response = rerank_response_from_score(
            &native,
            &["first".to_string(), "second".to_string()],
            None,
            false,
        )
        .unwrap();
        assert!(response.get("usage").is_none(), "{response}");
        let indexes = response["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|result| result["index"].as_u64().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(indexes, vec![1, 0]);
    }
}

#[test]
fn test_rerank_response_rejects_malformed_usage() {
    let scores = json!([{"item_id": "0", "score": 0.5, "rank": 0}]);
    for (usage, expected) in [
        (json!([4]), "usage is not an object"),
        (json!({"images": 1}), "missing input_tokens"),
        (
            json!({"input_tokens": 4, "images": -1}),
            "invalid images count",
        ),
    ] {
        let native = json!({"model": "m", "scores": scores.clone(), "usage": usage});
        let error =
            rerank_response_from_score(&native, &["doc".to_string()], None, false).unwrap_err();
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn test_chat_lora_adapter_rejected_when_not_in_selected_profile() {
    // Chat path: the gate always asks for profile ``"default"`` (chat
    // has no profile param; variants are addressed via the model
    // spec and arrive narrowed). Requesting ``b1`` — which is only
    // configured on the ``a100`` profile of the base entry — must
    // reject as ``UnknownAdapter`` even though the model's union
    // ``lora_adapters`` lists it. M10 regression.
    let entry = entry_with_per_profile_adapters();
    assert_eq!(
        validate_lora_for_profile(&entry, "default", "b1"),
        LoraValidation::UnknownAdapter,
    );
    // Sanity: an adapter actually configured on the default profile
    // passes.
    assert_eq!(
        validate_lora_for_profile(&entry, "default", "a1"),
        LoraValidation::Ok,
    );
}

#[test]
fn test_generate_lora_adapter_rejected_when_not_in_selected_profile() {
    // /v1/generate path: profile name comes from
    // ``params.options.profile``. Requesting ``a1`` — which is
    // configured only on the ``default`` profile — under
    // ``profile=a100`` must reject as ``UnknownAdapter``. The union
    // would have let it through; per-profile scoping must not.
    let entry = entry_with_per_profile_adapters();
    assert_eq!(
        validate_lora_for_profile(&entry, "a100", "a1"),
        LoraValidation::UnknownAdapter,
    );
    // Cross-direction sanity: ``b1`` on ``a100`` is fine.
    assert_eq!(
        validate_lora_for_profile(&entry, "a100", "b1"),
        LoraValidation::Ok,
    );
}

#[test]
fn test_lora_adapter_gate_rejects_unknown_profile_distinctly() {
    // Requests targeting a non-existent profile must surface as
    // ``UnknownProfile`` (translated to ``invalid_request`` with
    // ``param: "profile"`` upstream), not collapsed into
    // ``unknown_lora_adapter``. That distinction matters so SDKs
    // can tell the user "this profile doesn't exist" vs "this
    // adapter doesn't exist on this profile".
    let entry = entry_with_per_profile_adapters();
    assert_eq!(
        validate_lora_for_profile(&entry, "nonexistent", "a1"),
        LoraValidation::UnknownProfile,
    );
}

#[test]
fn test_lora_adapter_gate_allows_default_even_when_undeclared() {
    // ``"default"`` is always considered a valid profile name even
    // when the model didn't explicitly declare it — workers
    // synthesize a default profile at load time, matching the
    // behavior of ``generation_timeout_config``. With no adapters
    // declared anywhere, the gate falls through to
    // ``UnknownAdapter`` (request had a ``lora_adapter`` but the
    // model advertises none).
    use crate::types::model::{ModelEntry, ModelInfoExtras};
    let entry = ModelEntry {
        name: "acme/bare".to_string(),
        canonical_base_model: "acme/bare".to_string(),
        canonical_profile: "default".to_string(),
        pool: None,
        bundles: Vec::new(),
        adapter_modules: std::collections::HashSet::new(),
        profile_names: std::collections::HashSet::new(),
        profile_configs: std::collections::HashMap::new(),
        info_extras: ModelInfoExtras::default(),
    };
    assert_eq!(
        validate_lora_for_profile(&entry, "default", "anything"),
        LoraValidation::UnknownAdapter,
    );
}

// ---- `/v1/embeddings` response cap (#2617) --------------------------------
//
// These exist because the FIRST version of this cap shipped a test that
// "certified the mechanism while never exercising it": it probed only `CAP`
// and `CAP + 1`, and `CAP + 1` happened to be the single size at which the
// over-cap branch could fire. Everything larger — i.e. every real oversized
// reply — fell into the error arm and returned the opaque 500 the change
// existed to remove, with the suite green throughout.
//
// So the rule for this block: never probe only the boundary. Every test here
// covers `CAP + 2` and a realistic multiple, and the classification tests are
// written so that reverting `buffer_compat_response_body` to the old
// `to_bytes(body, CAP + 1)` shape makes them fail.

/// A realistic `/v1/encode` dense reply, serialized the way the inner
/// handler serializes it. `dims` floats per item, values in the range real
/// normalized embeddings occupy so `serde_json`'s shortest-roundtrip
/// formatting produces realistic byte counts rather than `0.0`.
fn encode_reply_bytes(items: usize, dims: usize) -> Vec<u8> {
    let vector: Vec<f64> = (0..dims)
        .map(|i| {
            // f32-representable, sign-alternating, ~1e-2 magnitude — the
            // shape a normalized embedding coordinate actually has.
            let raw = ((i % 977) as f32) / 30011.0;
            let signed = if i % 2 == 0 { raw } else { -raw };
            signed as f64
        })
        .collect();
    let reply = json!({
        "items": (0..items)
            .map(|_| json!({ "dense": vector }))
            .collect::<Vec<_>>(),
    });
    serde_json::to_vec(&reply).expect("serialize encode reply")
}

#[tokio::test]
async fn compat_response_cap_admits_a_realistic_large_encode_reply() {
    // 700 inputs at 1024 dims (bge-m3's dense width): a real bulk-embedding
    // batch, far inside `MAX_QUEUE_REQUEST_ITEMS` (4096), that must keep
    // being served. This is the "realistic large response still passes" case.
    let reply = encode_reply_bytes(700, 1024);
    assert!(
        reply.len() > 8 * 1024 * 1024,
        "fixture is meant to be genuinely large; got {} bytes",
        reply.len(),
    );
    assert!(
        reply.len() < MAX_COMPAT_RESPONSE_BODY,
        "a realistic batch must still fit; got {} bytes",
        reply.len(),
    );

    match buffer_compat_response_body(Body::from(reply.clone())).await {
        CompatResponseBody::Buffered(bytes) => assert_eq!(bytes.len(), reply.len()),
        other => panic!("a realistic large reply must pass, got {other:?}"),
    }
}

#[tokio::test]
async fn compat_response_cap_classifies_sizes_past_the_boundary() {
    // THE regression test for the vacuous-boundary defect. `CAP` and
    // `CAP + 1` alone were not enough: the broken implementation passed both
    // and mis-classified everything else. `CAP + 2` is the smallest size that
    // exposed it, and the two larger sizes are what production actually
    // produces.
    match buffer_compat_response_body(Body::from(vec![b'x'; MAX_COMPAT_RESPONSE_BODY])).await {
        CompatResponseBody::Buffered(bytes) => {
            assert_eq!(bytes.len(), MAX_COMPAT_RESPONSE_BODY)
        }
        other => panic!("a body exactly at the cap must pass, got {other:?}"),
    }
    // Classification first, across every size — so a regression reports
    // WHICH size it mis-classified rather than tripping on a detail of the
    // first one. Under the old implementation this names cap+2 directly.
    let mut misclassified = Vec::new();
    let mut unannounced = Vec::new();
    for over in [1usize, 2, 4096, MAX_COMPAT_RESPONSE_BODY] {
        let len = MAX_COMPAT_RESPONSE_BODY + over;
        match buffer_compat_response_body(Body::from(vec![b'x'; len])).await {
            CompatResponseBody::TooLarge { observed } => {
                // The size hint is exact for an in-process body, so the
                // caller-facing message can quote a real number.
                if observed != Some(len as u64) {
                    unannounced.push(over);
                }
            }
            other => misclassified.push(format!("cap+{over} -> {other:?}")),
        }
    }
    assert!(
        misclassified.is_empty(),
        "every oversized body must be TooLarge; these were not: {misclassified:?}",
    );
    assert!(
        unannounced.is_empty(),
        "an in-process body announces its length; these did not report it: {unannounced:?}",
    );
}

#[tokio::test]
async fn compat_response_cap_refuses_a_realistic_oversized_encode_reply() {
    // The concrete production case the gate raised: a max-size batch at the
    // queue's own item ceiling. This is the shape that returned an opaque
    // 500 under the first implementation.
    let reply = encode_reply_bytes(1400, 1024);
    assert!(
        reply.len() > MAX_COMPAT_RESPONSE_BODY + 1,
        "fixture must be genuinely oversized, not boundary-sized; got {} bytes",
        reply.len(),
    );
    match buffer_compat_response_body(Body::from(reply)).await {
        CompatResponseBody::TooLarge { observed } => assert!(observed.is_some()),
        other => panic!("a realistic oversized reply must be TooLarge, got {other:?}"),
    }
}

#[tokio::test]
async fn compat_response_cap_refuses_an_oversized_body_that_announces_no_length() {
    // A body with no size hint cannot be pre-checked, so it must be caught by
    // the `LengthLimitError` downcast instead. Without that second stage this
    // case would be reported as an unreadable stream — a 500 for what is
    // really a size condition. `lower()` is 0 here, which is what makes the
    // downcast load-bearing rather than belt-and-braces.
    let chunk = vec![b'y'; 1024 * 1024];
    let chunks = (MAX_COMPAT_RESPONSE_BODY / chunk.len()) + 4;
    let stream = futures_util::stream::iter(
        (0..chunks).map(move |_| Ok::<_, std::io::Error>(vec![b'y'; 1024 * 1024])),
    );
    let body = Body::from_stream(stream);
    {
        use hyper::body::Body as _;
        assert_eq!(
            body.size_hint().lower(),
            0,
            "the streamed fixture must be un-pre-checkable for this test to mean anything",
        );
    }
    match buffer_compat_response_body(body).await {
        CompatResponseBody::TooLarge { observed } => {
            assert_eq!(observed, None, "an unannounced body has no length to quote")
        }
        other => panic!("an oversized unannounced body must be TooLarge, got {other:?}"),
    }
}

#[tokio::test]
async fn a_broken_stream_stays_unreadable_rather_than_too_large() {
    // The other half of the classification: the two failures must not be
    // collapsed back together. A stream that ERRORS below the cap is a
    // plumbing fault, not a size verdict, and must keep the 500.
    let stream = futures_util::stream::iter(vec![
        Ok::<_, std::io::Error>(vec![b'z'; 16]),
        Err(std::io::Error::other("upstream went away")),
    ]);
    match buffer_compat_response_body(Body::from_stream(stream)).await {
        CompatResponseBody::Unreadable => {}
        other => panic!("a broken stream must stay Unreadable, got {other:?}"),
    }
}

/// Every post-dispatch terminal arm must carry [`GatewayOwnedFault`].
///
/// The worker has already run and the meter already holds its units by the
/// time any of them fires, so an unmarked response is billed in full for zero
/// delivered embeddings (#2641's defect class).
///
/// This drives the two SHARED constructors the arms return through, which is
/// what makes marking a property of the constructor rather than of each call
/// site. That `embeddings_answer` and `rerank_answer` use them is held by the
/// `Undelivered` type they return. `reentry_tests.rs` drives the handlers end
/// to end.
#[test]
fn every_post_dispatch_fault_is_marked_gateway_owned() {
    let too_large = compat_translation_fault(
        "read_encode_response_too_large",
        StatusCode::PAYLOAD_TOO_LARGE,
        err_code::PAYLOAD_TOO_LARGE,
        Some("input"),
        "oversized".to_string(),
    );
    assert_eq!(too_large.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        too_large.extensions().get::<GatewayOwnedFault>(),
        Some(&GatewayOwnedFault::new("read_encode_response_too_large")),
        "an over-cap reply must not bill: the customer receives no embeddings",
    );
    // Terminal means no retry hint — a retryable surface here would have SDK
    // loops hammering a permanent condition (#2443).
    assert!(
        too_large.headers().get("retry-after").is_none(),
        "the over-cap verdict is terminal and must carry no Retry-After",
    );

    let unreadable = compat_translation_fault(
        "read_encode_response",
        StatusCode::INTERNAL_SERVER_ERROR,
        err_code::INTERNAL_ERROR,
        None,
        "failed".to_string(),
    );
    assert_eq!(
        unreadable.extensions().get::<GatewayOwnedFault>(),
        Some(&GatewayOwnedFault::new("read_encode_response")),
        "the pre-existing unreadable 500 billed in full too; it is marked now",
    );

    // The three TRANSLATION arms after the buffering pair. They are the same
    // class — worker delivered, we could not render it — and were billing in
    // full until they were routed through this constructor.
    for stage in [
        "decode_encode_response",
        "encode_response_shape",
        "format_embeddings",
    ] {
        let response = compat_translation_fault(
            stage,
            StatusCode::INTERNAL_SERVER_ERROR,
            err_code::INTERNAL_ERROR,
            None,
            "translation failed".to_string(),
        );
        assert_eq!(
            response.extensions().get::<GatewayOwnedFault>(),
            Some(&GatewayOwnedFault::new(stage)),
            "{stage}: zero embeddings delivered must mean nothing billed",
        );
    }

    // `/v1/rerank` runs the identical sequence against `score` and had NO
    // marked arm at all before this change.
    for stage in [
        "read_score_response",
        "decode_score_response",
        "format_rerank",
    ] {
        let response = rerank_translation_fault(stage, "translation failed");
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            response.extensions().get::<GatewayOwnedFault>(),
            Some(&GatewayOwnedFault::new(stage)),
            "{stage}: zero rerank results delivered must mean nothing billed",
        );
    }
}

/// An input that the worker failed while it encoded the others is refused as
/// that input. The native route keeps its answer to the same failure.
#[tokio::test]
async fn an_embedding_input_the_worker_failed_is_refused_as_that_input() {
    let request = |uri: &str, body: Value| {
        Request::post(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    };
    for (failed, code, worker_message, message, native_status) in [
        (
            1,
            "inference_error",
            "engine reset in /opt/worker",
            "input[1] was not processed: the model could not process this input",
            StatusCode::OK,
        ),
        // An input the model refuses is named too. The native route keeps
        // its request-wide refusal.
        (
            2,
            "INVALID_INPUT",
            "the text is empty",
            "input[2] was not processed: the text is empty",
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let gateway = TestGateway::new(&[crate::handlers::test_support::LOCAL_ENCODE_MODEL]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/local"])
            .await;
        gateway
            .dispatcher
            .fail_encode_item(failed, code, worker_message);
        let input = json!({"model": "acme/local", "input": ["first", "second", "third"]});
        let response = proxy_openai_embeddings(
            State(Arc::clone(&gateway.state)),
            request("/v1/embeddings", input),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(response.extensions().get::<GatewayOwnedFault>().is_none());
        assert_eq!(response.headers()["x-sie-error-code"], code);
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let error = serde_json::from_slice::<Value>(&bytes).unwrap()["error"].take();
        assert_eq!(error["type"], oai_type::INVALID_REQUEST);
        assert_eq!(error["code"], oai_code::INVALID_REQUEST);
        assert_eq!(error["param"], format!("input[{failed}]"));
        assert_eq!(error["message"], message);

        let items = json!({"items": [{"text": "a"}, {"text": "b"}, {"text": "c"}]});
        let native = proxy_request(
            State(Arc::clone(&gateway.state)),
            request("/v1/encode/acme/local", items),
            "encode",
        )
        .await;
        assert_eq!(native.status(), native_status);
        if native_status == StatusCode::OK {
            // The native route answers only the items it encoded.
            let bytes = to_bytes(native.into_body(), 1 << 20).await.unwrap();
            let body = serde_json::from_slice::<Value>(&bytes).unwrap();
            assert_eq!(body["items"].as_array().map(Vec::len), Some(2), "{body}");
        }
    }
}

/// The over-cap message must name only remedies that actually work.
///
/// `encoding_format="base64"` was named in the first revision and is inert:
/// it is never forwarded to `/v1/encode`, and base64 is applied afterwards to
/// the OUTER response assembled from the very buffer that was refused. A
/// caller who followed it paid for a second identical encode and received a
/// byte-identical rejection.
#[test]
fn the_over_cap_message_does_not_name_the_inert_base64_remedy() {
    let body = embeddings_error(
        err_code::PAYLOAD_TOO_LARGE,
        Some("input"),
        format!(
            "the embedding response for this request is {} bytes, over the \
                 {MAX_COMPAT_RESPONSE_BODY}-byte limit; send fewer inputs per request",
            MAX_COMPAT_RESPONSE_BODY + 1
        ),
    );
    let rendered = serde_json::to_string(&body).expect("serialize");
    assert!(
        !rendered.contains("base64"),
        "base64 cannot shrink the capped body; naming it sends the caller \
             into a paid loop: {rendered}",
    );
    assert!(rendered.contains("send fewer inputs per request"));
}

/// `encoding_format` provably cannot change the body the cap measures.
///
/// This is the structural reason the remedy above was removed, pinned so a
/// future change that re-adds the advice has to make it true first: the inner
/// encode body is built from `input` alone.
#[test]
fn encoding_format_never_reaches_the_inner_encode_request() {
    let input = json!(["alpha", "beta"]);
    let (float_body, _) = openai_embeddings_encode_body(&input).expect("encode body");
    // There is no second builder that takes the format — the same call is
    // the only path for both `float` and `base64` callers, so the inner
    // reply, and therefore the capped buffer, is byte-identical.
    let (again, _) = openai_embeddings_encode_body(&input).expect("encode body");
    assert_eq!(float_body, again);
    let rendered = serde_json::to_string(&float_body).expect("serialize");
    assert!(
        !rendered.contains("encoding_format") && !rendered.contains("base64"),
        "the inner encode request carries no encoding hint: {rendered}",
    );
}
