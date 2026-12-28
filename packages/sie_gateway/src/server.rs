use axum::extract::DefaultBodyLimit;
use axum::http::{header, HeaderValue, Method, StatusCode, Uri};
use axum::routing::{delete, get, post};
use axum::Router;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::config::Config;
use crate::handlers::{
    audio, config_api, decisions, health, messages, models, moderations, pools, proxy, responses,
    speech, systemone,
};
use crate::middleware::audit::AuditLayer;
use crate::middleware::auth::AuthLayer;
use crate::middleware::metrics::apply_request_telemetry;
use crate::observability::metrics as telemetry;
use crate::openapi;
use crate::queue::backlog::{LaneBacklogSnapshot, LaneBacklogSource};
use crate::queue::dispatch::WorkDispatcher;
use crate::state::config_epoch::ConfigEpoch;
use crate::state::demand_tracker::{DemandTracker, PhysicalLane, PhysicalLaneCatalog};
use crate::state::model_registry::ModelRegistry;
use crate::state::pool_manager::{CapacityPoolSnapshot, PoolManager, DEFAULT_POOL_NAME};
use crate::state::worker_registry::WorkerRegistry;
use crate::types::{PoolState, WorkerState};
use tracing::warn;

/// A model served from a dedicated sandbox rather than a catalog bundle (#1841).
///
/// The managed service returns one of these from [`ModelAccessPolicy::sealed_route`]
/// for an org-registered custom model: it carries the routing tuple the dispatch
/// path would otherwise derive from a resolved bundle, so the proxy skips bundle /
/// profile resolution (a custom model has no bundle) and dispatches straight to the
/// sealed lane. Every value is supplied by the managed policy — the OSS proxy only
/// learns the generic rule "if a route is returned, use it verbatim." The
/// load-bearing field is `engine`: it is the SOLE discriminator the dispatcher
/// co-process uses to route a request to the per-org sealed sandbox.
pub struct SealedRoute {
    /// The wire engine marker (`"sealed"`) — the dispatcher co-process routes on it.
    pub engine: String,
    /// Synthetic bundle label; matches the registered sealed worker lane.
    pub bundle: String,
    /// Synthetic admission pool; matches the registered sealed worker lane.
    pub pool: String,
    /// Synthetic machine profile; the middle segment of the dispatch lane string.
    pub machine_profile: String,
}

/// The adapter a sealed model runs on, for the routes that answer from it.
///
/// A sealed model has no catalog entry, so [`ModelAccessPolicy::sealed_adapter`]
/// supplies what `/v1/decisions` and `/v1/systemone` read from the entry of a
/// catalog model.
pub struct SealedAdapter {
    /// The adapter class, `module:Class`.
    pub adapter_path: String,
    /// The names in the profile's `loadtime.labels`, in answer order. Empty
    /// when it configures none.
    pub labels: Vec<String>,
}

/// The answer of [`ModelAccessPolicy::sealed_adapter`].
pub type SealedAdapterFuture<'a> = Pin<
    Box<dyn Future<Output = Result<Option<SealedAdapter>, axum::response::Response>> + Send + 'a>,
>;

/// The output controls a sealed generation model answers with.
///
/// [`ModelAccessPolicy::sealed_generation`] supplies what the generation routes
/// read from the `tasks.generate.capabilities` of a catalog model.
pub struct SealedGeneration {
    /// The grammar kinds: `json_schema`, `regex` and `ebnf`.
    pub grammar: Vec<String>,
    /// Whether the model calls tools.
    pub tools: bool,
}

/// The answer of [`ModelAccessPolicy::sealed_generation`].
pub type SealedGenerationFuture<'a> = Pin<
    Box<
        dyn Future<Output = Result<Option<SealedGeneration>, axum::response::Response>> + Send + 'a,
    >,
>;

/// A deployment hook to keep certain models visible/servable only to authorized
/// callers, decided on the RESOLVED model id and the request extensions (which
/// carry the caller identity). The OSS self-host build installs no policy (every
/// model is global); the managed service supplies one that scopes org-registered
/// custom models to their owning org (#1841). It is consulted at model
/// resolution (the serve gate) AND at the `/v1/models` listing (the enumeration
/// filter), so a model hidden from a caller is indistinguishable from an absent
/// one — no cross-org existence oracle.
pub trait ModelAccessPolicy: Send + Sync {
    /// Whether `resolved_model` (the canonical, alias/`__`/case-resolved id) is
    /// visible to the caller identified in `ext`. `false` ⇒ treat as not found.
    ///
    /// A caller with no identity (empty `ext`) must never see more than an
    /// identified caller. Routes the gateway lets through without
    /// authenticating them ask with empty extensions, and they fail closed
    /// only because of this.
    fn visible(&self, resolved_model: &str, ext: &axum::http::Extensions) -> bool;

    /// A deployment-wide refusal to SERVE `resolved_model` at all — returned as
    /// the finished caller-facing response, or `None` to allow (#2542).
    ///
    /// Distinct from [`Self::visible`]: that one is CALLER-scoped and answers
    /// "not found" so a tenant cannot probe another tenant's models; this one is
    /// caller-independent ("we do not serve this model here") and owns its own
    /// status/envelope, because the reason is a deployment policy the OSS crate
    /// has no vocabulary for (the managed service answers `403 LICENSE_EXCLUDED`
    /// for a model whose upstream license forbids hosted serving).
    ///
    /// **Why it lives here.** Like `visible`, it is consulted at the model
    /// RESOLUTION seam, on the id the dispatcher will actually route — after
    /// alias expansion, `__`→`/`, and case folding. A gate that decides on the
    /// caller's raw string cannot see through a registry alias, so an alias
    /// pointing at a refused model would dispatch it; deciding here is what
    /// makes the verdict authoritative for the model a request resolves to.
    /// Before a bridge, the gateway also asks it about the remote profile the
    /// bridge would serve, with the request extensions minus the
    /// admission-outcome slot; a refusal there keeps the local route and is
    /// neither returned nor recorded. Edge gates upstream may still refuse
    /// early, but they are an optimisation, not the decision.
    ///
    /// `ext` carries the request extensions, so an implementation can record the
    /// refusal on whatever per-request observability slot the deployment
    /// installed. A refusal answered 503 records
    /// [`AdmissionOutcome::ServingUnavailable`](crate::observability::metrics::AdmissionOutcome::ServingUnavailable),
    /// so a temporary refusal is not counted as an authentication fault.
    /// Consulted AFTER `visible`, so a caller who may not see the
    /// model has already been answered the not-found shape and this refusal can
    /// never become a cross-tenant existence oracle. The default returns `None`,
    /// so the OSS self-host build refuses nothing.
    fn serving_refusal(
        &self,
        _resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<axum::response::Response> {
        None
    }

    /// If `resolved_model` is served from a dedicated sandbox (a #1841 org custom
    /// model) rather than a catalog bundle, return its [`SealedRoute`]. Consulted
    /// ONLY after [`Self::visible`] has passed, so the caller already owns any
    /// org-scoped model — implementations MUST NOT re-derive ownership here. The
    /// default (catalog-only OSS build) returns `None`, so with no policy installed
    /// there are no sealed models by construction.
    fn sealed_route(
        &self,
        _resolved_model: &str,
        _ext: &axum::http::Extensions,
    ) -> Option<SealedRoute> {
        None
    }

    /// The adapter of a model [`Self::sealed_route`] serves, or `None` when the
    /// deployment does not know it; the model then answers no decisions.
    ///
    /// Asked once or twice per decision request, only after [`Self::visible`]
    /// and [`Self::serving_refusal`] have passed for the caller and
    /// [`Self::sealed_route`] has returned a route. An implementation MUST NOT
    /// re-derive ownership here. `Err` is the finished response to a lookup
    /// that failed, in the shape [`Self::serving_refusal`] uses.
    fn sealed_adapter<'a>(
        &'a self,
        _resolved_model: &'a str,
        _ext: &'a axum::http::Extensions,
    ) -> SealedAdapterFuture<'a> {
        Box::pin(std::future::ready(Ok(None)))
    }

    /// The output controls of a model [`Self::sealed_route`] serves, or `None`
    /// when the deployment does not know them; the model then answers only
    /// plain generation requests.
    ///
    /// Asked at most once per request, and only for one with a grammar or
    /// tools. The conditions and the meaning of `Err` are those of
    /// [`Self::sealed_adapter`].
    fn sealed_generation<'a>(
        &'a self,
        _resolved_model: &'a str,
        _ext: &'a axum::http::Extensions,
    ) -> SealedGenerationFuture<'a> {
        Box::pin(std::future::ready(Ok(None)))
    }

    fn generation_route_policy(&self) -> Option<&dyn GenerationRoutePolicy> {
        None
    }

    /// Whether the request for `model` may be served through its remote
    /// profile `remote_model` for `reason`, for the caller in `ext`.
    ///
    /// It governs only the implicit routes of a bare model: a fallback bridge
    /// and a `threshold` route. A request that names the remote profile,
    /// directly or through an alias, is governed by [`Self::visible`] and
    /// [`Self::serving_refusal`] like any other model, so a caller who can see
    /// the remote profile can name it.
    ///
    /// The gateway asks only about a route it admits on its own: a bare model
    /// whose routing names `remote_model` and permits `reason`, no caller
    /// profile, bundle, pool or engine selector, no `X-SIE-Remote: forbid`, and
    /// a transport with execution authority v1. [`Self::visible`] and
    /// [`Self::serving_refusal`] have passed for `model` and for `remote_model`.
    /// Both ids are canonical and come from the registry snapshot that holds
    /// the route's worker hash. The gateway decides once per request, remote
    /// profile and reason, and reuses that decision.
    ///
    /// `false` keeps the local route: the caller receives the answer it would
    /// have received without a remote route. The default is `false`.
    fn remote_route_admitted(
        &self,
        _model: &str,
        _remote_model: &str,
        _reason: RemoteRouteReason,
        _ext: &axum::http::Extensions,
    ) -> bool {
        false
    }
}

/// Why the gateway would serve a bare-model request through the model's
/// remote profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RemoteRouteReason {
    /// The local route refused before accepting the work, for this trigger.
    Fallback(crate::types::model::FallbackTrigger),
    /// A `threshold` decision routes the request remotely.
    Threshold,
}

/// Customer-visible generation intent selected from a validated request.
///
/// Deployments may use a different physical model profile for structured
/// output (for example a non-speculative sibling). Keeping the intent generic
/// lets the OSS gateway expose one substrate-neutral routing seam without
/// learning about any managed provider or commercial catalog.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum GenerationRequestIntent {
    Default,
    Grammar,
}

/// Exact deployment-owned generation route selected before worker lookup.
///
/// The tuple is intentionally transport-neutral. Self-hosted compositions
/// install no policy and retain registry-driven routing. A managed composition
/// may install a policy compiled from its immutable desired state and route
/// customer requests to one exact physical model/lane.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GovernedGenerationRoute {
    /// Physical model id dispatched to the worker (possibly a profile variant).
    pub model: String,
    /// Exact compatible worker bundle.
    pub bundle: String,
    /// Exact physical queue pool.
    pub pool: String,
    /// Exact machine profile.
    pub machine_profile: String,
}

/// Optional deployment hook for exact generation routing.
///
/// The presence of a policy means generation is governed: returning `None`
/// fails that request closed rather than falling back to registry insertion
/// order. OSS/self-hosted gateways install no policy and remain unchanged.
pub trait GenerationRoutePolicy: Send + Sync {
    fn resolve(
        &self,
        customer_model: &str,
        intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute>;

    /// The governed route of `customer_model`'s remote profile for `intent`.
    ///
    /// `None` means generation for that model and intent is never bridged
    /// while this policy governs generation. A bridge is planned only when
    /// this route names the same model, bundle and pool as the registry's
    /// remote plan, and the bridged request dispatches on this route.
    fn resolve_remote(
        &self,
        _customer_model: &str,
        _intent: GenerationRequestIntent,
    ) -> Option<GovernedGenerationRoute> {
        None
    }
}

pub struct AppState {
    pub registry: Arc<WorkerRegistry>,
    pub config: Arc<Config>,
    pub model_registry: Arc<ModelRegistry>,
    pub pool_manager: Arc<PoolManager>,
    pub work_publisher: Option<Arc<dyn WorkDispatcher>>,
    pub lane_backlog_source: Option<Arc<dyn LaneBacklogSource>>,
    pub demand_tracker: Arc<DemandTracker>,
    /// Optional model-visibility policy (managed service; `None` = OSS, all
    /// models global). See [`ModelAccessPolicy`].
    pub model_access_policy: Option<Arc<dyn ModelAccessPolicy>>,
    /// Monotonic view of the furthest-known control-plane epoch. Written by
    /// bootstrap, the NATS delta handler, and the epoch poller; read by
    /// `GET /v1/configs/models/{id}/status`.
    pub config_epoch: ConfigEpoch,
}

impl AppState {
    /// State with no dispatcher, no lane backlog source, no model access
    /// policy and a fresh config epoch that nothing else shares. A
    /// composition sets the fields it needs over this with struct update
    /// syntax, so a new optional field does not break it. A composition that
    /// runs a config poller passes the poller's epoch the same way.
    pub fn new(
        registry: Arc<WorkerRegistry>,
        config: Arc<Config>,
        model_registry: Arc<ModelRegistry>,
        pool_manager: Arc<PoolManager>,
        demand_tracker: Arc<DemandTracker>,
    ) -> Self {
        Self {
            registry,
            config,
            model_registry,
            pool_manager,
            work_publisher: None,
            lane_backlog_source: None,
            demand_tracker,
            model_access_policy: None,
            config_epoch: ConfigEpoch::default(),
        }
    }

    /// The model aliases a request resolves through: the built-in and
    /// `SIE_GATEWAY_MODEL_ALIASES` aliases, with the control plane's aliases
    /// applied over them. A control-plane alias replaces a same-named one
    /// from the environment.
    pub fn model_aliases(&self) -> Cow<'_, HashMap<String, String>> {
        let distributed = self.model_registry.model_aliases();
        if distributed.is_empty() {
            return Cow::Borrowed(&self.config.model_aliases);
        }
        let mut aliases = self.config.model_aliases.clone();
        aliases.extend(
            distributed
                .iter()
                .map(|(alias, target)| (alias.clone(), target.clone())),
        );
        Cow::Owned(aliases)
    }

    /// Whether `/v1/models` may advertise `alias`: an operator declared it in
    /// `SIE_GATEWAY_MODEL_ALIASES` or through the control plane.
    pub fn publishes_model_alias(&self, alias: &str) -> bool {
        self.config.published_model_aliases.contains(alias)
            || self.model_registry.model_aliases().contains_key(alias)
    }
}

const KEDA_CAPACITY_RECONCILE_INTERVAL: Duration = Duration::from_secs(5);

/// Whether this gateway composition owns an authoritative durable queue
/// backlog. Managed Modal dispatch has no JetStream queue; it still exports
/// demand/lease/floor snapshots but must omit queue depth and freshness without
/// reporting an operational failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaneBacklogMode {
    JetStreamRequired,
    // Constructed by the managed gateway composition in the sibling crate.
    NotApplicable,
}

impl LaneBacklogMode {
    fn requires_jetstream(self) -> bool {
        matches!(self, Self::JetStreamRequired)
    }
}
const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

fn keda_capacity_reconciler_interval(metrics_exporter_enabled: bool) -> Option<Duration> {
    metrics_exporter_enabled.then_some(KEDA_CAPACITY_RECONCILE_INTERVAL)
}

fn keda_capacity_reconciler_jitter(seed: &str, interval: Duration) -> Duration {
    let interval_nanos = u64::try_from(interval.as_nanos())
        .unwrap_or(u64::MAX)
        .max(1);
    let hash = seed.bytes().fold(FNV_OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    });
    Duration::from_nanos(hash % interval_nanos)
}

/// Start the one shared KEDA capacity loop used by OSS and managed gateway
/// compositions. With no metrics exporter this returns before spawning, so
/// telemetry-disabled gateways pay no reconciliation or task cost.
pub fn spawn_keda_capacity_reconciler(
    state: Arc<AppState>,
    lane_backlog_mode: LaneBacklogMode,
) -> Option<tokio::task::JoinHandle<()>> {
    let interval_duration = keda_capacity_reconciler_interval(
        crate::observability::tracing::metrics_exporter_enabled(),
    )?;
    let initial_delay = keda_capacity_reconciler_jitter(
        &crate::observability::tracing::process_start_uuid(),
        interval_duration,
    );
    Some(tokio::spawn(async move {
        // Keep each process on a stable offset within the cadence. Replica
        // startups often coincide during a rollout; staggering both the first
        // and subsequent ticks prevents every gateway from issuing its
        // bounded JetStream lane scan in the same burst.
        let first_tick = tokio::time::Instant::now() + initial_delay;
        let mut interval = tokio::time::interval_at(first_tick, interval_duration);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            record_keda_capacity_snapshot(&state, lane_backlog_mode).await;
        }
    }))
}

/// Publish the gateway-owned KEDA state through the canonical OTel facade.
/// Capture reconciliation start time before any async registry reads. The
/// timestamp is recorded only after the state values, so a slow reconciliation
/// publishes an already-aged freshness marker and fails closed.
pub async fn record_keda_capacity_snapshot(state: &AppState, lane_backlog_mode: LaneBacklogMode) {
    let snapshot_started_unix_time_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64();
    match keda_capacity_snapshot(state, lane_backlog_mode).await {
        Ok(snapshot) => {
            telemetry::record_keda_capacity_snapshot(&snapshot, snapshot_started_unix_time_s)
        }
        Err(error) => warn!(
            error,
            "KEDA capacity reconciliation incomplete; retaining the prior values without refreshing freshness"
        ),
    }
}

/// Build the authoritative KEDA snapshot independently of the telemetry SDK.
/// Keeping this as a plain value makes control-path semantics directly
/// testable before the facade translates the event to OTel instruments.
pub(crate) async fn keda_capacity_snapshot(
    state: &AppState,
    lane_backlog_mode: LaneBacklogMode,
) -> Result<telemetry::KedaCapacitySnapshot, String> {
    let catalog = state.demand_tracker.catalog();
    let lane_backlogs = if catalog.is_empty() {
        LaneBacklogSnapshot::default()
    } else {
        match state.lane_backlog_source.as_ref() {
            Some(source) => match source.snapshot().await {
                Ok(snapshot) => snapshot,
                Err(error) => {
                    // Broker availability is lane-local to queue freshness.
                    // Keep the independent demand/lease/floor control state
                    // fresh while every missing queue lane ages out.
                    warn!(
                        error = %error,
                        failed_lanes = catalog.len(),
                        "JetStream lane backlog source failed; queue lanes will age out independently"
                    );
                    LaneBacklogSnapshot::default()
                }
            },
            None => {
                if lane_backlog_mode.requires_jetstream() {
                    warn!(
                        failed_lanes = catalog.len(),
                        "physical KEDA lanes configured without a JetStream backlog source; queue lanes will age out"
                    );
                }
                LaneBacklogSnapshot::default()
            }
        }
    };
    if let Some((lane, detail)) = lane_backlogs.failures().first_key_value() {
        warn!(
            failed_lanes = lane_backlogs.failures().len(),
            first_failed_lane = %lane,
            first_error = %detail,
            "JetStream lane backlog reconciliation was partial; successful lanes remain fresh"
        );
    }
    let pools = state.pool_manager.capacity_pools().await;
    let pending_lanes = state.demand_tracker.active_lanes();
    let workers = state.registry.workers().await;
    let loading_workers =
        worker_loading_reports(workers.values(), state.registry.heartbeat_timeout());
    build_keda_capacity_snapshot(
        catalog,
        &lane_backlogs,
        &pools,
        pending_lanes,
        &loading_workers,
    )
}

/// One worker's contribution to `sie.gateway.model_loads_in_progress`.
///
/// `heartbeat_fresh` is the normal heartbeat timeout. A stale worker stays in
/// the registry until a later eviction, but it must not keep a lane at 1.
#[derive(Clone, Debug, PartialEq, Eq)]
struct WorkerLoadingReport {
    pool: String,
    machine_profile: String,
    bundle: String,
    loading: bool,
    heartbeat_fresh: bool,
}

fn worker_loading_reports<'a>(
    workers: impl IntoIterator<Item = &'a WorkerState>,
    heartbeat_timeout: Duration,
) -> Vec<WorkerLoadingReport> {
    workers
        .into_iter()
        .map(|worker| WorkerLoadingReport {
            pool: worker.pool_name.clone(),
            machine_profile: worker.machine_profile.clone(),
            bundle: worker.bundle.clone(),
            loading: worker.model_load_in_progress,
            heartbeat_fresh: worker.last_heartbeat.elapsed() <= heartbeat_timeout,
        })
        .collect()
}

fn build_keda_capacity_snapshot(
    catalog: &PhysicalLaneCatalog,
    lane_backlogs: &LaneBacklogSnapshot,
    pools: &[CapacityPoolSnapshot],
    pending_lanes: Vec<PhysicalLane>,
    loading_workers: &[WorkerLoadingReport],
) -> Result<telemetry::KedaCapacitySnapshot, String> {
    if lane_backlogs
        .values()
        .keys()
        .any(|lane| !catalog.contains(lane))
        || lane_backlogs
            .failures()
            .keys()
            .any(|lane| !catalog.contains(lane))
    {
        return Err(format!(
            "JetStream backlog snapshot contains a lane outside the physical catalog (snapshot={}, catalog={})",
            lane_backlogs.len(),
            catalog.len()
        ));
    }
    let catalog_lanes = catalog.lanes();
    let lane_queue_depth = catalog_lanes
        .iter()
        .filter_map(|lane| {
            let value = lane_backlogs.get(lane).copied()?;
            Some(telemetry::LaneSnapshot {
                pool: lane.pool().to_string(),
                machine_profile: lane.machine_profile().to_string(),
                bundle: lane.bundle().to_string(),
                value: value as f64,
            })
        })
        .collect();
    let pending_lanes: HashSet<_> = pending_lanes.into_iter().collect();
    let pending_demand = complete_lane_snapshot(&catalog_lanes, |lane| {
        if pending_lanes.contains(lane) {
            1.0
        } else {
            0.0
        }
    });
    let pool_warm_floor_by_lane: HashMap<_, _> =
        crate::state::warm_floor::warm_floor_values_from_capacity(pools)
            .into_iter()
            .filter_map(|value| {
                let lane = catalog.resolve(&value.pool, &value.machine_profile, &value.bundle)?;
                Some((lane, f64::from(value.value)))
            })
            .collect();
    let pool_warm_floor = complete_lane_snapshot(&catalog_lanes, |lane| {
        pool_warm_floor_by_lane.get(lane).copied().unwrap_or(0.0)
    });
    Ok(telemetry::KedaCapacitySnapshot {
        pending_demand,
        lane_queue_depth,
        active_lease_gpus: active_lease_values(pools, catalog, &catalog_lanes),
        pool_warm_floor,
        model_loads_in_progress: model_loads_in_progress(catalog, &catalog_lanes, loading_workers),
    })
}

/// 1 when any fresh worker in the catalog lane is loading a model, else 0.
///
/// Queue depth is not an input (#293). Every configured lane is present,
/// including an explicit 0 when the lane has no live workers.
fn model_loads_in_progress(
    catalog: &PhysicalLaneCatalog,
    catalog_lanes: &[PhysicalLane],
    loading_workers: &[WorkerLoadingReport],
) -> Vec<telemetry::LaneSnapshot> {
    let mut loading_lanes = HashSet::new();
    for worker in loading_workers {
        if !worker.heartbeat_fresh || !worker.loading {
            continue;
        }
        let Some(lane) = catalog.resolve(&worker.pool, &worker.machine_profile, &worker.bundle)
        else {
            continue;
        };
        loading_lanes.insert(lane);
    }
    complete_lane_snapshot(catalog_lanes, |lane| {
        if loading_lanes.contains(lane) {
            1.0
        } else {
            0.0
        }
    })
}

fn complete_lane_snapshot(
    catalog_lanes: &[PhysicalLane],
    mut value_for: impl FnMut(&PhysicalLane) -> f64,
) -> Vec<telemetry::LaneSnapshot> {
    catalog_lanes
        .iter()
        .map(|lane| telemetry::LaneSnapshot {
            pool: lane.pool().to_string(),
            machine_profile: lane.machine_profile().to_string(),
            bundle: lane.bundle().to_string(),
            value: value_for(lane).max(0.0),
        })
        .collect()
}

fn active_lease_values(
    pools: &[CapacityPoolSnapshot],
    catalog: &PhysicalLaneCatalog,
    catalog_lanes: &[PhysicalLane],
) -> Vec<telemetry::LaneSnapshot> {
    let mut active_workers_by_lane: HashMap<PhysicalLane, HashSet<String>> = HashMap::new();
    for pool in pools {
        if pool.name.eq_ignore_ascii_case(DEFAULT_POOL_NAME) || pool.state != PoolState::Active {
            continue;
        }
        for worker in &pool.assigned_workers {
            let worker_key = if worker.name.trim().is_empty() {
                worker.url.clone()
            } else {
                worker.name.clone()
            };
            let bundle = if worker.bundle.trim().is_empty() {
                "default"
            } else {
                worker.bundle.as_str()
            };
            let Some(lane) = catalog.resolve(&pool.queue_pool, &worker.gpu, bundle) else {
                continue;
            };
            active_workers_by_lane
                .entry(lane)
                .or_default()
                .insert(worker_key);
        }
    }

    complete_lane_snapshot(catalog_lanes, |lane| {
        active_workers_by_lane
            .get(lane)
            .map_or(0.0, |workers| workers.len() as f64)
    })
}

/// Where the customer-facing `event="api_request"` audit record is emitted for
/// one composition.
///
/// The record's `status` is read as the status the client received, so the
/// [`AuditLayer`] has to sit outside everything that can replace a response.
/// See the `middleware::audit` module docs for the full contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AuditPlacement {
    /// Emit inside this route stack. Correct wherever nothing outside the core
    /// rewrites a handler response — the OSS composition.
    Core,
    /// Omit the layer here. The caller installs [`AuditLayer`] itself, outside
    /// every response-rewriting layer it adds, so the record carries the final
    /// status when managed billing rewrites an inner 503 to 402.
    Composition,
}

pub fn create_router(state: Arc<AppState>, config: Arc<Config>) -> Router {
    apply_request_telemetry(create_router_core(state, config, AuditPlacement::Core))
}

/// Build the reusable gateway route stack without the outer request telemetry
/// layer.
///
/// Managed compositions add admission middleware and cloud-owned routes around
/// this core, then call [`apply_request_telemetry`] after the final merge so
/// early 401/402/403 responses are observed whenever a request signal is live.
/// They also pass [`AuditPlacement::Composition`] and install the audit layer
/// outside their own response-rewriting gates. Standalone callers should use
/// [`create_router`], which preserves the OSS composition and conditionally
/// adds that layer.
pub fn create_router_core(
    state: Arc<AppState>,
    config: Arc<Config>,
    audit: AuditPlacement,
) -> Router {
    let router = Router::new()
        // Status page
        .route("/", get(health::status_page))
        // Health endpoints
        .route("/healthz", get(health::healthz))
        .route("/readyz", get(health::readyz))
        .route("/health", get(health::health))
        // API description
        .route("/openapi.json", get(openapi::openapi_json))
        // Rendered API reference (Redoc) + its vendored, self-contained bundle.
        .route("/docs", get(openapi::docs_ui))
        .route("/docs/redoc.standalone.js", get(openapi::redoc_asset))
        // Models endpoints. `{*model}` accepts slash-bearing IDs.
        .route("/v1/models", get(models::get_models))
        .route("/v1/models/{*model}", get(models::get_model))
        // Pool endpoints
        .route("/v1/pools", post(pools::create_pool))
        .route("/v1/pools", get(pools::list_pools))
        .route("/v1/pools/{name}", get(pools::get_pool))
        .route("/v1/pools/{name}", delete(pools::delete_pool))
        .route("/v1/pools/{name}/renew", post(pools::renew_pool))
        // Config API endpoints. Gateway is read-only; config writes go to
        // `packages/sie_config`. `POST /v1/configs/models` is not
        // registered, so axum returns `405 Method Not Allowed` for write
        // attempts against the gateway (no shim, no redirect body).
        //
        // The `{*id}` wildcard exists because model IDs commonly contain
        // slashes (e.g. `BAAI/bge-m3`). A trailing `/status` suffix on
        // the same wildcard is disambiguated inside
        // `get_model_config_or_status` — see that handler's doc comment
        // for the routing contract.
        .route("/v1/configs/models", get(config_api::get_model_configs))
        .route(
            "/v1/configs/models/{*id}",
            get(config_api::get_model_config_or_status),
        )
        .route("/v1/configs/bundles", get(config_api::get_bundle_configs))
        .route(
            "/v1/configs/bundles/{id}",
            get(config_api::get_bundle_config),
        )
        .route("/v1/configs/resolve", post(config_api::resolve_config))
        // WebSocket cluster status
        .route("/ws/cluster-status", get(health::ws_cluster_status))
        .route(
            "/v1/audio/transcriptions",
            post(audio::proxy_openai_transcription)
                .layer(DefaultBodyLimit::max(audio::MAX_MULTIPART_BYTES)),
        )
        .route(
            "/v1/audio/speech",
            post(speech::proxy_openai_speech)
                .layer(DefaultBodyLimit::max(speech::MAX_SPEECH_REQUEST_BYTES)),
        )
        .route("/v1/embeddings", post(proxy::proxy_openai_embeddings))
        .route("/v1/rerank", post(proxy::proxy_rerank))
        .route("/v2/rerank", post(proxy::proxy_rerank_v2))
        // System One-compatible typed decisions over the native extract primitive.
        .route("/v1/systemone", post(systemone::proxy_systemone))
        .route("/v1/decisions", post(decisions::proxy_decisions))
        .route("/v1/chat/completions", post(proxy::proxy_chat))
        // OpenAI legacy Completions — raw-prompt continuation (non-streaming).
        .route("/v1/completions", post(proxy::proxy_completions))
        // OpenAI Responses API, translated onto chat completions.
        .route("/v1/responses", post(responses::proxy_responses))
        // Anthropic Messages API, translated onto chat completions.
        .route("/v1/messages", post(messages::proxy_messages))
        .route("/v1/moderations", post(moderations::proxy_moderations))
        // Proxy endpoints - use wildcard for model path
        .route("/v1/encode/{*model}", post(proxy::proxy_encode))
        .route("/v1/score/{*model}", post(proxy::proxy_score))
        .route("/v1/extract/{*model}", post(proxy::proxy_extract))
        .route("/v1/generate/{*model}", post(proxy::proxy_generate));

    // JSON bodies for an unknown path (404) and an unsupported method (405).
    // Both fallbacks sit inside every layer below, so auth still answers
    // first and the envelope layers give each route family its error shape.
    let allow_probe = allow_probe(&router, &state);
    let router = router
        .method_not_allowed_fallback(move |method: Method, uri: Uri| {
            let probe = allow_probe.clone();
            async move {
                let allow = allowed_methods(probe, &method, &uri).await;
                crate::http_error::method_not_allowed(&method, uri.path(), allow.as_ref())
            }
        })
        .fallback(|method: Method, uri: Uri| async move {
            crate::http_error::route_not_found(&method, uri.path())
        });

    let router = match audit {
        AuditPlacement::Core => router.layer(AuditLayer::new()),
        AuditPlacement::Composition => router,
    };

    router
        .layer(AuthLayer::new(config))
        .layer(axum::middleware::from_fn(
            crate::http_error::request_id_on_error,
        ))
        .layer(axum::middleware::from_fn(
            messages::anthropic_error_envelope,
        ))
        .layer(axum::middleware::from_fn(
            crate::http_error::openai_error_envelope,
        ))
        .with_state(state)
}

/// A copy of the route table whose every endpoint, handler and fallback
/// alike, answers an empty `405` without running. (A non-success status:
/// axum skips `Allow` on a successful `CONNECT` answer.)
///
/// axum adds `Allow` outside every router layer, after a custom method
/// fallback has already rendered its body, so the fallback cannot read the
/// header from its own response. axum also adds it to this copy's answer
/// whenever the request's method fell through to the route's method
/// fallback. Re-routing the same method and URI through the copy therefore
/// recovers the header from the same table, with no second list of methods
/// to keep in step, and nothing the request names is ever executed here.
fn allow_probe(routes: &Router<Arc<AppState>>, state: &Arc<AppState>) -> Router {
    routes
        .clone()
        .layer(axum::middleware::from_fn(
            |_request: axum::extract::Request, _next: axum::middleware::Next| async {
                StatusCode::METHOD_NOT_ALLOWED
            },
        ))
        .with_state(Arc::clone(state))
}

/// The `Allow` header the route table gives `method uri`, if any.
async fn allowed_methods(mut probe: Router, method: &Method, uri: &Uri) -> Option<HeaderValue> {
    let request = axum::extract::Request::builder()
        .method(method.clone())
        .uri(uri.clone())
        .body(axum::body::Body::empty())
        .ok()?;
    let response = tower::Service::call(&mut probe, request).await.ok()?;
    response.headers().get(header::ALLOW).cloned()
}

#[cfg(test)]
mod capacity_snapshot_tests {
    use std::hint::black_box;
    use std::time::Instant;

    use super::*;
    use crate::state::demand_tracker::{PhysicalLane, PhysicalLaneCatalog};
    use crate::types::pool::{AssignedWorker, Pool, PoolSpec, PoolStatus};

    #[test]
    fn keda_capacity_reconciler_has_no_disabled_task_plan() {
        assert_eq!(keda_capacity_reconciler_interval(false), None);
        assert_eq!(
            keda_capacity_reconciler_interval(true),
            Some(Duration::from_secs(5))
        );
    }

    #[test]
    fn managed_backlog_mode_declares_jetstream_not_applicable() {
        assert!(LaneBacklogMode::JetStreamRequired.requires_jetstream());
        assert!(!LaneBacklogMode::NotApplicable.requires_jetstream());
    }

    #[test]
    fn keda_capacity_reconciler_staggers_processes_within_one_interval() {
        let interval = Duration::from_secs(5);
        let first = keda_capacity_reconciler_jitter("gateway-process-a", interval);
        let second = keda_capacity_reconciler_jitter("gateway-process-b", interval);

        assert!(first < interval);
        assert!(second < interval);
        assert_ne!(first, second);
        assert_eq!(
            first,
            keda_capacity_reconciler_jitter("gateway-process-a", interval)
        );
    }

    fn lane_catalog(lanes: &[(&str, &str, &str)]) -> PhysicalLaneCatalog {
        PhysicalLaneCatalog::try_new(
            lanes.iter().map(|(pool, profile, bundle)| {
                PhysicalLane::try_new(pool, profile, bundle).unwrap()
            }),
        )
        .unwrap()
    }

    fn pool(
        name: &str,
        state: PoolState,
        queue_pool: &str,
        workers: Vec<AssignedWorker>,
    ) -> CapacityPoolSnapshot {
        CapacityPoolSnapshot::from_pool(&Pool {
            spec: PoolSpec {
                name: name.to_string(),
                queue_pool: queue_pool.to_string(),
                bundle: None,
                gpus: HashMap::new(),
                gpu_caps: HashMap::new(),
                ttl_seconds: None,
                minimum_worker_count: 0,
                pinned_models: Vec::new(),
            },
            status: PoolStatus {
                state,
                assigned_workers: workers,
                ..Default::default()
            },
        })
    }

    #[test]
    fn active_leases_use_physical_lane_and_deduplicate_workers() {
        let catalog = lane_catalog(&[("shared", "l4", "default")]);
        let catalog_lanes = catalog.lanes();
        let worker = AssignedWorker {
            name: "worker-1".to_string(),
            url: "http://worker-1".to_string(),
            gpu: "L4".to_string(),
            bundle: "DEFAULT".to_string(),
        };
        assert_eq!(
            active_lease_values(
                &[
                    pool(
                        "tenant-a",
                        PoolState::Active,
                        "SHARED",
                        vec![worker.clone()],
                    ),
                    pool("tenant-b", PoolState::Active, "shared", vec![worker]),
                    pool("pending", PoolState::Pending, "shared", vec![]),
                    pool("DEFAULT", PoolState::Active, "", vec![]),
                ],
                &catalog,
                &catalog_lanes,
            ),
            vec![telemetry::LaneSnapshot {
                pool: "shared".to_string(),
                machine_profile: "l4".to_string(),
                bundle: "default".to_string(),
                value: 1.0,
            }]
        );
    }

    #[test]
    fn active_lease_outside_physical_catalog_cannot_create_nonzero_state() {
        let catalog = lane_catalog(&[("default", "l4", "default")]);
        let catalog_lanes = catalog.lanes();
        let attacker_worker = AssignedWorker {
            name: "worker-attacker".to_string(),
            url: "http://worker-attacker".to_string(),
            gpu: "caller-profile-999".to_string(),
            bundle: "default".to_string(),
        };

        assert_eq!(
            active_lease_values(
                &[pool(
                    "tenant",
                    PoolState::Active,
                    "caller-pool-999",
                    vec![attacker_worker],
                )],
                &catalog,
                &catalog_lanes,
            ),
            vec![telemetry::LaneSnapshot {
                pool: "default".to_string(),
                machine_profile: "l4".to_string(),
                bundle: "default".to_string(),
                value: 0.0,
            }]
        );
    }

    #[test]
    fn cold_start_seeds_one_zero_per_catalog_lane_for_nonqueue_state() {
        let catalog = lane_catalog(&[("default", "l4", "default"), ("shared", "h100", "sglang")]);

        let snapshot = build_keda_capacity_snapshot(
            &catalog,
            &LaneBacklogSnapshot::default(),
            &[],
            Vec::new(),
            &[],
        )
        .unwrap();
        let expected = vec![
            telemetry::LaneSnapshot {
                pool: "default".to_string(),
                machine_profile: "l4".to_string(),
                bundle: "default".to_string(),
                value: 0.0,
            },
            telemetry::LaneSnapshot {
                pool: "shared".to_string(),
                machine_profile: "h100".to_string(),
                bundle: "sglang".to_string(),
                value: 0.0,
            },
        ];

        assert_eq!(snapshot.pending_demand, expected);
        assert_eq!(snapshot.active_lease_gpus, expected);
        assert_eq!(snapshot.pool_warm_floor, expected);
        assert_eq!(snapshot.model_loads_in_progress, expected);
        assert!(snapshot.lane_queue_depth.is_empty());

        let (_, exported_points) = telemetry::benchmark_keda_capacity_emit_export(&snapshot);
        assert_eq!(exported_points, catalog.len() * 4);
    }

    fn loading_worker(
        pool: &str,
        machine_profile: &str,
        bundle: &str,
        models: &[&str],
        fresh: bool,
    ) -> WorkerLoadingReport {
        WorkerLoadingReport {
            pool: pool.to_string(),
            machine_profile: machine_profile.to_string(),
            bundle: bundle.to_string(),
            loading: models.iter().any(|model| !model.trim().is_empty()),
            heartbeat_fresh: fresh,
        }
    }

    #[test]
    fn loading_models_hold_the_lane_at_one_when_queue_depth_is_zero() {
        let catalog = lane_catalog(&[("default", "l4", "default"), ("shared", "h100", "sglang")]);
        let idle = catalog.resolve("default", "l4", "default").unwrap();
        let backlogs = LaneBacklogSnapshot::from([(idle, 0)]);
        let snapshot = build_keda_capacity_snapshot(
            &catalog,
            &backlogs,
            &[],
            Vec::new(),
            &[
                loading_worker("DEFAULT", "L4", "DEFAULT", &["org/loading"], true),
                loading_worker("shared", "h100", "sglang", &[], true),
                loading_worker("shared", "h100", "sglang", &["   "], true),
            ],
        )
        .unwrap();

        assert_eq!(snapshot.lane_queue_depth[0].value, 0.0);
        assert_eq!(
            snapshot.model_loads_in_progress,
            vec![
                telemetry::LaneSnapshot {
                    pool: "default".to_string(),
                    machine_profile: "l4".to_string(),
                    bundle: "default".to_string(),
                    value: 1.0,
                },
                telemetry::LaneSnapshot {
                    pool: "shared".to_string(),
                    machine_profile: "h100".to_string(),
                    bundle: "sglang".to_string(),
                    value: 0.0,
                },
            ]
        );
    }

    #[test]
    fn stale_or_absent_workers_emit_explicit_zero_for_model_loads() {
        let catalog = lane_catalog(&[("default", "l4", "default")]);
        let expected = vec![telemetry::LaneSnapshot {
            pool: "default".to_string(),
            machine_profile: "l4".to_string(),
            bundle: "default".to_string(),
            value: 0.0,
        }];
        let stale = build_keda_capacity_snapshot(
            &catalog,
            &LaneBacklogSnapshot::default(),
            &[],
            Vec::new(),
            &[loading_worker(
                "default",
                "l4",
                "default",
                &["org/loading"],
                false,
            )],
        )
        .unwrap();
        let none = build_keda_capacity_snapshot(
            &catalog,
            &LaneBacklogSnapshot::default(),
            &[],
            Vec::new(),
            &[],
        )
        .unwrap();
        let foreign = build_keda_capacity_snapshot(
            &catalog,
            &LaneBacklogSnapshot::default(),
            &[],
            Vec::new(),
            &[loading_worker(
                "attacker",
                "l4",
                "default",
                &["org/loading"],
                true,
            )],
        )
        .unwrap();

        assert_eq!(stale.model_loads_in_progress, expected);
        assert_eq!(none.model_loads_in_progress, expected);
        assert_eq!(foreign.model_loads_in_progress, expected);
    }

    #[test]
    fn heartbeat_timeout_marks_a_loading_worker_stale() {
        let timeout = Duration::from_secs(30);
        let mut fresh = crate::types::WorkerState {
            url: "http://fresh".into(),
            name: "fresh".into(),
            health: crate::types::WorkerHealth::Healthy,
            gpu_count: 1,
            ready_gpu_slots: 1,
            machine_profile: "l4".into(),
            bundle: "default".into(),
            bundle_config_hash: String::new(),
            supports_execution_authority_v1: false,
            supports_numerical_admission_v1: false,
            supports_numerical_admission_subject_v1: false,
            numerical_process_inventory: None,
            models: vec![],
            model_load_in_progress: true,
            queue_depth: 0,
            pending_cost: 0,
            inflight_batches: 0,
            memory_used_bytes: 0,
            memory_total_bytes: 0,
            last_heartbeat: Instant::now(),
            pool_name: "default".into(),
            saturated: false,
            unsupported_models: std::sync::Arc::from([]),
            unsupported_overflow: false,
        };
        let mut stale = fresh.clone();
        stale.url = "http://stale".into();
        stale.queue_depth = 40;
        stale.last_heartbeat = Instant::now()
            .checked_sub(timeout + Duration::from_secs(1))
            .unwrap();
        let reports = worker_loading_reports([&fresh, &stale], timeout);
        assert!(reports[0].heartbeat_fresh && reports[0].loading);
        assert!(!reports[1].heartbeat_fresh);
        fresh.model_load_in_progress = false;
        let cleared = worker_loading_reports([&fresh], timeout);
        assert!(!cleared[0].loading);
    }

    #[test]
    fn broker_backlogs_preserve_exact_lane_labels_and_explicit_zero() {
        let catalog = lane_catalog(&[("default", "l4", "default"), ("shared", "h100", "sglang")]);
        let backlogs = LaneBacklogSnapshot::from([
            (
                PhysicalLane::try_new("default", "l4", "default").unwrap(),
                7,
            ),
            (
                PhysicalLane::try_new("shared", "h100", "sglang").unwrap(),
                0,
            ),
        ]);

        let snapshot =
            build_keda_capacity_snapshot(&catalog, &backlogs, &[], Vec::new(), &[]).unwrap();
        assert_eq!(
            snapshot.lane_queue_depth,
            vec![
                telemetry::LaneSnapshot {
                    pool: "default".to_string(),
                    machine_profile: "l4".to_string(),
                    bundle: "default".to_string(),
                    value: 7.0,
                },
                telemetry::LaneSnapshot {
                    pool: "shared".to_string(),
                    machine_profile: "h100".to_string(),
                    bundle: "sglang".to_string(),
                    value: 0.0,
                },
            ]
        );
    }

    #[test]
    fn incomplete_broker_snapshot_ages_out_only_missing_lane() {
        let catalog = lane_catalog(&[("default", "l4", "default")]);
        let snapshot = build_keda_capacity_snapshot(
            &catalog,
            &LaneBacklogSnapshot::default(),
            &[],
            Vec::new(),
            &[],
        )
        .unwrap();
        assert!(snapshot.lane_queue_depth.is_empty());
    }

    #[test]
    fn no_queue_topology_retains_nonqueue_capacity_state() {
        let catalog = lane_catalog(&[("default", "l4", "default")]);
        let lane = catalog.resolve("default", "l4", "default").unwrap();
        let snapshot = build_keda_capacity_snapshot(
            &catalog,
            &LaneBacklogSnapshot::default(),
            &[],
            vec![lane],
            &[],
        )
        .unwrap();

        assert!(snapshot.lane_queue_depth.is_empty());
        assert_eq!(snapshot.pending_demand.len(), 1);
    }

    #[test]
    fn foreign_broker_snapshot_fails_closed() {
        let catalog = lane_catalog(&[("default", "l4", "default")]);
        let foreign = LaneBacklogSnapshot::from([(
            PhysicalLane::try_new("attacker", "l4", "default").unwrap(),
            99,
        )]);
        assert!(build_keda_capacity_snapshot(&catalog, &foreign, &[], Vec::new(), &[]).is_err());
    }

    #[test]
    fn one_corrupt_broker_lane_does_not_suppress_healthy_or_global_state() {
        let catalog = lane_catalog(&[("healthy", "l4", "default"), ("corrupt", "h100", "sglang")]);
        let healthy = catalog.resolve("healthy", "l4", "default").unwrap();
        let corrupt = catalog.resolve("corrupt", "h100", "sglang").unwrap();
        let partial = LaneBacklogSnapshot::from([(healthy, 4)]);

        let snapshot =
            build_keda_capacity_snapshot(&catalog, &partial, &[], vec![corrupt.clone()], &[])
                .unwrap();

        assert_eq!(
            snapshot.lane_queue_depth,
            vec![telemetry::LaneSnapshot {
                pool: "healthy".to_string(),
                machine_profile: "l4".to_string(),
                bundle: "default".to_string(),
                value: 4.0,
            }]
        );
        assert_eq!(
            snapshot.pending_demand,
            vec![
                telemetry::LaneSnapshot {
                    pool: corrupt.pool().to_string(),
                    machine_profile: corrupt.machine_profile().to_string(),
                    bundle: corrupt.bundle().to_string(),
                    value: 1.0,
                },
                telemetry::LaneSnapshot {
                    pool: "healthy".to_string(),
                    machine_profile: "l4".to_string(),
                    bundle: "default".to_string(),
                    value: 0.0,
                },
            ],
            "independent demand state must remain publishable"
        );
    }

    /// Release-only raw wall-clock benchmark for realistic compact capacity
    /// state: 1,024 physical lanes and two logical pools per lane. It includes
    /// broker-view cloning, semantic snapshot construction,
    /// OTel recording, and one exporter flush. Lock wait and allocator counts
    /// are not instrumented and must not be inferred from the output.
    ///
    /// One invocation collects three independently warmed samples:
    /// `mise exec -- cargo test --manifest-path packages/sie_gateway/Cargo.toml --release --lib keda_capacity_build_emit_export_microbenchmark -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "release microbenchmark; run explicitly with --release --ignored --nocapture"]
    fn keda_capacity_build_emit_export_microbenchmark() {
        const SAMPLES: usize = 3;
        const LANES: usize = crate::state::demand_tracker::MAX_CONFIGURED_PHYSICAL_LANES;
        const LOGICAL_POOLS_PER_LANE: usize = 2;
        const BUILD_ITERATIONS: usize = 10;

        let lanes: Vec<_> = (0..LANES)
            .map(|index| PhysicalLane::try_new(&format!("pool-{index}"), "l4", "default").unwrap())
            .collect();
        let catalog = PhysicalLaneCatalog::try_new(lanes.iter().cloned()).unwrap();
        let backlogs: LaneBacklogSnapshot = lanes
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, lane)| (lane, (index % 11) as u64))
            .collect();
        let pools: Vec<_> = (0..LANES)
            .flat_map(|lane_index| {
                (0..LOGICAL_POOLS_PER_LANE).map(move |pool_index| CapacityPoolSnapshot {
                    name: format!("tenant-{lane_index}-{pool_index}"),
                    queue_pool: format!("pool-{lane_index}"),
                    bundle: "default".to_string(),
                    machine_profiles: vec!["l4".to_string()],
                    minimum_worker_count: 1,
                    state: PoolState::Active,
                    assigned_workers: vec![AssignedWorker {
                        name: format!("worker-{lane_index}-{pool_index}"),
                        url: format!("http://worker-{lane_index}-{pool_index}"),
                        gpu: "l4".to_string(),
                        bundle: "default".to_string(),
                    }],
                })
            })
            .collect();

        let mut snapshot = telemetry::KedaCapacitySnapshot::default();
        let mut build_samples = [0.0; SAMPLES];
        for sample in &mut build_samples {
            let backlog_view = black_box(backlogs.clone());
            let pool_view = black_box(pools.clone());
            let _ = build_keda_capacity_snapshot(
                black_box(&catalog),
                black_box(&backlog_view),
                black_box(&pool_view),
                black_box(lanes.clone()),
                black_box(&[]),
            )
            .unwrap();

            let build_started = Instant::now();
            for _ in 0..BUILD_ITERATIONS {
                let backlog_view = black_box(backlogs.clone());
                let pool_view = black_box(pools.clone());
                snapshot = build_keda_capacity_snapshot(
                    black_box(&catalog),
                    black_box(&backlog_view),
                    black_box(&pool_view),
                    black_box(lanes.clone()),
                    black_box(&[]),
                )
                .unwrap();
            }
            *sample = build_started.elapsed().as_secs_f64() * 1_000.0 / BUILD_ITERATIONS as f64;
        }
        assert_eq!(snapshot.pending_demand.len(), LANES);
        assert_eq!(snapshot.lane_queue_depth.len(), LANES);
        assert_eq!(snapshot.active_lease_gpus.len(), LANES);
        assert_eq!(snapshot.pool_warm_floor.len(), LANES);
        assert_eq!(snapshot.model_loads_in_progress.len(), LANES);

        let mut emit_export_samples = [0.0; SAMPLES];
        for sample in &mut emit_export_samples {
            let (_, warmup_points) = telemetry::benchmark_keda_capacity_emit_export(&snapshot);
            assert_eq!(warmup_points, LANES * 6);
            let (elapsed, exported_points) =
                telemetry::benchmark_keda_capacity_emit_export(&snapshot);
            assert_eq!(exported_points, LANES * 6);
            *sample = elapsed.as_secs_f64() * 1_000.0;
        }
        let build_median_ms = telemetry::telemetry_benchmark_median(build_samples);
        let emit_export_median_ms = telemetry::telemetry_benchmark_median(emit_export_samples);
        println!(
            "gateway_keda_capacity_build_emit_export lanes={LANES} broker_lane_values={} logical_pools={} samples={SAMPLES} build_iterations_per_sample={BUILD_ITERATIONS} compact_clone_and_build_ms_per_snapshot={build_samples:?} compact_clone_and_build_median_ms_per_snapshot={build_median_ms:.3} emit_and_force_flush_ms={emit_export_samples:?} emit_and_force_flush_median_ms={emit_export_median_ms:.3} exported_points={} lock_wait=excluded allocation_measurement=not_instrumented",
            backlogs.len(),
            pools.len(),
            LANES * 6,
        );
    }
}

#[cfg(test)]
mod route_fallback_tests {
    //! Wire contract for unregistered routes and unsupported methods.
    //!
    //! The Files, Batches, batch-cancel, and file-upload surfaces
    //! (`/v1/files*`, `/v1/batches*`, `/v1/batches/{id}/cancel`,
    //! `POST /v1/files`) are routes that compatible `.files`/`.batches`
    //! clients may call. The inference gateway does not implement them, so
    //! the router's fallback answers them with `404 NOT_FOUND` and a JSON
    //! body that names only the method and path the caller sent — never a
    //! 500 and never a handler's answer.
    //!
    //! A registered path hit with a method it does not serve answers
    //! `405 METHOD_NOT_ALLOWED` with a JSON body that lists the allowed
    //! methods, and keeps axum's `Allow` header. Both fallbacks run inside
    //! the auth layer, so an unauthenticated caller still gets `401` first.

    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::Duration;

    use axum::body::{to_bytes, Body};
    use axum::http::{HeaderMap, Request, StatusCode};
    use axum::Router;
    use tower::ServiceExt;

    use crate::config::Config;
    use crate::server::{create_router, AppState};
    use crate::state::demand_tracker::DemandTracker;
    use crate::state::model_registry::ModelRegistry;
    use crate::state::pool_manager::PoolManager;
    use crate::state::worker_registry::WorkerRegistry;

    pub(super) fn test_config(bundles_dir: &str, models_dir: &str) -> Config {
        Config {
            host: "127.0.0.1".to_string(),
            port: 0,
            worker_urls: Vec::new(),
            use_kubernetes: false,
            k8s_namespace: "default".to_string(),
            k8s_service: "sie-worker".to_string(),
            k8s_port: 8080,
            health_mode: "ws".to_string(),
            nats_url: String::new(),
            nats_user: String::new(),
            nats_password: String::new(),
            nats_config_trusted_producers: vec!["sie-config".to_string()],
            // Auth disabled so requests reach the router and exercise the
            // route table itself — the flat 404 must come from the
            // unmatched-route fallback, not from an auth 401/403.
            auth_mode: "none".to_string(),
            auth_tokens: Vec::new(),
            admin_token: String::new(),
            auth_exempt_operational: false,
            log_level: "info".to_string(),
            json_logs: false,
            enable_pools: false,
            hot_reload: false,
            watch_polling: false,
            multi_router: false,
            request_timeout: 30.0,
            max_item_text_bytes: 2 * 1024 * 1024,
            max_stream_pending: 50_000,
            max_lane_in_flight_items:
                crate::queue::lane_admission::DEFAULT_MAX_LANE_IN_FLIGHT_ITEMS,
            lane_backpressure_enforce: false,
            stream_max_age_s: 1_800,
            stream_storage: crate::config::StreamStorage::Memory,
            stream_num_replicas: 1,
            configured_gpus: Vec::new(),
            gpu_profile_map: HashMap::new(),
            configured_physical_lanes: Default::default(),
            static_queue_pools: Vec::new(),
            model_aliases: HashMap::new(),
            published_model_aliases: Default::default(),
            retired_models: HashMap::new(),
            bundles_dir: bundles_dir.to_string(),
            models_dir: models_dir.to_string(),
            payload_store_url: String::new(),
            config_service_url: None,
            config_service_token: None,
            config_modal_proxy_token: None,
            public_base_url: None,
        }
    }

    // Returned tempdirs must outlive the router so they drop after the test.
    fn build_router() -> (Router, tempfile::TempDir, tempfile::TempDir) {
        build_router_with(|_| {})
    }

    pub(super) fn build_router_with(
        configure: impl FnOnce(&mut Config),
    ) -> (Router, tempfile::TempDir, tempfile::TempDir) {
        let bundles_dir = tempfile::TempDir::new().unwrap();
        let models_dir = tempfile::TempDir::new().unwrap();
        let mut config = test_config(
            bundles_dir.path().to_str().unwrap(),
            models_dir.path().to_str().unwrap(),
        );
        configure(&mut config);
        let config = Arc::new(config);
        let state = Arc::new(AppState {
            registry: Arc::new(WorkerRegistry::new(Duration::from_secs(30), None)),
            config: Arc::clone(&config),
            model_registry: Arc::new(ModelRegistry::new(
                bundles_dir.path(),
                models_dir.path(),
                false,
            )),
            pool_manager: Arc::new(PoolManager::new(Vec::new())),
            work_publisher: None,
            lane_backlog_source: None,
            demand_tracker: Arc::new(DemandTracker::new(Default::default())),
            config_epoch: crate::state::config_epoch::ConfigEpoch::new(),
            model_access_policy: None,
        });
        let router = create_router(Arc::clone(&state), config);
        (router, bundles_dir, models_dir)
    }

    /// Send `method uri` (with `body` and optional `bearer`) through the real
    /// router and return status, headers and the parsed JSON body.
    /// `app` is cloned per call so one test can probe several routes.
    async fn send(
        app: &Router,
        method: &str,
        uri: &str,
        body: Body,
        bearer: Option<&str>,
    ) -> (StatusCode, HeaderMap, serde_json::Value) {
        let mut request = Request::builder().method(method).uri(uri);
        if let Some(token) = bearer {
            request = request.header("authorization", format!("Bearer {token}"));
        }
        let response = app
            .clone()
            .oneshot(request.body(body).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let headers = response.headers().clone();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body = serde_json::from_slice(&bytes).unwrap_or_else(|_| {
            panic!(
                "{method} {uri} must answer JSON, got {:?}",
                String::from_utf8_lossy(&bytes)
            )
        });
        (status, headers, body)
    }

    /// Assert the unregistered-route contract: `404` with the native JSON
    /// body naming the method and the path (never the query string).
    async fn assert_json_404(app: &Router, method: &str, uri: &str, body: Body) {
        let (status, headers, body) = send(app, method, uri, body, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{method} {uri}");
        assert_eq!(
            headers["content-type"], "application/json",
            "{method} {uri}"
        );
        let path = uri.split('?').next().unwrap();
        assert_eq!(
            body,
            serde_json::json!({"detail": {
                "code": "NOT_FOUND",
                "message": format!("No route matches {method} {path}."),
            }}),
            "{method} {uri}"
        );
    }

    #[tokio::test]
    async fn test_unknown_native_path_answers_json_404() {
        let (app, _bundles_dir, _models_dir) = build_router();
        assert_json_404(&app, "GET", "/v1/nope", Body::empty()).await;
        assert_json_404(&app, "POST", "/v1/encodes/BAAI/bge-m3", Body::empty()).await;
    }

    #[tokio::test]
    async fn test_unknown_openai_path_answers_the_openai_envelope() {
        let (app, _bundles_dir, _models_dir) = build_router();
        let (status, headers, body) =
            send(&app, "POST", "/v1/chat/completions/x", Body::empty(), None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(headers["content-type"], "application/json");
        assert_eq!(
            body,
            serde_json::json!({"error": {
                "message": "No route matches POST /v1/chat/completions/x.",
                "type": "invalid_request_error",
                "param": null,
                "code": "NOT_FOUND",
            }})
        );
    }

    #[tokio::test]
    async fn test_wrong_method_on_native_path_answers_json_405_and_keeps_allow() {
        let (app, _bundles_dir, _models_dir) = build_router();
        let (status, headers, body) =
            send(&app, "GET", "/v1/encode/BAAI/bge-m3", Body::empty(), None).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(headers["allow"], "POST");
        assert_eq!(headers["content-type"], "application/json");
        assert_eq!(
            body,
            serde_json::json!({"detail": {
                "code": "METHOD_NOT_ALLOWED",
                "message": "Method GET is not allowed on /v1/encode/BAAI/bge-m3. Allowed methods: POST.",
            }})
        );

        // A path with two registered methods lists both, in `Allow` order.
        let (status, headers, body) =
            send(&app, "PUT", "/v1/pools/bench", Body::empty(), None).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        let allow = headers["allow"].to_str().unwrap().to_string();
        let listed = allow.split(',').collect::<Vec<_>>().join(", ");
        assert_eq!(
            body["detail"]["message"],
            format!("Method PUT is not allowed on /v1/pools/bench. Allowed methods: {listed}.")
        );
        for method in ["GET", "HEAD", "DELETE"] {
            assert!(allow.contains(method), "{allow}");
        }
    }

    #[tokio::test]
    async fn test_wrong_method_on_openai_path_answers_the_openai_envelope() {
        let (app, _bundles_dir, _models_dir) = build_router();
        let (status, headers, body) =
            send(&app, "GET", "/v1/embeddings", Body::empty(), None).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(headers["allow"], "POST");
        assert_eq!(headers["content-type"], "application/json");
        assert_eq!(
            body,
            serde_json::json!({"error": {
                "message": "Method GET is not allowed on /v1/embeddings. Allowed methods: POST.",
                "type": "invalid_request_error",
                "param": null,
                "code": "METHOD_NOT_ALLOWED",
            }})
        );

        // CONNECT too: the message still lists the allowed methods.
        let (status, headers, body) =
            send(&app, "CONNECT", "/v1/embeddings", Body::empty(), None).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(headers["allow"], "POST");
        assert_eq!(
            body["error"]["message"],
            "Method CONNECT is not allowed on /v1/embeddings. Allowed methods: POST."
        );
    }

    #[tokio::test]
    async fn test_wrong_method_never_runs_a_handler() {
        // The `Allow` probe re-routes the request; a pool must not be deleted
        // or created by it. POST on a GET/DELETE path leaves the pool list as
        // it was.
        let (app, _bundles_dir, _models_dir) = build_router();
        let (before, _) = list_pools(&app).await;
        let (status, _, _) = send(&app, "POST", "/v1/pools/default", Body::empty(), None).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        let (after, _) = list_pools(&app).await;
        assert_eq!(before, after);
    }

    async fn list_pools(app: &Router) -> (serde_json::Value, StatusCode) {
        let (status, _, body) = send(app, "GET", "/v1/pools", Body::empty(), None).await;
        (body, status)
    }

    #[tokio::test]
    async fn test_auth_still_answers_before_the_fallbacks() {
        let (app, _bundles_dir, _models_dir) = build_router_with(|config| {
            config.auth_mode = "token".to_string();
            config.auth_tokens = vec!["secret".to_string()];
        });
        // Unauthenticated: an unknown path and a wrong method both stay 401,
        // with the auth refusal as the whole body.
        for (method, uri, body_key) in [
            ("GET", "/v1/nope", "detail"),
            ("GET", "/v1/embeddings", "error"),
        ] {
            let (status, _, body) = send(&app, method, uri, Body::empty(), None).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {uri}");
            assert_eq!(body[body_key]["code"], "UNAUTHORIZED", "{method} {uri}");
            assert_eq!(
                body[body_key]["message"], "Missing Authorization or x-api-key header",
                "{method} {uri}"
            );
        }
        // Authenticated: the JSON 404 and 405.
        let (status, _, body) = send(&app, "GET", "/v1/nope", Body::empty(), Some("secret")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body["detail"]["code"], "NOT_FOUND");
        let (status, headers, body) =
            send(&app, "GET", "/v1/embeddings", Body::empty(), Some("secret")).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(headers["allow"], "POST");
        assert_eq!(body["error"]["code"], "METHOD_NOT_ALLOWED");
        // An auth-exempt probe path answers a wrong method without a token,
        // as before; the body repeats only what `Allow` already says.
        let (status, headers, body) = send(&app, "POST", "/healthz", Body::empty(), None).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(headers["allow"], "GET,HEAD");
        assert_eq!(
            body["detail"]["message"],
            "Method POST is not allowed on /healthz. Allowed methods: GET, HEAD."
        );
    }

    async fn post_pool(app: &Router, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/pools")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn test_create_pool_refuses_the_default_pool_name() {
        let (app, _bundles_dir, _models_dir) = build_router();
        for name in ["default", "DEFAULT"] {
            let (status, body) =
                post_pool(&app, serde_json::json!({"name": name, "gpus": {"l4": 0}})).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{name}");
            assert_eq!(body["detail"]["code"], "POOL_OPERATION_FORBIDDEN");
        }
    }

    #[tokio::test]
    async fn test_create_pool_rejects_limits_through_the_router() {
        let (app, _bundles_dir, _models_dir) = build_router();
        for body in [
            serde_json::json!({"name": "bench", "gpus": {"l4": 1}, "minimum_worker_count": 99}),
            serde_json::json!({"name": "bench", "gpus": {"l4": 1}, "ttl_seconds": 86_400}),
            serde_json::json!({"name": "bench", "gpus": {"l4": 6}}),
        ] {
            let (status, detail) = post_pool(&app, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(detail["detail"]["code"], "INVALID_REQUEST");
        }
        let (status, _) = post_pool(
            &app,
            serde_json::json!({"name": "bench", "gpus": {"l4": 1}}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
    }

    #[tokio::test]
    async fn test_files_routes_return_json_404() {
        let (app, _bundles_dir, _models_dir) = build_router();
        // list, retrieve, download-content, delete — none are backed here.
        assert_json_404(&app, "GET", "/v1/files", Body::empty()).await;
        assert_json_404(&app, "GET", "/v1/files/file-nonexistent", Body::empty()).await;
        assert_json_404(
            &app,
            "GET",
            "/v1/files/file-nonexistent/content",
            Body::empty(),
        )
        .await;
        assert_json_404(&app, "DELETE", "/v1/files/file-nonexistent", Body::empty()).await;
    }

    #[tokio::test]
    async fn test_batches_routes_return_json_404() {
        let (app, _bundles_dir, _models_dir) = build_router();
        // list + retrieve — the batch store is not fronted by the gateway.
        assert_json_404(&app, "GET", "/v1/batches", Body::empty()).await;
        assert_json_404(&app, "GET", "/v1/batches/batch-nonexistent", Body::empty()).await;
    }

    #[tokio::test]
    async fn test_batch_cancel_route_returns_json_404() {
        let (app, _bundles_dir, _models_dir) = build_router();
        // POST /v1/batches/{id}/cancel — the OpenAI-parity cancel verb.
        assert_json_404(
            &app,
            "POST",
            "/v1/batches/batch-nonexistent/cancel",
            Body::empty(),
        )
        .await;
    }

    #[tokio::test]
    async fn test_file_upload_route_returns_json_404() {
        let (app, _bundles_dir, _models_dir) = build_router();
        // POST /v1/files — the upload verb. A well-formed body still gets a
        // 404 because the route is unregistered (rejected before any
        // handler / body parsing runs).
        assert_json_404(
            &app,
            "POST",
            "/v1/files?purpose=batch",
            Body::from("{\"purpose\":\"batch\"}"),
        )
        .await;
    }
}

#[cfg(test)]
mod app_state_new_tests {
    use std::sync::Arc;
    use std::time::Duration;

    use super::route_fallback_tests::test_config;
    use super::AppState;
    use crate::state::demand_tracker::DemandTracker;
    use crate::state::model_registry::ModelRegistry;
    use crate::state::pool_manager::PoolManager;
    use crate::state::worker_registry::WorkerRegistry;

    #[test]
    fn new_keeps_the_given_state_and_leaves_the_extensions_unset() {
        let bundles_dir = tempfile::TempDir::new().unwrap();
        let models_dir = tempfile::TempDir::new().unwrap();
        let registry = Arc::new(WorkerRegistry::new(Duration::from_secs(30), None));
        let config = Arc::new(test_config(
            bundles_dir.path().to_str().unwrap(),
            models_dir.path().to_str().unwrap(),
        ));
        let model_registry = Arc::new(ModelRegistry::new(
            bundles_dir.path(),
            models_dir.path(),
            false,
        ));
        let pool_manager = Arc::new(PoolManager::new(Vec::new()));
        let demand_tracker = Arc::new(DemandTracker::new(Default::default()));

        let state = AppState::new(
            Arc::clone(&registry),
            Arc::clone(&config),
            Arc::clone(&model_registry),
            Arc::clone(&pool_manager),
            Arc::clone(&demand_tracker),
        );

        assert!(Arc::ptr_eq(&state.registry, &registry));
        assert!(Arc::ptr_eq(&state.config, &config));
        assert!(Arc::ptr_eq(&state.model_registry, &model_registry));
        assert!(Arc::ptr_eq(&state.pool_manager, &pool_manager));
        assert!(Arc::ptr_eq(&state.demand_tracker, &demand_tracker));
        assert!(state.work_publisher.is_none());
        assert!(state.lane_backlog_source.is_none());
        assert!(state.model_access_policy.is_none());
        assert_eq!(state.config_epoch.get(), 0);
        assert!(!state.config_epoch.is_bootstrapped());
    }
}

#[cfg(test)]
mod openai_error_envelope_tests {
    use axum::body::{to_bytes, Body};
    use axum::http::{Method, Request, StatusCode};
    use axum::Router;
    use serde_json::{json, Value};
    use tower::ServiceExt;

    use super::route_fallback_tests::build_router_with;

    async fn refuse(app: &Router, method: Method, uri: &str) -> (StatusCode, String, Value) {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let challenge = response
            .headers()
            .get("www-authenticate")
            .map(|value| value.to_str().unwrap().to_string())
            .unwrap_or_default();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, challenge, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn a_missing_token_on_an_openai_route_gets_the_openai_envelope() {
        let (app, _bundles_dir, _models_dir) = build_router_with(|config| {
            config.auth_mode = "token".to_string();
            config.auth_tokens = vec!["secret".to_string()];
        });
        for (method, uri) in [
            (Method::POST, "/v1/chat/completions"),
            (Method::POST, "/v1/completions"),
            (Method::POST, "/v1/responses"),
            (Method::POST, "/v1/embeddings"),
            (Method::GET, "/v1/models"),
            (Method::GET, "/v1/models/BAAI/bge-m3"),
            (Method::POST, "/v1/moderations"),
        ] {
            let (status, challenge, body) = refuse(&app, method, uri).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{uri}");
            assert_eq!(challenge, "Bearer", "{uri}");
            assert_eq!(
                body,
                json!({"error": {
                    "message": "Missing Authorization or x-api-key header",
                    "type": "authentication_error",
                    "param": null,
                    "code": "UNAUTHORIZED",
                }}),
                "{uri}"
            );
        }

        let (status, challenge, body) = refuse(&app, Method::POST, "/v1/encode/BAAI/bge-m3").await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(challenge, "Bearer");
        assert_eq!(
            body,
            json!({"detail": {
                "code": "UNAUTHORIZED",
                "message": "Missing Authorization or x-api-key header",
            }})
        );

        let (status, _, body) = refuse(&app, Method::POST, "/v1/messages").await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "authentication_error");
    }

    #[tokio::test]
    async fn a_misconfigured_gateway_refuses_openai_routes_in_the_openai_envelope() {
        let (app, _bundles_dir, _models_dir) = build_router_with(|config| {
            config.auth_mode = "tokens".to_string();
        });
        let (status, _, body) = refuse(&app, Method::POST, "/v1/chat/completions").await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["error"]["type"], "server_error");
        assert_eq!(body["error"]["code"], "GATEWAY_AUTH_MISCONFIGURED");
        let (status, _, body) = refuse(&app, Method::POST, "/v1/score/m").await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["detail"]["code"], "GATEWAY_AUTH_MISCONFIGURED");
    }
}

#[cfg(test)]
mod request_id_on_error_tests {
    //! Every error answer from the route stack carries `X-SIE-Request-Id`,
    //! including refusals that never reach a worker: auth, unknown routes,
    //! wrong methods and requests refused before they are queued.

    use std::collections::HashSet;

    use axum::body::{to_bytes, Body};
    use axum::http::{HeaderMap, Method, Request, StatusCode};
    use axum::Router;
    use serde_json::Value;
    use tower::ServiceExt;

    use super::route_fallback_tests::build_router_with;

    async fn send(
        app: &Router,
        method: Method,
        uri: &str,
        body: &str,
    ) -> (StatusCode, HeaderMap, Value) {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let headers = response.headers().clone();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (
            status,
            headers,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    fn request_id(headers: &HeaderMap, label: &str) -> String {
        let id = headers
            .get("x-sie-request-id")
            .unwrap_or_else(|| panic!("{label}: error answer has no x-sie-request-id"))
            .to_str()
            .unwrap()
            .to_string();
        assert!(uuid::Uuid::parse_str(&id).is_ok(), "{label}: {id:?}");
        id
    }

    #[tokio::test]
    async fn auth_refusals_carry_a_request_id_on_every_route_family() {
        let (app, _bundles_dir, _models_dir) = build_router_with(|config| {
            config.auth_mode = "token".to_string();
            config.auth_tokens = vec!["secret".to_string()];
        });
        let mut seen = HashSet::new();
        for uri in ["/v1/encode/BAAI/bge-m3", "/v1/embeddings", "/v1/messages"] {
            let (status, headers, body) = send(&app, Method::POST, uri, "{}").await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{uri}");
            let id = request_id(&headers, uri);
            assert!(seen.insert(id.clone()), "{uri}: ids must be unique");
            if uri == "/v1/messages" {
                assert_eq!(body["request_id"], id.as_str());
                assert_eq!(headers["request-id"], id.as_str());
            }
        }
    }

    #[tokio::test]
    async fn refusals_before_dispatch_carry_a_request_id() {
        // No worker and no model are configured, so every request below is
        // refused by the gateway itself.
        let (app, _bundles_dir, _models_dir) = build_router_with(|_| {});
        let cases = [
            (Method::GET, "/v1/nope", ""),
            (Method::GET, "/v1/embeddings", ""),
            (
                Method::POST,
                "/v1/encode/BAAI/bge-m3",
                r#"{"items":[{"text":"hello"}]}"#,
            ),
            (Method::POST, "/v1/encode/BAAI/bge-m3", "{}"),
            (
                Method::POST,
                "/v1/embeddings",
                r#"{"model":"BAAI/bge-m3","input":"hello"}"#,
            ),
            (Method::POST, "/v1/embeddings", "{"),
            (Method::POST, "/v1/chat/completions", "{}"),
            (Method::POST, "/v1/messages", "{}"),
        ];
        let mut seen = HashSet::new();
        for (method, uri, body) in cases {
            let label = format!("{method} {uri} {body}");
            let (status, headers, _) = send(&app, method, uri, body).await;
            assert!(
                status.is_client_error() || status.is_server_error(),
                "{label}: {status}"
            );
            assert!(
                seen.insert(request_id(&headers, &label)),
                "{label}: ids must be unique"
            );
        }
    }

    #[tokio::test]
    async fn successful_answers_are_unchanged() {
        let (app, _bundles_dir, _models_dir) = build_router_with(|_| {});
        for uri in ["/healthz", "/v1/pools"] {
            let (status, headers, _) = send(&app, Method::GET, uri, "").await;
            assert_eq!(status, StatusCode::OK, "{uri}");
            assert!(headers.get("x-sie-request-id").is_none(), "{uri}");
        }
    }
}
