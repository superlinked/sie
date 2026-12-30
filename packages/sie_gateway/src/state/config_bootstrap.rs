//! Bootstrap the in-memory `ModelRegistry` from the `sie-config` control plane.
//!
//! At startup, after any optional filesystem seed in `SIE_BUNDLES_DIR` /
//! `SIE_MODELS_DIR` has been loaded, the gateway asks `sie-config` for the
//! authoritative state in two phases:
//!
//! 1. `GET /v1/configs/bundles` (+ per-bundle `GET /v1/configs/bundles/{id}`)
//!    — fetches the bundle/adapter surface. Historically the gateway image
//!    baked these bundles in, which drifted from `sie-config`'s view and made
//!    every published model fail validation with `Adapter(s) not in any
//!    known bundle`. Pulling them over HTTP makes `sie-config` the single
//!    source of truth.
//! 2. `GET /v1/configs/export` (admin-auth) — fetches every persisted model
//!    config. Both halves are then installed as ONE snapshot via
//!    `ModelRegistry::replace_authoritative_surface_if_current`, which validates each
//!    model's adapters against the bundles it was exported with and replaces
//!    the served view, including removals.
//!
//! Live updates after bootstrap arrive via NATS deltas
//! (`sie.config.models.*`), which the `NatsManager` feeds into
//! `ModelRegistry::add_model_config` (append-only: a profile that already
//! exists with a different `CanonicalProfile` is rejected, so single-epoch
//! duplicate publishes are caught). The bootstrap and epoch-poller
//! catch-up paths here use `replace_model_configs_authoritative` instead,
//! which treats the export as the whole current model surface. This is
//! required so same-epoch filesystem-baseline drift cannot leave stale
//! models in the gateway after the new control-plane hash is stored.
//!
//! Failure handling:
//!
//! - The gateway does **not** block listener startup on a successful
//!   bootstrap. It binds immediately and serves whatever the filesystem seed
//!   produced.
//! - A background task retries `GET /v1/configs/export` with exponential
//!   backoff (capped) until it succeeds. Every successful fetch is applied
//!   into the shared `ModelRegistry` and stored as the current `ConfigEpoch`.
//! - While bootstrap has not yet succeeded, API-added models from
//!   `sie-config` are missing. When `SIE_CONFIG_SERVICE_URL` is set,
//!   `GET /readyz` returns **503** until the first complete snapshot is
//!   applied (`ConfigEpoch::is_bootstrapped`), so a replica that cannot read
//!   its catalog is kept out of rotation instead of serving a partial one.
//!   After that it returns **200** + plain text `ok` for the life of the
//!   process, even while `sie-config` is later unreachable, and regardless of
//!   worker health, so the first inference request can reach the gateway and
//!   trigger scale-from-zero via a surface-specific provisioning response.
//!   Later catch-up is visible via `GET /v1/configs/models/{id}/status`
//!   (`config_epoch` on that payload), the canonical
//!   `sie.gateway.config.applied_epoch` /
//!   `sie.gateway.config.bootstrap.degraded` telemetry, and gateway logs.
//! - `state::config_poller` runs in parallel, periodically reconciling
//!   against `GET /v1/configs/epoch` so any missed NATS deltas after the
//!   initial bootstrap are caught within one poll interval.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use percent_encoding::{utf8_percent_encode, AsciiSet, CONTROLS};
use serde::Deserialize;
use tracing::{info, warn};

// RFC 3986 `path` segment safe set: encode everything in `CONTROLS` plus the
// reserved characters that have meaning inside a URL. This is the same mask
// the `url` crate uses for its `PATH_SEGMENT` fragment.
const PATH_SEGMENT: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'"')
    .add(b'#')
    .add(b'<')
    .add(b'>')
    .add(b'?')
    .add(b'`')
    .add(b'{')
    .add(b'}')
    .add(b'/')
    .add(b'%');

use crate::config::ModalProxyToken;
use crate::observability::metrics::{self as telemetry, ConfigOperation, ConfigOutcome};
use crate::state::bundle_config_hashes_hash::BundleConfigHashesHash;
use crate::state::bundles_hash::BundlesHash;
use crate::state::config_epoch::ConfigEpoch;
use crate::state::model_registry::{AdapterSurfaces, AuthoritativeHashes, ModelRegistry};
use crate::types::bundle::{BundleInfo, DEFAULT_ENGINE, KNOWN_ENGINES};
use crate::types::model::ModelConfig;

const BOOTSTRAP_TIMEOUT: Duration = Duration::from_secs(10);
const BACKOFF_INITIAL: Duration = Duration::from_secs(1);
const BACKOFF_MAX: Duration = Duration::from_secs(60);

#[derive(Debug, Deserialize)]
struct ExportSnapshot {
    #[serde(default)]
    epoch: u64,
    #[serde(default)]
    bundle_config_hashes: HashMap<String, String>,
    #[serde(default)]
    bundle_pool_config_hashes: HashMap<String, HashMap<String, String>>,
    #[serde(default)]
    models: Vec<ExportedModel>,
    /// Model aliases (alias -> target spec). Absent from older control planes,
    /// which therefore distribute none.
    #[serde(default)]
    model_aliases: HashMap<String, String>,
}

/// `GET /v1/configs/epoch` carries independent drift signals:
///
/// - `epoch` — monotonic counter of model-config writes. Drives the
///   gateway's model-snapshot re-fetch path (existing behavior).
/// - `bundles_hash` — sha256 fingerprint over `sie-config`'s loaded bundle
///   set. Bundles are filesystem artifacts inside the `sie-config` image, so
///   their "version" is effectively redeploy-time and the model epoch
///   doesn't observe them. Without this signal a `sie-config` redeploy that
///   adds a bundle would not propagate to the gateway until either the
///   gateway pod restarts or a coincidental model write bumps the epoch.
/// - `bundle_config_hashes_hash` — sha256 fingerprint over the per-bundle
///   config hashes exported by `sie-config`. This catches filesystem-baseline
///   or no-store config drift where the model epoch stays unchanged but the
///   hashes workers advertise no longer match the stale gateway view.
///
/// Empty string is the documented "nothing to sync" sentinel and is what
/// `sie-config` returns when its registry is unavailable (degraded state).
#[derive(Debug, Deserialize)]
struct EpochResponse {
    #[serde(default)]
    epoch: u64,
    #[serde(default)]
    bundles_hash: String,
    #[serde(default)]
    bundle_config_hashes_hash: String,
    #[serde(default)]
    model_aliases_hash: String,
    #[serde(default)]
    adapter_surfaces_hash: String,
}

/// What `fetch_epoch` returns to the caller. Public so the poller can pass
/// the hash through to `BundlesHash::store_if_changed` without having to
/// re-deserialize.
#[derive(Debug, Clone)]
pub struct EpochSnapshot {
    pub epoch: u64,
    pub bundles_hash: String,
    pub bundle_config_hashes_hash: String,
    /// Fingerprint of `sie-config`'s model aliases; empty from a control
    /// plane that predates aliases or whose registry is unavailable.
    pub model_aliases_hash: String,
    /// Fingerprint of `sie-config`'s adapter surfaces manifest; empty from a
    /// control plane that predates it or has no manifest.
    pub adapter_surfaces_hash: String,
}

#[derive(Debug, Deserialize)]
struct ExportedModel {
    #[serde(default)]
    model_id: String,
    /// Raw YAML as stored by `sie-config`. Preferred source for replay because
    /// it preserves sie_id/name aliasing and any field ordering we might care
    /// about. We fall back to the structured `model_config` block if missing.
    #[serde(default)]
    raw_yaml: Option<String>,
    #[serde(default)]
    model_config: Option<serde_json::Value>,
    /// Question surfaces of the adapter classes this model's profiles name.
    /// Absent or `null` from a control plane that predates them or has no
    /// manifest: the compiled-in manifest then answers for this model.
    #[serde(default)]
    surfaces: Option<AdapterSurfaces>,
}

/// Shape of `GET /v1/configs/bundles`. Only `bundle_id` is consumed — the
/// other fields (`priority`, `adapter_count`, `source`) are summary metadata
/// for human consumers; the authoritative view comes from the per-bundle
/// `GET /v1/configs/bundles/{id}` YAML which carries the full adapter list.
#[derive(Debug, Deserialize)]
struct BundleListResponse {
    #[serde(default)]
    bundles: Vec<BundleListEntry>,
}

#[derive(Debug, Deserialize)]
struct BundleListEntry {
    #[serde(default)]
    bundle_id: String,
}

/// Shape of `GET /v1/configs/bundles/{id}` (YAML). Mirrors `sie-config`'s
/// `BundleInfo` serialization: `name`, `priority`, `adapters[]`. We
/// intentionally ignore the `source` field — it's purely informational.
#[derive(Debug, Deserialize)]
struct BundleSpec {
    name: String,
    #[serde(default = "BundleSpec::default_priority")]
    priority: i32,
    #[serde(default)]
    adapters: Vec<String>,
    #[serde(default = "BundleSpec::default_engine")]
    engine: String,
}

impl BundleSpec {
    fn default_priority() -> i32 {
        100
    }

    fn default_engine() -> String {
        DEFAULT_ENGINE.to_string()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum BootstrapError {
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("unexpected status {status} from {url}: {body}")]
    BadStatus {
        status: u16,
        url: String,
        body: String,
    },
    /// The snapshot was fetched but one or more model entries failed to
    /// parse or apply. `ConfigEpoch` was **not** advanced, so the poller will
    /// retry on the next tick.
    #[error("partial apply: {applied}/{total} models applied, {failed} failed (epoch {epoch} not advanced)")]
    PartialApply {
        epoch: u64,
        applied: usize,
        failed: usize,
        total: usize,
    },
    /// The bundle surface changed between the reads that make up one
    /// bootstrap, so the bundles and the model export may come from different
    /// `sie-config` generations. Nothing was installed; the next attempt
    /// re-reads both.
    #[error("torn read: bundles hash moved from {before} to {after} during bootstrap")]
    TornRead { before: String, after: String },
    /// The registry took over another change while the export was on its way,
    /// so the export may lack that change and was not installed.
    #[error("registry changed while the export was fetched")]
    Superseded,
}

pub(crate) fn telemetry_outcome(error: &BootstrapError) -> ConfigOutcome {
    match error {
        BootstrapError::PartialApply { .. } | BootstrapError::Superseded => {
            ConfigOutcome::PartialApply
        }
        BootstrapError::Http(_)
        | BootstrapError::BadStatus { .. }
        | BootstrapError::TornRead { .. } => ConfigOutcome::FetchError,
    }
}

pub struct BootstrapClient {
    base_url: String,
    token: Option<String>,
    /// Optional Modal platform proxy-auth token (#1740). When set, every
    /// request also carries `Modal-Key` / `Modal-Secret` so it clears the
    /// Modal edge before app code sees it. Absent on self-host / dev.
    modal_proxy_token: Option<ModalProxyToken>,
    managed_proxy_auth: bool,
    http: reqwest::Client,
}

fn managed_proxy_auth_enabled() -> bool {
    std::env::var("SIE_MODAL_PROXY_AUTH")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

fn canonical_modal_config_origin(raw: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(raw).ok()?;
    let host = parsed.host_str()?.to_ascii_lowercase();
    if parsed.scheme() != "https"
        || !host.ends_with(".modal.run")
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.port_or_known_default() != Some(443)
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || parsed.path() != "/"
    {
        return None;
    }
    Some(format!("https://{host}"))
}

fn validate_managed_config_origin(
    base_url: &str,
    allowed_origin: Option<&str>,
) -> Result<(), String> {
    let allowed = allowed_origin
        .and_then(canonical_modal_config_origin)
        .ok_or_else(|| "managed config proxy-auth origin is missing or untrusted".to_string())?;
    let actual = canonical_modal_config_origin(base_url)
        .ok_or_else(|| "managed config-service URL is untrusted".to_string())?;
    if actual != allowed {
        return Err(
            "managed config-service URL does not match its provisioned proxy-auth origin"
                .to_string(),
        );
    }
    Ok(())
}

fn build_config_http_client(managed_proxy_auth: bool) -> Result<reqwest::Client, String> {
    let mut builder = reqwest::Client::builder().timeout(BOOTSTRAP_TIMEOUT);
    if managed_proxy_auth {
        // reqwest strips Authorization on cross-origin redirects but not
        // custom Modal headers. Config endpoints never require redirects.
        builder = builder.redirect(reqwest::redirect::Policy::none());
    }
    builder
        .build()
        .map_err(|error| format!("build config HTTP client: {error}"))
}

/// Outcome of a single `BootstrapClient::bootstrap` call.
///
/// `epoch` is whatever `sie-config` reported in the snapshot envelope.
/// `applied` counts configs the registry accepted into the authoritative
/// replacement snapshot. The shared meaning is "this export entry is
/// reconciled against the current registry state", which is what the
/// epoch-advance gate needs.
/// `failed` counts configs that could not be parsed or whose apply
/// returned a registry-level error. `total` is the size of the incoming
/// `models` list. `bootstrap_once` refuses to advance `ConfigEpoch` when
/// `failed > 0`, so a partially-successful apply leaves the poller
/// eligible to retry on the next tick instead of wedging silently at a
/// misleading epoch.
#[derive(Debug, Clone)]
pub struct BootstrapOutcome {
    pub epoch: u64,
    /// sha256 fingerprint of `sie-config`'s bundle set as observed on
    /// `GET /v1/configs/epoch` **before** this bootstrap's `fetch_bundles`
    /// call. Recorded so `state::config_poller` knows what hash we're
    /// "caught up to". The pre-fetch ordering is load-bearing: if a bundle
    /// is added on `sie-config` between our epoch read and our bundle list
    /// read we'll install a newer bundle set than this hash reflects, and
    /// the next poll tick sees `remote != stored` and re-fetches. The
    /// inverse — storing a hash that's newer than the bundles we actually
    /// installed — would silently wedge the gateway on a stale registry.
    /// May be empty if `sie-config` reported no hash (registry-degraded
    /// state); an empty stored hash will always mismatch any real remote
    /// value and trigger a re-fetch on the next tick, which is the
    /// intended fail-safe.
    pub bundles_hash: String,
    /// sha256 fingerprint of the per-bundle config-hash map as observed on
    /// `GET /v1/configs/epoch` before this bootstrap. See `bundles_hash` for
    /// why storing the pre-fetch value is the conservative ordering.
    pub bundle_config_hashes_hash: String,
    pub applied: usize,
    pub failed: usize,
    pub total: usize,
}

impl BootstrapOutcome {
    /// True iff every model in the snapshot was parsed and applied (or
    /// was a no-op replay). A zero-model snapshot is considered clean.
    pub fn is_complete(&self) -> bool {
        self.failed == 0
    }
}

impl BootstrapClient {
    pub fn new(base_url: String, token: Option<String>) -> Result<Self, String> {
        let managed_proxy_auth = managed_proxy_auth_enabled();
        if managed_proxy_auth {
            validate_managed_config_origin(
                &base_url,
                std::env::var("SIE_CONFIG_PROXY_AUTH_ORIGIN")
                    .ok()
                    .as_deref(),
            )?;
        }
        let http = build_config_http_client(managed_proxy_auth)?;
        Ok(Self {
            base_url,
            token,
            modal_proxy_token: None,
            managed_proxy_auth,
            http,
        })
    }

    /// Attach an optional Modal platform proxy-auth token (#1740). Kept as a
    /// builder so `new`'s two-arg signature (and its many call sites) stays
    /// stable; the config client sets this from `Config::config_modal_proxy_token`.
    pub fn with_modal_proxy_token(mut self, token: Option<ModalProxyToken>) -> Self {
        // A token present outside the explicit managed posture is ignored. This
        // keeps arbitrary OSS config URLs working without turning them into a
        // destination for the Modal credential.
        self.modal_proxy_token = self.managed_proxy_auth.then_some(token).flatten();
        self
    }

    /// Apply both auth layers to a request builder: the sie-config bearer
    /// (`config_service_token`) and, when configured, the Modal platform
    /// proxy-auth headers (#1740). The two are independent — the bearer is
    /// checked by `sie_config`, the `Modal-Key` / `Modal-Secret` pair by the
    /// Modal edge — so both are sent when present.
    fn apply_auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let mut req = req;
        if let Some(token) = &self.token {
            req = req.bearer_auth(token);
        }
        if let Some(proxy) = &self.modal_proxy_token {
            req = req
                .header("Modal-Key", &proxy.key)
                .header("Modal-Secret", &proxy.secret);
        }
        req
    }

    /// Fetch the current epoch + drift fingerprints from `GET /v1/configs/epoch`.
    /// Used by `state::config_poller` for bounded-staleness detection
    /// without pulling a full snapshot every tick.
    pub async fn fetch_epoch(&self) -> Result<EpochSnapshot, BootstrapError> {
        let url = format!("{}/v1/configs/epoch", self.base_url.trim_end_matches('/'));
        let req = self.apply_auth(self.http.get(&url));
        let resp = req.send().await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(BootstrapError::BadStatus {
                status: status.as_u16(),
                url,
                body,
            });
        }
        let payload: EpochResponse = resp.json().await?;
        Ok(EpochSnapshot {
            epoch: payload.epoch,
            bundles_hash: payload.bundles_hash,
            bundle_config_hashes_hash: payload.bundle_config_hashes_hash,
            model_aliases_hash: payload.model_aliases_hash,
            adapter_surfaces_hash: payload.adapter_surfaces_hash,
        })
    }

    /// Fetch the bundle/adapter surface from `sie-config` via
    /// `GET /v1/configs/bundles` followed by per-bundle
    /// `GET /v1/configs/bundles/{id}`. Returns the parsed `BundleInfo` list
    /// ready for `ModelRegistry::replace_authoritative_surface_if_current`.
    ///
    /// We do two HTTP calls per bundle (one list + one YAML each) instead of
    /// extending `/v1/configs/export` because the existing list/get endpoints
    /// already emit the right shape and bundle counts are tiny (typically
    /// 3–5). Failure of any call (list or any per-bundle GET) bubbles up as
    /// `BootstrapError`; partial bundle installs would leave the registry in
    /// a worse state than the previous attempt's snapshot, so we treat bundle
    /// fetches as all-or-nothing.
    pub async fn fetch_bundles(&self) -> Result<Vec<BundleInfo>, BootstrapError> {
        let base = self.base_url.trim_end_matches('/');
        let list_url = format!("{}/v1/configs/bundles", base);
        let req = self.apply_auth(self.http.get(&list_url));
        let resp = req.send().await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(BootstrapError::BadStatus {
                status: status.as_u16(),
                url: list_url,
                body,
            });
        }
        let listing: BundleListResponse = resp.json().await?;

        let mut out = Vec::with_capacity(listing.bundles.len());
        for entry in listing.bundles {
            if entry.bundle_id.is_empty() {
                continue;
            }
            // `reqwest`'s `Client::get(&str)` does NOT percent-encode path
            // segments — it parses the full URL and leaves reserved
            // characters where they are. Today bundle IDs are filesystem
            // names (`default`, `sglang`, `florence2`) and would round-trip
            // fine, but a future namespaced ID could contain `/`, `:`, or
            // whitespace and silently reach a wrong endpoint. Encode the
            // segment explicitly so the invariant doesn't depend on the
            // naming convention.
            let encoded_id = utf8_percent_encode(&entry.bundle_id, PATH_SEGMENT).to_string();
            let yaml_url = format!("{}/v1/configs/bundles/{}", base, encoded_id);
            let req = self.apply_auth(self.http.get(&yaml_url));
            let resp = req.send().await?;
            let status = resp.status();
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                return Err(BootstrapError::BadStatus {
                    status: status.as_u16(),
                    url: yaml_url,
                    body,
                });
            }
            let yaml = resp.text().await?;
            let spec: BundleSpec =
                serde_saphyr::from_str(&yaml).map_err(|e| BootstrapError::BadStatus {
                    status: 200,
                    url: yaml_url.clone(),
                    body: format!("malformed bundle YAML: {}", e),
                })?;
            if !KNOWN_ENGINES.contains(&spec.engine.as_str()) {
                return Err(BootstrapError::BadStatus {
                    status: 200,
                    url: yaml_url,
                    body: format!(
                        "unknown bundle engine {:?}; allowed={:?}",
                        spec.engine, KNOWN_ENGINES
                    ),
                });
            }
            out.push(BundleInfo {
                name: spec.name,
                priority: spec.priority,
                adapters: spec.adapters,
                engine: spec.engine,
            });
        }

        info!(bundle_count = out.len(), "fetched bundles from sie-config");
        Ok(out)
    }

    /// Fetch bundles + the model snapshot and install both into `registry`
    /// as one matched snapshot, so every profile's `adapter_path` is
    /// validated against the bundle set it was exported with and neither half
    /// can land without the other.
    pub async fn bootstrap(
        &self,
        registry: &ModelRegistry,
    ) -> Result<BootstrapOutcome, BootstrapError> {
        let generation = registry.capture_generation();
        // Snapshot the bundles hash BEFORE fetching bundles. See the
        // `BootstrapOutcome::bundles_hash` doc comment for why the pre-fetch
        // ordering matters — storing a hash that's NEWER than the bundle
        // set we actually installed would let the poller believe it's
        // caught up on a stale registry.
        let pre_bootstrap = self.fetch_epoch().await?;
        let bundles = self.fetch_bundles().await?;

        let url = format!("{}/v1/configs/export", self.base_url.trim_end_matches('/'));
        let req = self.apply_auth(self.http.get(&url));

        let resp = req.send().await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(BootstrapError::BadStatus {
                status: status.as_u16(),
                url,
                body,
            });
        }

        let snapshot: ExportSnapshot = resp.json().await?;
        let total = snapshot.models.len();
        info!(
            epoch = snapshot.epoch,
            model_count = total,
            "received config export from sie-config"
        );

        let mut failed = 0usize;
        let mut configs = Vec::new();
        let mut adapter_surfaces = AdapterSurfaces::new();
        for model in snapshot.models {
            match parse_exported_model(&model) {
                Ok(Some(config)) => {
                    adapter_surfaces.extend(ModelRegistry::model_adapter_surfaces(
                        &config,
                        model.surfaces.as_ref(),
                    ));
                    configs.push(config);
                }
                Ok(None) => {
                    tracing::debug!(
                        model = %model.model_id,
                        "export entry has no config body; skipping",
                    );
                }
                Err(e) => {
                    warn!(
                        model = %model.model_id,
                        error = %e,
                        "failed to parse exported model config"
                    );
                    failed += 1;
                }
            }
        }

        // The bundles and the export are separate reads, and `sie-config`
        // serves them from different structures: the export from its locked
        // internal snapshot, the bundles from files that change on redeploy.
        // Re-read the epoch and refuse the pair if the bundle surface moved in
        // between, so the two halves installed together always belong to one
        // generation; the retry loop simply reads both again.
        let post_bootstrap = self.fetch_epoch().await?;
        let hash_published =
            !pre_bootstrap.bundles_hash.is_empty() && !post_bootstrap.bundles_hash.is_empty();
        if hash_published {
            if post_bootstrap.bundles_hash != pre_bootstrap.bundles_hash {
                return Err(BootstrapError::TornRead {
                    before: pre_bootstrap.bundles_hash,
                    after: post_bootstrap.bundles_hash,
                });
            }
        } else {
            // A control plane that publishes no bundle fingerprint cannot
            // vouch for the pair, and two empty hashes prove nothing. Read the
            // bundle surface again and compare the two reads directly.
            let before = bundle_fingerprint(&bundles);
            let after = bundle_fingerprint(&self.fetch_bundles().await?);
            if before != after {
                return Err(BootstrapError::TornRead { before, after });
            }
        }

        let mut applied = 0usize;
        if failed == 0 {
            match registry.replace_authoritative_surface_if_current(
                &generation,
                bundles,
                configs,
                AuthoritativeHashes {
                    bundle: snapshot.bundle_config_hashes,
                    pool: snapshot.bundle_pool_config_hashes,
                    adapter_surfaces: pre_bootstrap.adapter_surfaces_hash,
                },
                snapshot.model_aliases,
                adapter_surfaces,
            ) {
                Ok(count) => {
                    applied = count;
                }
                Err(e) => {
                    warn!(error = %e, "failed to install authoritative config export");
                    if registry
                        .with_current_generation(&generation, || ())
                        .is_none()
                    {
                        return Err(BootstrapError::Superseded);
                    }
                    failed += 1;
                }
            }
        }

        Ok(BootstrapOutcome {
            epoch: snapshot.epoch,
            bundles_hash: pre_bootstrap.bundles_hash,
            bundle_config_hashes_hash: pre_bootstrap.bundle_config_hashes_hash,
            applied,
            failed,
            total,
        })
    }
}

/// Order-independent identity of a bundle read, for comparing two reads of
/// the bundle surface when the control plane publishes no hash for it.
fn bundle_fingerprint(bundles: &[BundleInfo]) -> String {
    let mut lines: Vec<String> = bundles
        .iter()
        .map(|b| {
            let mut adapters = b.adapters.clone();
            adapters.sort();
            format!(
                "{}|{}|{}|{}",
                b.name,
                b.priority,
                b.engine,
                adapters.join(",")
            )
        })
        .collect();
    lines.sort();
    lines.join("\n")
}

fn parse_exported_model(model: &ExportedModel) -> Result<Option<ModelConfig>, String> {
    if let Some(yaml) = model.raw_yaml.as_deref() {
        let trimmed = yaml.trim();
        if !trimmed.is_empty() {
            return serde_saphyr::from_str::<ModelConfig>(trimmed)
                .map(Some)
                .map_err(|e| e.to_string());
        }
    }

    if let Some(value) = &model.model_config {
        if value.is_null() {
            return Ok(None);
        }
        return serde_json::from_value::<ModelConfig>(value.clone())
            .map(Some)
            .map_err(|e| e.to_string());
    }

    Ok(None)
}

/// Run one bootstrap attempt. Pure helper used by both the background
/// retry loop and the epoch poller's catch-up path. Exposed for tests
/// that want to drive a single attempt against a mock `sie-config`.
///
/// Epoch-advance policy: `ConfigEpoch::set_max` is called **only when
/// every model in the snapshot was parsed and applied cleanly**
/// (`outcome.failed == 0`). A partial-success result returns
/// `BootstrapError::PartialApply` and leaves the epoch untouched, so the
/// poller keeps detecting drift on the next tick instead of silently
/// settling at a misleading epoch with an incomplete registry.
pub async fn bootstrap_once(
    client: &BootstrapClient,
    registry: &ModelRegistry,
    config_epoch: &ConfigEpoch,
    bundles_hash: &BundlesHash,
    bundle_config_hashes_hash: &BundleConfigHashesHash,
) -> Result<BootstrapOutcome, BootstrapError> {
    let outcome = client.bootstrap(registry).await?;
    if !outcome.is_complete() {
        warn!(
            epoch = outcome.epoch,
            applied = outcome.applied,
            failed = outcome.failed,
            total = outcome.total,
            "bootstrap applied only partially; epoch NOT advanced (poller will retry)"
        );
        return Err(BootstrapError::PartialApply {
            epoch: outcome.epoch,
            applied: outcome.applied,
            failed: outcome.failed,
            total: outcome.total,
        });
    }
    let advanced = config_epoch.set_max(outcome.epoch);
    // Record the bundle fingerprint AFTER the bootstrap is known complete.
    // Same "partial apply → don't advance" philosophy as the epoch: if the
    // bundle install or model apply failed we must keep the stored hash
    // stale so the poller re-enters the re-fetch branch on the next tick.
    let bundles_hash_changed = bundles_hash.store(outcome.bundles_hash.clone());
    let bundle_config_hashes_hash_changed =
        bundle_config_hashes_hash.store(outcome.bundle_config_hashes_hash.clone());
    config_epoch.mark_bootstrapped();
    info!(
        epoch = outcome.epoch,
        applied = outcome.applied,
        total = outcome.total,
        epoch_advanced = advanced,
        bundles_hash_changed,
        bundle_config_hashes_hash_changed,
        "bootstrap from sie-config complete",
    );
    Ok(outcome)
}

/// After this many failed attempts (or this much wall-clock elapsed,
/// whichever comes first) the retry loop raises its log level from
/// `warn!` to `error!` and flips the canonical
/// `sie.gateway.config.bootstrap.degraded` gauge to 1. This is the SRE-visible
/// signal that the gateway has been
/// serving filesystem-seed traffic for long enough that it's probably
/// diverged from the control plane. The loop keeps retrying — we never
/// give up — but a paging alert on `degraded == 1` is the right escape
/// hatch for a misconfigured `SIE_CONFIG_SERVICE_URL` or a prolonged
/// `sie-config` outage.
const DEGRADED_AFTER_ATTEMPTS: u32 = 10;
const DEGRADED_AFTER: std::time::Duration = std::time::Duration::from_secs(5 * 60);

/// Spawn a background task that retries `GET /v1/configs/export` with
/// exponential backoff until it succeeds. Returns immediately so `main` can
/// proceed to bind the HTTP listener — the gateway serves filesystem-seed
/// traffic while the task catches up.
///
/// Behavior:
///
/// - No-op (logs at info) when `base_url` is unset. Single-process tests and
///   demos don't need to stand up `sie-config`.
/// - On each failure, records the bounded outcome in
///   `sie.gateway.config.operations{operation="bootstrap", outcome=...}`,
///   logs a warning, and sleeps `backoff`, doubled up to `BACKOFF_MAX`.
/// - After `DEGRADED_AFTER_ATTEMPTS` attempts or `DEGRADED_AFTER` of
///   failed retries (whichever happens first), sets
///   `sie.gateway.config.bootstrap.degraded` to 1 and escalates logs to
///   `error!`. Emitted at most once per "cycle" — flapping is fine, a
///   sustained 1-minute+ burst of these is the paging signal.
/// - After the first success, the task clears the degraded gauge and
///   exits. Further staleness detection is handled by
///   `state::config_poller`.
pub fn spawn_bootstrap_retry(
    base_url: Option<&str>,
    token: Option<&str>,
    modal_proxy_token: Option<&ModalProxyToken>,
    registry: Arc<ModelRegistry>,
    config_epoch: ConfigEpoch,
    bundles_hash: BundlesHash,
    bundle_config_hashes_hash: BundleConfigHashesHash,
) -> tokio::task::JoinHandle<()> {
    let base_url = base_url.map(str::to_string);
    let token = token.map(str::to_string);
    let modal_proxy_token = modal_proxy_token.cloned();
    tokio::spawn(async move {
        telemetry::set_config_bootstrap_degraded(false);
        let Some(base) = base_url else {
            info!("SIE_CONFIG_SERVICE_URL not set; skipping config bootstrap");
            return;
        };
        let client = match BootstrapClient::new(base, token)
            .map(|c| c.with_modal_proxy_token(modal_proxy_token))
        {
            Ok(c) => c,
            Err(e) => {
                telemetry::record_config_operation(
                    ConfigOperation::Bootstrap,
                    ConfigOutcome::ClientError,
                );
                telemetry::set_config_bootstrap_degraded(true);
                warn!(error = %e, "failed to build bootstrap HTTP client; giving up");
                return;
            }
        };
        let mut backoff = BACKOFF_INITIAL;
        let mut attempts: u32 = 0;
        let started = std::time::Instant::now();
        let mut degraded = false;
        loop {
            match bootstrap_once(
                &client,
                registry.as_ref(),
                &config_epoch,
                &bundles_hash,
                &bundle_config_hashes_hash,
            )
            .await
            {
                Ok(_) => {
                    telemetry::record_config_operation(
                        ConfigOperation::Bootstrap,
                        ConfigOutcome::Success,
                    );
                    telemetry::set_config_bootstrap_degraded(false);
                    if degraded {
                        info!(
                            attempts,
                            elapsed_secs = started.elapsed().as_secs(),
                            "bootstrap recovered after sustained failure; clearing degraded state"
                        );
                    }
                    return;
                }
                Err(e) => {
                    let outcome = telemetry_outcome(&e);
                    telemetry::record_config_operation(ConfigOperation::Bootstrap, outcome);
                    attempts = attempts.saturating_add(1);
                    let elapsed = started.elapsed();
                    let should_degrade = !degraded
                        && (attempts >= DEGRADED_AFTER_ATTEMPTS || elapsed >= DEGRADED_AFTER);
                    if should_degrade {
                        degraded = true;
                        telemetry::set_config_bootstrap_degraded(true);
                        tracing::error!(
                            error = %e,
                            attempts,
                            elapsed_secs = elapsed.as_secs(),
                            retry_in_secs = backoff.as_secs(),
                            "bootstrap from sie-config DEGRADED: sustained failures, gateway is serving filesystem-seed only"
                        );
                    } else {
                        warn!(
                            error = %e,
                            attempts,
                            retry_in_secs = backoff.as_secs(),
                            "bootstrap from sie-config failed; serving filesystem seed only and retrying"
                        );
                    }
                    tokio::time::sleep(backoff).await;
                    backoff = std::cmp::min(backoff * 2, BACKOFF_MAX);
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use tempfile::TempDir;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn bootstrap_errors_map_to_bounded_telemetry_outcomes() {
        assert_eq!(
            telemetry_outcome(&BootstrapError::PartialApply {
                epoch: 1,
                applied: 1,
                failed: 1,
                total: 2,
            }),
            ConfigOutcome::PartialApply
        );
        assert_eq!(
            telemetry_outcome(&BootstrapError::BadStatus {
                status: 503,
                url: "http://config.invalid/export".to_string(),
                body: "unavailable".to_string(),
            }),
            ConfigOutcome::FetchError
        );
    }

    /// Build a registry against empty filesystem dirs and pre-install the
    /// `default` bundle directly via `install_bundles` — the same path
    /// `BootstrapClient::bootstrap` would take in production after fetching
    /// `/v1/configs/bundles`. Returning the `TempDir` keeps the empty seed
    /// dirs alive for the registry's lifetime, which keeps the path-existence
    /// branches in `ModelRegistry::reload` exercising the "dir exists, no
    /// files" code path rather than the "dir missing" one. Both branches are
    /// tolerated, but the existing tests were written against the former.
    fn make_registry() -> (Arc<ModelRegistry>, TempDir) {
        let temp = TempDir::new().unwrap();
        let bundles = temp.path().join("bundles");
        let models = temp.path().join("models");
        std::fs::create_dir_all(&bundles).unwrap();
        std::fs::create_dir_all(&models).unwrap();
        let registry = Arc::new(ModelRegistry::new(&bundles, &models, true));
        registry.install_bundles(vec![BundleInfo {
            name: "default".to_string(),
            priority: 10,
            adapters: vec!["sie_server.adapters.sentence_transformer".to_string()],
            engine: DEFAULT_ENGINE.to_string(),
        }]);
        (registry, temp)
    }

    fn model_config(name: &str) -> ModelConfig {
        ModelConfig {
            name: name.to_string(),
            hf_revision: None,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool: None,
            profiles: HashMap::from([(
                "default".to_string(),
                crate::types::model::ProfileConfig {
                    kv_budget_tokens: None,
                    max_output_tokens: None,
                    grammar_profile: None,
                    chat_template_kwargs: None,
                    reasoning_effort: None,
                    adapter_path: Some(
                        "sie_server.adapters.sentence_transformer:Adapter".to_string(),
                    ),
                    max_batch_tokens: None,
                    compute_precision: None,
                    adapter_options: None,
                    extends: None,
                },
            )]),
            inputs: None,
            max_sequence_length: None,
            tasks: None,
        }
    }

    /// Mount minimal `/v1/configs/bundles*` endpoints on `server` returning a
    /// single `default` bundle that covers
    /// `sie_server.adapters.sentence_transformer`. Tests that exercise the
    /// existing `bootstrap()` flow rely on the bundle fetch succeeding before
    /// the model-apply loop runs; this helper keeps each test's body focused
    /// on its model-shape assertions.
    async fn mount_default_bundles(server: &MockServer) {
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "bundles": [{
                    "bundle_id": "default",
                    "priority": 10,
                    "adapter_count": 1,
                    "source": "filesystem",
                }],
            })))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/default"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
            ))
            .mount(server)
            .await;
    }

    /// Mount a canned `/v1/configs/epoch` response for tests that go
    /// through `BootstrapClient::bootstrap` — that method calls
    /// `fetch_epoch` before fetching bundles so it can record the current
    /// bundle hash into `BootstrapOutcome`. Tests that don't set up this
    /// mock would otherwise get a 404 and their bootstrap call would fail
    /// with a `BadStatus` error long before the model-apply path runs.
    async fn mount_default_epoch(server: &MockServer, epoch: u64, bundles_hash: &str) {
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": epoch,
                "bundles_hash": bundles_hash,
                "bundle_config_hashes_hash": "bundle_config_hashes_hash",
            })))
            .mount(server)
            .await;
    }

    const CLASSIFIER_V1: &str = "sie_id: acme/classifier-v1\nhf_id: acme/classifier-v1\ntasks:\n  encode:\n    dense:\n      dim: 2\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter\n    max_batch_tokens: 4096\n";
    const CLASSIFIER_V2: &str = "sie_id: acme/classifier-v2\nhf_id: acme/classifier-v2\ntasks:\n  encode:\n    dense:\n      dim: 2\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.bert_flash:BertFlashAdapter\n    max_batch_tokens: 4096\n";

    /// Serve a control plane whose export holds both classifier versions and
    /// points the alias `acme/classifier` at `target`.
    async fn mount_versioned_control_plane(server: &MockServer, target: &str) {
        mount_control_plane(
            server,
            "sie_server.adapters.bert_flash",
            &[
                ("acme/classifier-v1", CLASSIFIER_V1),
                ("acme/classifier-v2", CLASSIFIER_V2),
            ],
            target,
            shipped_stamps(),
        )
        .await;
    }

    /// What a control plane says about adapter surfaces: the manifest hash on
    /// `/v1/configs/epoch` and the `surfaces` of every export row. `None` is a
    /// `sie-config` that predates them.
    type Stamps = Option<(&'static str, serde_json::Value)>;

    /// The shipped manifest's entries on every row. `sie-config` stamps only
    /// the classes a model names, which selects the same answer for it.
    fn shipped_stamps() -> Stamps {
        let manifest: serde_json::Value =
            serde_json::from_str(crate::handlers::test_support::ADAPTER_SURFACES).unwrap();
        Some(("shipped", manifest["adapters"].clone()))
    }

    /// Serve a control plane whose default bundle holds `adapter`, whose export
    /// holds `models`, whose alias `acme/classifier` has the target `target`,
    /// and which publishes `stamps`.
    async fn mount_control_plane(
        server: &MockServer,
        adapter: &str,
        models: &[(&str, &str)],
        target: &str,
        stamps: Stamps,
    ) {
        server.reset().await;
        let mut epoch = serde_json::json!({"epoch": 0});
        if let Some((hash, _)) = &stamps {
            epoch["adapter_surfaces_hash"] = serde_json::json!(hash);
        }
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(epoch))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "bundles": [{"bundle_id": "default"}, {"bundle_id": "remote"}],
            })))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/default"))
            .respond_with(ResponseTemplate::new(200).set_body_string(format!(
                "name: default\npriority: 10\nadapters:\n  - {adapter}\n"
            )))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/remote"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "name: remote\npriority: 1\nadapters:\n  - sie_server.adapters.remote.sie\n",
            ))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "snapshot_version": 1,
                "epoch": 0,
                "models": models
                    .iter()
                    .map(|(id, yaml)| {
                        let mut row = serde_json::json!({"model_id": id, "raw_yaml": yaml});
                        if let Some((_, surfaces)) = &stamps {
                            row["surfaces"] = surfaces.clone();
                        }
                        row
                    })
                    .collect::<Vec<_>>(),
                "model_aliases": {"acme/classifier": target},
            })))
            .mount(server)
            .await;
    }

    /// Publish and roll back a model version the way an operator does: both
    /// versions stay in the catalog and the control plane moves the public
    /// name between them. Requests keep arriving throughout; none fails, each
    /// one is dispatched to one of the two versions, and once an export is
    /// installed the next request goes to the version it names, with no
    /// gateway restart.
    #[tokio::test]
    async fn exported_alias_switch_moves_requests_between_versions_without_failures() {
        use crate::handlers::proxy::proxy_request;
        use crate::handlers::test_support::{TestGateway, LOCAL_LANE};
        use axum::body::Body;
        use axum::extract::{Request, State};
        use axum::http::StatusCode;
        use std::sync::atomic::{AtomicBool, Ordering};

        fn encode_request() -> Request {
            Request::builder()
                .uri("/v1/encode/acme/classifier")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"items":[{"text":"hello"}]}"#))
                .unwrap()
        }

        let gateway = TestGateway::new(&[CLASSIFIER_V1, CLASSIFIER_V2]).await;
        gateway
            .add_verified_worker(
                "local-1",
                LOCAL_LANE,
                &["acme/classifier-v1", "acme/classifier-v2"],
            )
            .await;
        let server = MockServer::start().await;
        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let state = Arc::clone(&gateway.state);
        let install = |target: &'static str| {
            let server = &server;
            let client = &client;
            let state = Arc::clone(&state);
            async move {
                mount_versioned_control_plane(server, target).await;
                bootstrap_once(
                    client,
                    &state.model_registry,
                    &state.config_epoch,
                    &BundlesHash::new(),
                    &BundleConfigHashesHash::new(),
                )
                .await
                .unwrap();
            }
        };
        install("acme/classifier-v1").await;

        let stop = Arc::new(AtomicBool::new(false));
        let load: Vec<_> = (0..4)
            .map(|_| {
                let state = Arc::clone(&state);
                let stop = Arc::clone(&stop);
                tokio::spawn(async move {
                    let mut statuses = Vec::new();
                    while !stop.load(Ordering::Relaxed) {
                        let response =
                            proxy_request(State(Arc::clone(&state)), encode_request(), "encode")
                                .await;
                        statuses.push(response.status());
                        tokio::task::yield_now().await;
                    }
                    statuses
                })
            })
            .collect();

        for target in [
            "acme/classifier-v1",
            "acme/classifier-v2",
            "acme/classifier-v1",
        ] {
            install(target).await;
            let probe = proxy_request(State(Arc::clone(&state)), encode_request(), "encode").await;
            assert_eq!(probe.status(), StatusCode::OK);
            let dispatched = gateway.dispatcher.dispatched();
            assert_eq!(dispatched.last().unwrap().model, target);
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        stop.store(true, Ordering::Relaxed);

        let mut served = 0;
        for task in load {
            for status in task.await.unwrap() {
                assert_eq!(status, StatusCode::OK);
                served += 1;
            }
        }
        assert!(served > 0, "the steady load sent no request");
        let dispatched = gateway.dispatcher.dispatched();
        assert!(dispatched
            .iter()
            .all(|work| work.model == "acme/classifier-v1" || work.model == "acme/classifier-v2"));
        assert!(dispatched
            .iter()
            .any(|work| work.model == "acme/classifier-v2"));
    }

    const POLICY: &str = "sie_id: acme/policy\nhf_id: acme/policy\ntasks:\n  extract: {}\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.decision.qwen_label_token:QwenLabelTokenAdapter\n    max_batch_tokens: 8192\n    adapter_options:\n      loadtime:\n        prompt_template: \"{text}\"\n        labels: {spam: \" A\"}\n        lora_paths: {v7: acme/policy-v7, v8: acme/policy-v8}\n";

    /// Publish a version that is a LoRA of one loaded model and roll it back.
    /// The model is dispatched to throughout, every `/v1/decisions` answer
    /// carries one of the two versions, and once an export is installed the
    /// next answer carries the version it names.
    #[tokio::test]
    async fn exported_alias_switch_moves_requests_between_loras_of_one_model() {
        use crate::handlers::test_support::{TestGateway, LOCAL_LANE};
        use crate::server::create_router;
        use axum::body::{to_bytes, Body};
        use axum::http::{Request, StatusCode};
        use std::sync::atomic::{AtomicBool, Ordering};
        use tower::ServiceExt;

        async fn version(state: Arc<crate::server::AppState>) -> String {
            let request = Request::builder()
                .method("POST")
                .uri("/v1/decisions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"acme/classifier","inputs":[{"input":"a"},{"input":"b"}]}"#,
                ))
                .unwrap();
            let config = Arc::clone(&state.config);
            let response = create_router(state, config).oneshot(request).await.unwrap();
            let status = response.status();
            let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(status, StatusCode::OK, "{body}");
            body["version"].as_str().unwrap().to_string()
        }

        let gateway = TestGateway::new(&[POLICY]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        gateway.dispatcher.answer_lora_versions();
        let server = MockServer::start().await;
        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let state = Arc::clone(&gateway.state);
        let install = |target: &'static str| {
            let (server, client, state) = (&server, &client, Arc::clone(&state));
            async move {
                mount_control_plane(
                    server,
                    "sie_server.adapters.decision.qwen_label_token",
                    &[("acme/policy", POLICY)],
                    target,
                    shipped_stamps(),
                )
                .await;
                bootstrap_once(
                    client,
                    &state.model_registry,
                    &state.config_epoch,
                    &BundlesHash::new(),
                    &BundleConfigHashesHash::new(),
                )
                .await
                .unwrap();
            }
        };
        install("acme/policy?lora=v7").await;

        let stop = Arc::new(AtomicBool::new(false));
        let load: Vec<_> = (0..4)
            .map(|_| {
                let stop = Arc::clone(&stop);
                let state = Arc::clone(&state);
                tokio::spawn(async move {
                    let mut versions = Vec::new();
                    while !stop.load(Ordering::Relaxed) {
                        versions.push(version(Arc::clone(&state)).await);
                        tokio::task::yield_now().await;
                    }
                    versions
                })
            })
            .collect();

        for (target, expected) in [
            ("acme/policy?lora=v7", "v7"),
            ("acme/policy?lora=v8", "v8"),
            ("acme/policy?lora=v7", "v7"),
        ] {
            install(target).await;
            assert_eq!(version(Arc::clone(&state)).await, expected);
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        stop.store(true, Ordering::Relaxed);

        let mut versions = std::collections::BTreeSet::new();
        for task in load {
            versions.extend(task.await.unwrap());
        }
        assert_eq!(Vec::from_iter(versions), ["v7", "v8"]);
        assert!(gateway
            .dispatcher
            .dispatched()
            .iter()
            .all(|work| work.model == "acme/policy"));
    }

    /// A gateway that started against a `sie-config` predating `surfaces`
    /// answers from its compiled-in manifest. When `sie-config` is upgraded,
    /// and again when only its manifest changes, the epoch poller alone
    /// re-reads the export on the new `adapter_surfaces_hash`, with the epoch
    /// and bundles unchanged, and `sie-config`'s stamps win. No restart.
    #[tokio::test]
    async fn the_poller_installs_new_adapter_surfaces_without_a_restart() {
        use crate::handlers::test_support::{TestGateway, LOCAL_LANE};
        use crate::server::create_router;
        use axum::body::{to_bytes, Body};
        use axum::http::{Request, StatusCode};
        use tower::ServiceExt;

        async fn decide(state: &Arc<crate::server::AppState>) -> StatusCode {
            let request = Request::builder()
                .method("POST")
                .uri("/v1/decisions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"acme/policy","input":"a","questions":[{"type":"predicate","name":"spam","instructions":"Is it spam?"}]}"#,
                ))
                .unwrap();
            let config = Arc::clone(&state.config);
            let response = create_router(Arc::clone(state), config)
                .oneshot(request)
                .await
                .unwrap();
            let status = response.status();
            let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            status
        }
        async fn until(state: &Arc<crate::server::AppState>, expected: StatusCode) {
            for _ in 0..200 {
                if decide(state).await == expected {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            }
            panic!("/v1/decisions never answered {expected}");
        }

        let gateway = TestGateway::new(&[POLICY]).await;
        gateway
            .add_verified_worker("local-1", LOCAL_LANE, &["acme/policy"])
            .await;
        gateway.dispatcher.answer_lora_versions();
        let state = Arc::clone(&gateway.state);
        let server = MockServer::start().await;
        let mount = |stamps: Stamps| {
            let server = &server;
            async move {
                mount_control_plane(
                    server,
                    "sie_server.adapters.decision.qwen_label_token",
                    &[("acme/policy", POLICY)],
                    "acme/policy?lora=v7",
                    stamps,
                )
                .await
            }
        };

        // Startup against an older sie-config: no hash, no stamps.
        mount(None).await;
        let (bundles_hash, config_hashes_hash) =
            (BundlesHash::new(), BundleConfigHashesHash::new());
        let client = BootstrapClient::new(server.uri(), None).unwrap();
        bootstrap_once(
            &client,
            &state.model_registry,
            &state.config_epoch,
            &bundles_hash,
            &config_hashes_hash,
        )
        .await
        .unwrap();
        assert_eq!(decide(&state).await, StatusCode::OK);
        let poller = crate::state::config_poller::spawn(
            Some(&server.uri()),
            None,
            None,
            Arc::clone(&state.model_registry),
            state.config_epoch.clone(),
            bundles_hash,
            config_hashes_hash,
            std::time::Duration::from_millis(20),
        )
        .unwrap();

        // An upgraded sie-config whose manifest no longer lists the class.
        mount(Some(("first", serde_json::json!({})))).await;
        until(&state, StatusCode::BAD_REQUEST).await;
        // A redeploy that changes only the manifest.
        mount(shipped_stamps()).await;
        until(&state, StatusCode::OK).await;
        assert_eq!(state.model_registry.adapter_surfaces_hash(), "shipped");
        poller.abort();
    }

    #[tokio::test]
    async fn bootstrap_applies_models_from_snapshot() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        let body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 42,
            "generated_at": "2026-04-17T00:00:00Z",
            "bundle_config_hashes": {"default": "control-plane-hash"},
            "bundle_pool_config_hashes": {"default": {"default": "control-plane-pool-hash"}},
            "bundle_adapters": {"default": ["sie_server.adapters.sentence_transformer"]},
            "models": [
                {
                    "model_id": "test/model",
                    "raw_yaml": "sie_id: test/model\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n",
                    "affected_bundles": ["default"],
                }
            ],
        });

        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .and(header("authorization", "Bearer admin-secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), Some("admin-secret".into())).unwrap();
        let outcome = client.bootstrap(registry.as_ref()).await.unwrap();

        assert_eq!(outcome.epoch, 42);
        assert_eq!(outcome.applied, 1);
        assert_eq!(outcome.failed, 0);
        assert_eq!(outcome.total, 1);
        assert!(outcome.is_complete());
        assert_eq!(
            registry.compute_bundle_config_hash("default"),
            "control-plane-hash"
        );
        assert_eq!(
            registry.compute_bundle_config_hash_for_pool("default", "default"),
            "control-plane-pool-hash"
        );
        assert_eq!(
            registry.get_model_profile_names("test/model"),
            vec!["default".to_string()],
        );
    }

    /// A bundle redeploy landing between the bundle read and the export read
    /// would pair one generation's bundles with another's models. The
    /// post-read epoch check refuses the pair and installs nothing.
    #[tokio::test]
    async fn bootstrap_refuses_a_bundle_surface_that_moved_during_the_reads() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        // First epoch read sees "before"; every later read sees "after".
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 0,
                "bundles_hash": "before",
                "bundle_config_hashes_hash": "bundle_config_hashes_hash",
            })))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        mount_default_epoch(&server, 0, "after").await;

        let body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 7,
            "generated_at": "2026-04-17T00:00:00Z",
            "bundle_config_hashes": {"default": "control-plane-hash"},
            "models": [{
                "model_id": "kept/model",
                "raw_yaml": "sie_id: kept/model\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n",
                "affected_bundles": ["default"],
            }],
        });
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let err = client
            .bootstrap(registry.as_ref())
            .await
            .expect_err("a moved bundle surface must refuse the pair");
        assert!(
            matches!(err, BootstrapError::TornRead { .. }),
            "expected TornRead, got {err:?}"
        );
        assert!(
            registry.get_model_info("kept/model").is_none(),
            "nothing may be installed from a torn read"
        );
    }

    async fn mount_epoch_without_bundles_hash(server: &MockServer) {
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 0,
                "bundle_config_hashes_hash": "bundle_config_hashes_hash",
            })))
            .mount(server)
            .await;
    }

    fn kept_model_export() -> serde_json::Value {
        serde_json::json!({
            "snapshot_version": 1,
            "epoch": 7,
            "generated_at": "2026-04-17T00:00:00Z",
            "bundle_config_hashes": {"default": "control-plane-hash"},
            "models": [{
                "model_id": "kept/model",
                "raw_yaml": "sie_id: kept/model\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n",
                "affected_bundles": ["default"],
            }],
        })
    }

    /// Two empty hashes prove nothing: when the control plane publishes no
    /// bundle fingerprint the bundle surface is read twice and compared, so a
    /// change between the reads is still refused.
    #[tokio::test]
    async fn bootstrap_refuses_a_moved_bundle_surface_when_no_hash_is_published() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_epoch_without_bundles_hash(&server).await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "bundles": [{"bundle_id": "default", "priority": 10, "adapter_count": 1, "source": "filesystem"}],
            })))
            .mount(&server)
            .await;
        // First bundle read carries one adapter set, every later read another.
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/default"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
            ))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/default"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.pytorch_embedding.adapter\n",
            ))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(kept_model_export()))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let err = client
            .bootstrap(registry.as_ref())
            .await
            .expect_err("a moved bundle surface must be refused even without a hash");
        assert!(
            matches!(err, BootstrapError::TornRead { .. }),
            "got {err:?}"
        );
        assert!(registry.get_model_info("kept/model").is_none());
    }

    #[tokio::test]
    async fn bootstrap_applies_when_no_hash_is_published_and_the_bundle_reads_agree() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_epoch_without_bundles_hash(&server).await;
        mount_default_bundles(&server).await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(kept_model_export()))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let outcome = client
            .bootstrap(registry.as_ref())
            .await
            .expect("agreeing bundle reads are a consistent pair");
        assert_eq!(outcome.failed, 0);
        assert!(registry.get_model_info("kept/model").is_some());
    }

    #[tokio::test]
    async fn bootstrap_replaces_authoritative_model_set_and_drops_stale_models() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        registry
            .add_model_config(model_config("stale/model"))
            .expect("seed stale gateway-local model");
        assert!(registry.get_model_info("stale/model").is_some());

        let body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 43,
            "generated_at": "2026-04-17T00:00:00Z",
            "bundle_config_hashes": {"default": "control-plane-hash"},
            "models": [
                {
                    "model_id": "kept/model",
                    "raw_yaml": "sie_id: kept/model\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n",
                    "affected_bundles": ["default"],
                }
            ],
        });

        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let epoch = ConfigEpoch::new();
        let bundles_hash = BundlesHash::new();
        let bundle_config_hashes_hash = BundleConfigHashesHash::new();
        bootstrap_once(
            &client,
            registry.as_ref(),
            &epoch,
            &bundles_hash,
            &bundle_config_hashes_hash,
        )
        .await
        .unwrap();

        assert!(registry.get_model_info("kept/model").is_some());
        assert!(
            registry.get_model_info("stale/model").is_none(),
            "authoritative export replacement must remove models omitted from sie-config"
        );
    }

    #[tokio::test]
    async fn bootstrap_soft_fails_on_5xx() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(503).set_body_string("maintenance"))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let err = client.bootstrap(registry.as_ref()).await.unwrap_err();
        match err {
            BootstrapError::BadStatus { status, .. } => assert_eq!(status, 503),
            other => panic!("expected BadStatus, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn spawn_bootstrap_retry_noops_without_url() {
        // No URL configured → task exits immediately, never touching the
        // registry. We `await` the join handle to confirm it terminated.
        let (registry, _tmp) = make_registry();
        let handle = spawn_bootstrap_retry(
            None,
            None,
            None,
            registry,
            ConfigEpoch::new(),
            BundlesHash::new(),
            BundleConfigHashesHash::new(),
        );
        tokio::time::timeout(Duration::from_secs(1), handle)
            .await
            .expect("retry task should exit immediately when url is None")
            .unwrap();
    }

    #[tokio::test]
    async fn bootstrap_preserves_delta_applied_while_export_is_in_flight() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 2, "deadbeef").await;
        let epoch = ConfigEpoch::new();
        let delta_registry = registry.clone();
        let delta_epoch = epoch.clone();
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(move |_: &wiremock::Request| {
                delta_registry
                    .add_model_config(model_config("test/new-model"))
                    .unwrap();
                delta_epoch.set_max(2);
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "snapshot_version": 1,
                    "epoch": 1,
                    "generated_at": "2026-04-17T00:00:00Z",
                    "models": [],
                }))
            })
            .mount(&server)
            .await;
        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let outcome = bootstrap_once(
            &client,
            registry.as_ref(),
            &epoch,
            &BundlesHash::new(),
            &BundleConfigHashesHash::new(),
        )
        .await;
        assert!(outcome.is_err(), "stale in-flight export must be retried");
        assert!(!epoch.is_bootstrapped());
        assert_eq!(epoch.get(), 2);
        assert!(registry.get_model_info("test/new-model").is_some());
    }

    #[tokio::test]
    async fn bootstrap_once_updates_config_epoch() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        let body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 77,
            "generated_at": "2026-04-17T00:00:00Z",
            "models": [],
        });
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&server)
            .await;

        let epoch = ConfigEpoch::new();
        let bundles_hash = BundlesHash::new();
        let bundle_config_hashes_hash = BundleConfigHashesHash::new();
        let client = BootstrapClient::new(server.uri(), None).unwrap();
        bootstrap_once(
            &client,
            registry.as_ref(),
            &epoch,
            &bundles_hash,
            &bundle_config_hashes_hash,
        )
        .await
        .unwrap();
        assert_eq!(epoch.get(), 77);
        // BootstrapOutcome carries the pre-bootstrap bundles_hash; confirm
        // the bridge into BundlesHash actually stored it.
        assert_eq!(bundles_hash.get(), "deadbeef");
        assert_eq!(bundle_config_hashes_hash.get(), "bundle_config_hashes_hash");

        // Re-run against a stale snapshot: epoch must not move backward.
        let stale_body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 5,
            "generated_at": "2026-04-17T00:00:00Z",
            "models": [],
        });
        let stale_server = MockServer::start().await;
        mount_default_bundles(&stale_server).await;
        mount_default_epoch(&stale_server, 0, "deadbeef").await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&stale_body))
            .mount(&stale_server)
            .await;
        let stale_client = BootstrapClient::new(stale_server.uri(), None).unwrap();
        bootstrap_once(
            &stale_client,
            registry.as_ref(),
            &epoch,
            &bundles_hash,
            &bundle_config_hashes_hash,
        )
        .await
        .unwrap();
        assert_eq!(epoch.get(), 77);
    }

    #[tokio::test]
    async fn fetch_epoch_returns_parsed_value() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 42,
                "bundles_hash": "cafebabe",
                "bundle_config_hashes_hash": "facefeed",
            })))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let snapshot = client.fetch_epoch().await.unwrap();
        assert_eq!(snapshot.epoch, 42);
        assert_eq!(snapshot.bundles_hash, "cafebabe");
        assert_eq!(snapshot.bundle_config_hashes_hash, "facefeed");
    }

    #[tokio::test]
    async fn config_client_drops_modal_token_outside_managed_posture() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .and(header("authorization", "Bearer admin-secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 5,
            })))
            .mount(&server)
            .await;

        let client = BootstrapClient {
            base_url: server.uri(),
            token: Some("admin-secret".into()),
            modal_proxy_token: None,
            managed_proxy_auth: false,
            http: reqwest::Client::new(),
        }
        .with_modal_proxy_token(Some(ModalProxyToken {
            key: "wk-abc".into(),
            secret: "ws-xyz".into(),
        }));
        let snapshot = client.fetch_epoch().await.unwrap();
        assert_eq!(snapshot.epoch, 5);

        let requests = server.received_requests().await.unwrap();
        let request = requests.first().unwrap();
        assert!(!request.headers.contains_key("modal-key"));
        assert!(!request.headers.contains_key("modal-secret"));
    }

    #[tokio::test]
    async fn managed_config_client_sends_both_auth_layers_without_following_redirects() {
        let destination = MockServer::start().await;
        let origin = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .and(header("authorization", "Bearer admin-secret"))
            .and(header("modal-key", "wk-abc"))
            .and(header("modal-secret", "ws-xyz"))
            .respond_with(
                ResponseTemplate::new(302)
                    .append_header("location", format!("{}/capture", destination.uri())),
            )
            .mount(&origin)
            .await;

        let client = BootstrapClient {
            base_url: origin.uri(),
            token: Some("admin-secret".into()),
            modal_proxy_token: Some(ModalProxyToken {
                key: "wk-abc".into(),
                secret: "ws-xyz".into(),
            }),
            managed_proxy_auth: true,
            http: build_config_http_client(true).unwrap(),
        };
        let error = client
            .fetch_epoch()
            .await
            .expect_err("302 must not be followed");
        assert!(matches!(
            error,
            BootstrapError::BadStatus { status: 302, .. }
        ));
        assert_eq!(origin.received_requests().await.unwrap().len(), 1);
        assert!(destination.received_requests().await.unwrap().is_empty());
    }

    #[test]
    fn managed_config_origin_requires_exact_canonical_modal_origin() {
        assert!(validate_managed_config_origin(
            "https://workspace--config.modal.run",
            Some("https://workspace--config.modal.run"),
        )
        .is_ok());
        for base in [
            "https://attacker.example",
            "https://sibling--config.modal.run",
            "https://workspace--config.modal.run.evil.example",
            "https://user@workspace--config.modal.run",
            "http://workspace--config.modal.run",
            "https://workspace--config.modal.run:8443",
            "https://workspace--config.modal.run/path",
            "not a URL",
        ] {
            assert!(validate_managed_config_origin(
                base,
                Some("https://workspace--config.modal.run"),
            )
            .is_err());
        }
    }

    /// Without a proxy token, the client sends NO Modal headers — the
    /// self-host / dev path must not leak an empty or partial credential. The
    /// in-app bearer is unaffected (it rides independently).
    #[tokio::test]
    async fn config_client_omits_modal_headers_when_token_absent() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 9,
            })))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), Some("admin-secret".into())).unwrap();
        let snapshot = client.fetch_epoch().await.unwrap();
        assert_eq!(snapshot.epoch, 9);

        let requests = server
            .received_requests()
            .await
            .expect("wiremock records requests by default");
        let req = requests.first().expect("exactly one epoch request");
        assert!(
            !req.headers.contains_key("modal-key"),
            "no proxy token -> no Modal-Key header"
        );
        assert!(!req.headers.contains_key("modal-secret"));
        assert!(
            req.headers.contains_key("authorization"),
            "the in-app bearer still rides every request"
        );
    }

    #[tokio::test]
    async fn fetch_epoch_tolerates_missing_bundles_hash_field() {
        // Older sie-config returns only
        // `{"epoch": N}`. The field carries `#[serde(default)]` so we
        // deserialize it as the empty string — the documented
        // "nothing to sync" sentinel that makes the poller skip the
        // hash-mismatch branch instead of thrashing.
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"epoch": 7})))
            .mount(&server)
            .await;
        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let snapshot = client.fetch_epoch().await.unwrap();
        assert_eq!(snapshot.epoch, 7);
        assert_eq!(snapshot.bundles_hash, "");
        assert_eq!(snapshot.bundle_config_hashes_hash, "");
    }

    #[tokio::test]
    async fn bootstrap_handles_empty_snapshot() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        let body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 0,
            "generated_at": "2026-04-17T00:00:00Z",
            "models": [],
        });

        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let outcome = client.bootstrap(registry.as_ref()).await.unwrap();
        assert_eq!(outcome.epoch, 0);
        assert_eq!(outcome.applied, 0);
        assert_eq!(outcome.failed, 0);
        assert!(outcome.is_complete());
    }

    #[tokio::test]
    async fn bootstrap_surfaces_401_with_body() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(
                ResponseTemplate::new(401).set_body_string("{\"error\":\"invalid_admin_token\"}"),
            )
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), Some("wrong".into())).unwrap();
        let err = client.bootstrap(registry.as_ref()).await.unwrap_err();
        match err {
            BootstrapError::BadStatus { status, body, .. } => {
                assert_eq!(status, 401);
                assert!(body.contains("invalid_admin_token"));
            }
            other => panic!("expected BadStatus, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn bootstrap_rejects_malformed_json_body() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not-json-at-all"))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let err = client.bootstrap(registry.as_ref()).await.unwrap_err();
        match err {
            BootstrapError::Http(e) => {
                assert!(e.is_decode(), "expected decode error, got {:?}", e);
            }
            other => panic!("expected Http decode error, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn bootstrap_accepts_model_config_json_fallback() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        let body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 7,
            "generated_at": "2026-04-17T00:00:00Z",
            "models": [
                {
                    "model_id": "json/model",
                    "raw_yaml": null,
                    "model_config": {
                        "sie_id": "json/model",
                        "pool": "customer-a",
                        "profiles": {
                            "default": {
                                "adapter_path": "sie_server.adapters.sentence_transformer:Adapter",
                                "max_batch_tokens": 2048,
                            }
                        }
                    },
                    "affected_bundles": ["default"],
                }
            ],
        });

        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let outcome = client.bootstrap(registry.as_ref()).await.unwrap();
        assert_eq!(outcome.epoch, 7);
        assert_eq!(outcome.applied, 1);
        assert_eq!(outcome.failed, 0);
        assert_eq!(
            registry.get_model_profile_names("json/model"),
            vec!["default".to_string()],
        );
    }

    /// A row from a `sie-config` that predates `surfaces`, or has no
    /// manifest, carries none: absent or `null`. Only a present map is its
    /// answer, even an empty one.
    #[test]
    fn exported_surfaces_are_missing_when_absent_or_null() {
        for (row, surfaces) in [
            (serde_json::json!({"model_id": "m"}), None),
            (serde_json::json!({"model_id": "m", "surfaces": null}), None),
            (
                serde_json::json!({"model_id": "m", "surfaces": {}}),
                Some(AdapterSurfaces::new()),
            ),
        ] {
            let model: ExportedModel = serde_json::from_value(row).unwrap();
            assert_eq!(model.surfaces, surfaces);
        }
    }

    #[test]
    fn parse_exported_model_preserves_pool_from_json_fallback() {
        let model = ExportedModel {
            model_id: "json/model".to_string(),
            raw_yaml: None,
            model_config: Some(serde_json::json!({
                "sie_id": "json/model",
                "pool": "customer-a",
                "profiles": {
                    "default": {
                        "adapter_path": "sie_server.adapters.sentence_transformer:Adapter",
                    }
                }
            })),
            surfaces: None,
        };

        let config = parse_exported_model(&model).unwrap().unwrap();
        assert_eq!(config.pool, Some("customer-a".to_string()));
        let yaml = serde_saphyr::to_string(&config).unwrap();
        assert!(yaml.contains("pool: customer-a"));
    }

    /// The deepest model config `sie-config` accepts: its root mapping is
    /// level 1, and a mapping or list below level 64 is refused at intake.
    const SIE_CONFIG_MAX_DEPTH: usize = 64;

    fn nested_lists(levels: usize) -> String {
        format!("{}{}", "[".repeat(levels), "]".repeat(levels))
    }

    /// A model config nested `depth` levels, as YAML and as JSON. The root,
    /// `profiles`, `default`, `adapter_options` and `runtime` are levels 1 to
    /// 5, and `runtime.x` holds lists down to level `depth`.
    fn config_nested_to(depth: usize) -> (String, serde_json::Value) {
        let lists = depth - 5;
        let yaml = format!(
            "sie_id: deep/model\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n    adapter_options:\n      runtime:\n        x: {}\n",
            nested_lists(lists)
        );
        let json = serde_json::json!({
            "sie_id": "deep/model",
            "profiles": {
                "default": {
                    "adapter_path": "sie_server.adapters.sentence_transformer:Adapter",
                    "adapter_options": {
                        "runtime": {"x": serde_json::from_str::<serde_json::Value>(&nested_lists(lists)).unwrap()}
                    },
                }
            },
        });
        (yaml, json)
    }

    #[test]
    fn serde_json_and_serde_saphyr_nesting_limits() {
        // The export is read with serde_json's default recursion limit, and
        // each raw_yaml (and each NATS model delta) with serde_saphyr's
        // default budget. Both count the outermost array as level 1.
        assert!(serde_json::from_str::<serde_json::Value>(&nested_lists(127)).is_ok());
        assert!(serde_json::from_str::<serde_json::Value>(&nested_lists(128)).is_err());
        assert!(serde_saphyr::from_str::<serde_json::Value>(&nested_lists(64)).is_ok());
        assert!(serde_saphyr::from_str::<serde_json::Value>(&nested_lists(65)).is_err());
    }

    #[test]
    fn parse_exported_model_reads_a_config_nested_to_the_sie_config_cap() {
        let (yaml, json) = config_nested_to(SIE_CONFIG_MAX_DEPTH);
        for model in [
            ExportedModel {
                model_id: "deep/model".to_string(),
                raw_yaml: Some(yaml),
                model_config: None,
                surfaces: None,
            },
            ExportedModel {
                model_id: "deep/model".to_string(),
                raw_yaml: None,
                model_config: Some(json),
                surfaces: None,
            },
        ] {
            let config = parse_exported_model(&model).unwrap().unwrap();
            assert_eq!(config.name, "deep/model");
        }

        // One level more is past serde_saphyr's default budget.
        let (yaml, _) = config_nested_to(SIE_CONFIG_MAX_DEPTH + 1);
        let model = ExportedModel {
            model_id: "deep/model".to_string(),
            raw_yaml: Some(yaml),
            model_config: None,
            surfaces: None,
        };
        assert!(parse_exported_model(&model).is_err());
    }

    #[test]
    fn serde_saphyr_counts_block_nested_sequences_as_it_counts_flow_ones() {
        // sie-config writes raw_yaml in block style, where lists nested in
        // lists are `- - - []`. serde_saphyr counts their depth as it counts
        // `[[[]]]`, so the intake depth cap holds for the stored form too.
        let block = |depth: usize| {
            let lists = depth - 5;
            format!(
                "sie_id: deep/model\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n    adapter_options:\n      runtime:\n        x:\n        {}[]\n",
                "- ".repeat(lists - 1)
            )
        };
        assert!(serde_saphyr::from_str::<ModelConfig>(&block(SIE_CONFIG_MAX_DEPTH)).is_ok());
        assert!(serde_saphyr::from_str::<ModelConfig>(&block(SIE_CONFIG_MAX_DEPTH + 1)).is_err());
    }

    /// The most YAML nodes (mappings, lists and scalars, keys included) a
    /// model config `sie-config` stores may hold, 1,000 under serde_saphyr's
    /// default `max_nodes`. sie-config writes raw_yaml without anchors or
    /// aliases, so each node is written, and read, once.
    const SIE_CONFIG_MAX_NODES: usize = 249_000;
    const SERDE_SAPHYR_MAX_NODES: usize = 250_000;

    /// A model config of `nodes` YAML nodes as sie-config writes it: 15 nodes
    /// down to the list `runtime.x`, which holds `nodes - 15` copies of `item`.
    fn config_of_nodes(nodes: usize, item: &str) -> String {
        let mut yaml = String::from(
            "sie_id: big/model\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n    adapter_options:\n      runtime:\n        x:\n",
        );
        for _ in 0..nodes - 15 {
            yaml.push_str("        - ");
            yaml.push_str(item);
            yaml.push('\n');
        }
        yaml
    }

    #[test]
    fn parse_exported_model_reads_the_largest_config_sie_config_accepts() {
        // A list of empty lists writes two events per node, the most events
        // per node a config without aliases has: about 500,000 here, half of
        // serde_saphyr's default max_events.
        for item in ["0", "[]"] {
            for nodes in [SIE_CONFIG_MAX_NODES, SERDE_SAPHYR_MAX_NODES] {
                let model = ExportedModel {
                    model_id: "big/model".to_string(),
                    raw_yaml: Some(config_of_nodes(nodes, item)),
                    model_config: None,
                    surfaces: None,
                };
                let config = parse_exported_model(&model).unwrap().unwrap();
                assert_eq!(config.name, "big/model");
            }

            let model = ExportedModel {
                model_id: "big/model".to_string(),
                raw_yaml: Some(config_of_nodes(SERDE_SAPHYR_MAX_NODES + 1, item)),
                model_config: None,
                surfaces: None,
            };
            let error = parse_exported_model(&model).unwrap_err();
            assert!(error.contains("Nodes { nodes: 250001 }"), "{error}");
        }
    }

    #[test]
    fn serde_saphyr_refuses_the_aliases_pyyaml_writes_for_a_shared_value() {
        // PyYAML writes a value shared through YAML aliases with an anchor
        // and an alias per use. 100 or more aliases of one anchor pass
        // serde_saphyr's default alias/anchor ratio of 10, so sie-config
        // writes raw_yaml without them.
        let shared = |uses: usize| {
            format!(
                "sie_id: m\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n    adapter_options:\n      runtime:\n        a: &id001\n        - 1\n        b:\n{}",
                "        - *id001\n".repeat(uses - 1)
            )
        };
        assert!(serde_saphyr::from_str::<ModelConfig>(&shared(10)).is_ok());
        let error = serde_saphyr::from_str::<ModelConfig>(&shared(151))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("AliasAnchorRatio { aliases: 150, anchors: 1 }"),
            "{error}"
        );
    }

    #[test]
    fn serde_saphyr_reads_a_long_escaped_key_only_in_explicit_form() {
        // PyYAML writes a key of fewer than 128 characters as a simple key,
        // escaping in double quotes a character it does not print as up to
        // ten. serde_saphyr reads a simple key of at most 1,024 characters,
        // so sie-config writes a key of more than 100 characters in the
        // explicit `? key` form.
        let key = |chars: usize| format!("\"{}\"", "\\U0010FFFF".repeat(chars));
        let simple = |chars: usize| format!("{}: 1\n", key(chars));
        assert!(serde_saphyr::from_str::<serde_json::Value>(&simple(100)).is_ok());
        assert!(serde_saphyr::from_str::<serde_json::Value>(&simple(121)).is_err());
        let explicit = format!("? {}\n: 1\n", key(127));
        let value = serde_saphyr::from_str::<serde_json::Value>(&explicit).unwrap();
        assert_eq!(value.as_object().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn bootstrap_installs_an_export_holding_a_config_nested_to_the_sie_config_cap() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        // sie-config exports each config as `models[i].model_config`, three
        // levels below the snapshot root, beside the same config as raw_yaml.
        let (yaml, json) = config_nested_to(SIE_CONFIG_MAX_DEPTH);
        let body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 3,
            "generated_at": "2026-04-17T00:00:00Z",
            "models": [{
                "model_id": "deep/model",
                "raw_yaml": yaml,
                "model_config": json,
                "affected_bundles": ["default"],
            }],
        });
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let outcome = client.bootstrap(registry.as_ref()).await.unwrap();
        assert_eq!(outcome.epoch, 3);
        assert_eq!(outcome.applied, 1);
        assert_eq!(outcome.failed, 0);
        assert_eq!(
            registry.get_model_profile_names("deep/model"),
            vec!["default".to_string()]
        );
    }

    #[tokio::test]
    async fn bootstrap_skips_entry_without_config_body() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        let body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 1,
            "generated_at": "2026-04-17T00:00:00Z",
            "models": [
                {
                    "model_id": "placeholder/model",
                    "raw_yaml": "   \n",
                    "model_config": null,
                    "affected_bundles": [],
                }
            ],
        });

        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let outcome = client.bootstrap(registry.as_ref()).await.unwrap();
        assert_eq!(outcome.epoch, 1);
        assert_eq!(outcome.applied, 0);
        assert_eq!(outcome.failed, 0);
        assert!(registry
            .get_model_profile_names("placeholder/model")
            .is_empty());
    }

    #[tokio::test]
    async fn bootstrap_refuses_partial_model_install_on_malformed_entry() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        let body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 9,
            "generated_at": "2026-04-17T00:00:00Z",
            "models": [
                {
                    "model_id": "broken/model",
                    "raw_yaml": "::: not yaml :::",
                    "affected_bundles": ["default"],
                },
                {
                    "model_id": "good/model",
                    "raw_yaml": "sie_id: good/model\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.sentence_transformer:Adapter\n",
                    "affected_bundles": ["default"],
                }
            ],
        });

        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let outcome = client.bootstrap(registry.as_ref()).await.unwrap();
        assert_eq!(outcome.applied, 0);
        assert_eq!(outcome.failed, 1);
        assert_eq!(outcome.total, 2);
        assert!(!outcome.is_complete());
        assert!(registry.get_model_profile_names("broken/model").is_empty());
        assert!(
            registry.get_model_profile_names("good/model").is_empty(),
            "authoritative export replacement must not partially install the valid rows when one row is malformed"
        );
    }

    #[tokio::test]
    async fn bootstrap_once_refuses_to_advance_epoch_on_partial_apply() {
        // If any model in the snapshot fails to parse or apply,
        // `bootstrap_once` must return `PartialApply` and leave
        // `ConfigEpoch` untouched so the poller keeps retrying. Advancing
        // the epoch here would wedge the replica silently with an empty
        // registry that believes it's caught up.
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_bundles(&server).await;
        mount_default_epoch(&server, 0, "deadbeef").await;

        let body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 99,
            "generated_at": "2026-04-17T00:00:00Z",
            "models": [
                {
                    "model_id": "broken/model",
                    "raw_yaml": "::: not yaml :::",
                    "affected_bundles": ["default"],
                }
            ],
        });
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&server)
            .await;

        let epoch = ConfigEpoch::new();
        let bundles_hash = BundlesHash::new();
        let bundle_config_hashes_hash = BundleConfigHashesHash::new();
        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let err = bootstrap_once(
            &client,
            registry.as_ref(),
            &epoch,
            &bundles_hash,
            &bundle_config_hashes_hash,
        )
        .await
        .unwrap_err();
        match err {
            BootstrapError::PartialApply {
                epoch: snap_epoch,
                applied,
                failed,
                total,
            } => {
                assert_eq!(snap_epoch, 99);
                assert_eq!(applied, 0);
                assert_eq!(failed, 1);
                assert_eq!(total, 1);
            }
            other => panic!("expected PartialApply, got {:?}", other),
        }
        // Epoch must still be 0 — we haven't caught up yet.
        assert_eq!(epoch.get(), 0);
        // Same philosophy for the bundles_hash: a partial apply leaves
        // it stale so the poller re-enters the re-fetch branch on the
        // next tick. Storing the fresh hash here would let the poller
        // believe the registry is caught up despite the failure.
        assert_eq!(bundles_hash.get(), "");
        assert_eq!(bundle_config_hashes_hash.get(), "");
        assert!(!epoch.is_bootstrapped());
    }

    #[tokio::test]
    async fn bootstrap_once_marks_bootstrapped_only_after_a_complete_snapshot() {
        let refusing = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(403).set_body_string("{\"detail\":\"refused\"}"))
            .mount(&refusing)
            .await;
        let (registry, _tmp) = make_registry();
        let epoch = ConfigEpoch::new();
        let bundles_hash = BundlesHash::new();
        let bundle_config_hashes_hash = BundleConfigHashesHash::new();
        let refusing_client = BootstrapClient::new(refusing.uri(), None).unwrap();
        let attempt = || {
            bootstrap_once(
                &refusing_client,
                registry.as_ref(),
                &epoch,
                &bundles_hash,
                &bundle_config_hashes_hash,
            )
        };
        assert!(attempt().await.is_err());
        assert!(!epoch.is_bootstrapped());

        let healthy = MockServer::start().await;
        mount_default_bundles(&healthy).await;
        mount_default_epoch(&healthy, 3, "deadbeef").await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "snapshot_version": 1,
                "epoch": 3,
                "generated_at": "2026-04-17T00:00:00Z",
                "models": [],
            })))
            .mount(&healthy)
            .await;
        let healthy_client = BootstrapClient::new(healthy.uri(), None).unwrap();
        bootstrap_once(
            &healthy_client,
            registry.as_ref(),
            &epoch,
            &bundles_hash,
            &bundle_config_hashes_hash,
        )
        .await
        .unwrap();
        assert!(epoch.is_bootstrapped());

        assert!(attempt().await.is_err());
        assert!(epoch.is_bootstrapped());
    }

    /// Two-phase fetch: list endpoint enumerates IDs, per-bundle endpoint
    /// returns the YAML body. This is the happy-path covering the wire
    /// contract; a regression here means the gateway will refuse every model
    /// with `Adapter(s) not in any known bundle`, which is exactly the
    /// failure mode this whole change is removing.
    #[tokio::test]
    async fn fetch_bundles_parses_two_bundle_listing() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "bundles": [
                    {"bundle_id": "default", "priority": 10, "adapter_count": 1, "source": "filesystem"},
                    {"bundle_id": "transformers5", "priority": 20, "adapter_count": 2, "source": "filesystem"},
                ],
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/default"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
            ))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/transformers5"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "name: transformers5\npriority: 20\nadapters:\n  - sie_server.adapters.t5\n  - sie_server.adapters.qwen3_vl\n",
            ))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let bundles = client.fetch_bundles().await.unwrap();
        assert_eq!(bundles.len(), 2);
        let by_name: std::collections::HashMap<_, _> =
            bundles.iter().map(|b| (b.name.as_str(), b)).collect();
        assert_eq!(by_name["default"].priority, 10);
        assert_eq!(by_name["default"].adapters.len(), 1);
        assert_eq!(by_name["transformers5"].adapters.len(), 2);
    }

    /// `fetch_bundles` is all-or-nothing: a single 404 on a per-bundle GET
    /// fails the entire fetch. The alternative — partial install — would
    /// silently drop adapters and recreate the original drift bug under a
    /// different cause (missing instead of stale).
    #[tokio::test]
    async fn fetch_bundles_fails_when_per_bundle_get_404s() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "bundles": [{"bundle_id": "ghost", "priority": 10, "adapter_count": 0, "source": "filesystem"}],
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/ghost"))
            .respond_with(ResponseTemplate::new(404).set_body_string("not found"))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let err = client.fetch_bundles().await.unwrap_err();
        match err {
            BootstrapError::BadStatus { status, url, .. } => {
                assert_eq!(status, 404);
                assert!(url.ends_with("/v1/configs/bundles/ghost"));
            }
            other => panic!("expected BadStatus, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn fetch_bundles_rejects_unknown_engine() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "bundles": [{"bundle_id": "bad-engine", "priority": 10, "adapter_count": 1, "source": "filesystem"}],
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/bad-engine"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "name: bad-engine\npriority: 10\nengine: future-engine\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
            ))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let err = client.fetch_bundles().await.unwrap_err();
        match err {
            BootstrapError::BadStatus { status, body, .. } => {
                assert_eq!(status, 200);
                assert!(body.contains("unknown bundle engine"));
                assert!(body.contains("future-engine"));
            }
            other => panic!("expected BadStatus, got {:?}", other),
        }
    }

    /// Bundles fetched from `sie-config` must materialize into the registry
    /// before the model-apply loop runs. We start from a registry with the
    /// `default` bundle already installed (mimicking a previous successful
    /// bootstrap) and then run a fresh `bootstrap` against a new bundle set
    /// that adds `transformers5` and a model that depends on it. If
    /// `install_bundles` weren't called as part of `bootstrap`, the model
    /// would be rejected with `Adapter(s) not in any known bundle`.
    #[tokio::test]
    async fn bootstrap_installs_bundles_before_applying_models() {
        let server = MockServer::start().await;
        let (registry, _tmp) = make_registry();
        mount_default_epoch(&server, 12, "hash_after_t5_added").await;

        // Bundle list now includes a new t5 bundle.
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "bundles": [
                    {"bundle_id": "default", "priority": 10, "adapter_count": 1, "source": "filesystem"},
                    {"bundle_id": "transformers5", "priority": 20, "adapter_count": 1, "source": "filesystem"},
                ],
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/default"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
            ))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/transformers5"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "name: transformers5\npriority: 20\nadapters:\n  - sie_server.adapters.t5\n",
            ))
            .mount(&server)
            .await;

        let body = serde_json::json!({
            "snapshot_version": 1,
            "epoch": 12,
            "generated_at": "2026-04-22T00:00:00Z",
            "models": [{
                "model_id": "google/t5-small",
                "raw_yaml": "sie_id: google/t5-small\nprofiles:\n  default:\n    adapter_path: sie_server.adapters.t5:Adapter\n",
                "affected_bundles": ["transformers5"],
            }],
        });
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&server)
            .await;

        let client = BootstrapClient::new(server.uri(), None).unwrap();
        let outcome = client.bootstrap(registry.as_ref()).await.unwrap();
        assert_eq!(outcome.applied, 1);
        assert_eq!(outcome.failed, 0);
        // BootstrapOutcome carries the hash we saw BEFORE fetching bundles.
        // Ordering matters: see the struct doc on `bundles_hash`.
        assert_eq!(outcome.bundles_hash, "hash_after_t5_added");
        assert_eq!(
            registry.get_model_bundles("google/t5-small"),
            vec!["transformers5".to_string()],
        );
        // The previous bundle is gone now (install_bundles is replace, not
        // merge): the registry view exactly matches sie-config's view.
        let mut listed = registry.list_bundles();
        listed.sort();
        assert_eq!(
            listed,
            vec!["default".to_string(), "transformers5".to_string()]
        );
    }

    /// `install_bundles` rebuilds the per-model `bundles` association list,
    /// so a model that was previously routable can become unroutable when
    /// `sie-config` removes the bundle that backed it. This is the desired
    /// behavior — the gateway must not keep serving against a stale routing
    /// table after the control plane has retired a bundle.
    #[test]
    fn install_bundles_replaces_existing_bundle_set() {
        let temp = TempDir::new().unwrap();
        let bundles = temp.path().join("bundles");
        let models = temp.path().join("models");
        std::fs::create_dir_all(&bundles).unwrap();
        std::fs::create_dir_all(&models).unwrap();

        let registry = ModelRegistry::new(&bundles, &models, true);
        registry.install_bundles(vec![
            BundleInfo {
                name: "a".to_string(),
                priority: 10,
                adapters: vec!["mod.a".to_string()],
                engine: DEFAULT_ENGINE.to_string(),
            },
            BundleInfo {
                name: "b".to_string(),
                priority: 20,
                adapters: vec!["mod.b".to_string()],
                engine: DEFAULT_ENGINE.to_string(),
            },
        ]);
        let mut listed = registry.list_bundles();
        listed.sort();
        assert_eq!(listed, vec!["a".to_string(), "b".to_string()]);

        // Replace with a strict subset; the old bundle must vanish.
        registry.install_bundles(vec![BundleInfo {
            name: "a".to_string(),
            priority: 10,
            adapters: vec!["mod.a".to_string()],
            engine: DEFAULT_ENGINE.to_string(),
        }]);
        assert_eq!(registry.list_bundles(), vec!["a".to_string()]);
        assert!(registry.get_bundle_info("b").is_none());
    }
}
