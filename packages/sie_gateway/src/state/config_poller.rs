//! Periodic staleness reconciliation against `sie-config`.
//!
//! The gateway receives live config deltas over NATS Core pub/sub. Core
//! pub/sub has no replay: if a delta is published while the gateway is
//! disconnected (or lands between reconnect and subscription resume), it is
//! gone for this replica. NATS connection events alone cannot detect this
//! class of drift.
//!
//! This poller closes that gap by periodically calling
//! `GET /v1/configs/epoch` on `sie-config` and comparing the response to
//! the gateway's last-known control-plane state on three axes:
//!
//! 1. **Model epoch** (`ConfigEpoch`, monotonic counter bumped on every
//!    model-config write). A remote-ahead value triggers a full
//!    `/v1/configs/export` fetch to catch up on missed writes.
//! 2. **Bundle hash** (`BundlesHash`, sha256 fingerprint of `sie-config`'s
//!    loaded bundle set). Bundles are filesystem artifacts inside the
//!    `sie-config` image; their "version" is effectively redeploy time,
//!    which the model-write counter does not observe. A mismatch triggers
//!    a full bootstrap so the gateway picks up bundle additions or changes
//!    without requiring a gateway pod restart (and without depending on a
//!    coincidental model write to bump the epoch).
//! 3. **Bundle config hashes hash** (`BundleConfigHashesHash`, sha256
//!    fingerprint of `sie-config`'s per-bundle config-hash map). A mismatch
//!    triggers the same full bootstrap so a gateway cannot stay wedged with
//!    stale expected hashes while healthy workers advertise the current
//!    control-plane hash.
//!
//! All axes funnel into the same `bootstrap_once` call — that function
//! re-fetches bundles and models together, which is the correct blanket
//! response to any control-plane drift we observe.
//!
//! A delta that the gateway receives but refuses, such as a changed profile,
//! asks for the next poll at once (`ConfigEpoch::request_poll`). See
//! [`next_poll`] for how often that can happen.
//!
//! Design notes:
//!
//! - The poller always compares local vs remote, even while the local epoch
//!   is still 0. That matters for fresh clusters: `sie-config` starts at
//!   epoch 0 too, so a successful first-ever bootstrap leaves the local
//!   counter at 0. If the very first write on `sie-config` (→ epoch 1)
//!   arrives over NATS and is lost in flight, we need the poller to catch
//!   remote=1 vs local=0 and trigger a catch-up. Gating on `local != 0`
//!   would wedge the gateway silently until the next restart.
//! - The epoch endpoint is a deliberately tiny payload (one integer plus
//!   short fingerprints). It is much cheaper than `/export` and can run on
//!   a short cadence without stressing `sie-config`.
//! - Errors are logged and swallowed. A transient epoch-endpoint failure
//!   does not reset the local epoch or the stored bundle hash; the next
//!   tick retries.
//! - `local > remote` recovery on the epoch axis: if the local counter has
//!   run ahead of authority (buggy publisher, forged delta, or — most
//!   likely — `sie-config` lost its epoch file and restarted at 0), the
//!   poller re-runs `bootstrap_once` and, on success, force-resets the
//!   local counter to the remote value. Without this branch the
//!   `remote > local` catch-up trigger would be permanently unreachable.
//! - Empty remote hashes mean `sie-config` is in a registry-degraded state
//!   (startup failure or hot reload in flight), or the peer is too old to
//!   emit that field. We skip that hash-mismatch branch rather than thrash
//!   fetching an empty control-plane view.

use std::sync::Arc;
use std::time::Duration;

use tracing::{debug, error, info, warn};

use crate::config::ModalProxyToken;
use crate::observability::metrics::{self as telemetry, ConfigOperation, ConfigOutcome};
use crate::state::bundle_config_hashes_hash::BundleConfigHashesHash;
use crate::state::bundles_hash::BundlesHash;
use crate::state::config_bootstrap::{
    bootstrap_once, telemetry_outcome, BootstrapClient, BootstrapError,
};
use crate::state::config_epoch::ConfigEpoch;
use crate::state::model_registry::ModelRegistry;

pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(30);
/// The least wait between a poll and an early one after it.
const MIN_EARLY_POLL_GAP: Duration = Duration::from_secs(1);
/// The most that this wait doubles to.
const MAX_EARLY_POLL_GAP: Duration = Duration::from_secs(4);

/// Wait for the next regular poll or for an early one, which a refused delta
/// asks for. Returns whether something waits for this poll: such a delta, or
/// `owed`, an earlier poll that has to be repeated early.
///
/// `sie-config` builds one export at a time, and writes wait for it. So `gap`
/// doubles with each early poll until the next regular one. That makes nine
/// early polls at most per [`DEFAULT_POLL_INTERVAL`], however many deltas are
/// refused.
async fn next_poll(
    ticker: &mut tokio::time::Interval,
    gap: &mut Duration,
    config_epoch: &ConfigEpoch,
    owed: bool,
) -> bool {
    let waited = *gap;
    let early = async {
        tokio::time::sleep(waited).await;
        if !owed {
            config_epoch.poll_requested().await;
        }
    };
    tokio::select! {
        _ = ticker.tick() => {
            *gap = MIN_EARLY_POLL_GAP;
            owed
        }
        () = early => {
            *gap = (waited * 2).clamp(MIN_EARLY_POLL_GAP, MAX_EARLY_POLL_GAP);
            true
        }
    }
}

/// Whether to repeat a failed poll early. An export that another change
/// overtook is worth it, and so is a failed request that a refused delta waits
/// for. An export that this gateway cannot install stays the same.
fn repeat_early(error: &BootstrapError, awaited: bool) -> bool {
    match error {
        BootstrapError::Superseded => true,
        BootstrapError::PartialApply { .. } => false,
        BootstrapError::Http(_)
        | BootstrapError::BadStatus { .. }
        | BootstrapError::TornRead { .. } => awaited,
    }
}

/// Spawn the periodic epoch-poll reconciliation loop.
///
/// Returns `None` if `base_url` is unset (no control plane configured).
/// Otherwise returns a handle to the running task.
// The client-wiring args (base URL, sie-config token, proxy token)
// plus the four reconciliation handles are all independent inputs; bundling
// them into a struct would obscure more than it clarifies for a single call
// site. Matches the crate's other multi-input spawn/dispatch helpers.
#[allow(clippy::too_many_arguments)]
pub fn spawn(
    base_url: Option<&str>,
    token: Option<&str>,
    modal_proxy_token: Option<&ModalProxyToken>,
    registry: Arc<ModelRegistry>,
    config_epoch: ConfigEpoch,
    bundles_hash: BundlesHash,
    bundle_config_hashes_hash: BundleConfigHashesHash,
    interval: Duration,
) -> Option<tokio::task::JoinHandle<()>> {
    let base = base_url?.to_string();
    let token = token.map(str::to_string);
    let modal_proxy_token = modal_proxy_token.cloned();

    let handle = tokio::spawn(async move {
        let client = match BootstrapClient::new(base, token)
            .map(|c| c.with_modal_proxy_token(modal_proxy_token))
        {
            Ok(c) => c,
            Err(e) => {
                telemetry::record_config_operation(
                    ConfigOperation::Reconcile,
                    ConfigOutcome::ClientError,
                );
                warn!(error = %e, "failed to build epoch-poll client; giving up");
                return;
            }
        };
        let mut ticker = tokio::time::interval(interval);
        // Skip the immediate first tick: bootstrap just ran (or is retrying).
        // No need to hammer /epoch before at least one interval has passed.
        ticker.tick().await;

        let mut retry_bootstrap = false;
        let mut poll_owed = false;
        let mut early_gap = Duration::ZERO;
        loop {
            let awaited = next_poll(&mut ticker, &mut early_gap, &config_epoch, poll_owed).await;
            poll_owed = false;
            let local_epoch_val = config_epoch.get();
            let local_bundles_hash = bundles_hash.get();
            let local_bundle_config_hashes_hash = bundle_config_hashes_hash.get();
            let snapshot = match client.fetch_epoch().await {
                Ok(s) => s,
                Err(BootstrapError::BadStatus { status, .. }) => {
                    telemetry::record_config_operation(
                        ConfigOperation::Reconcile,
                        ConfigOutcome::FetchError,
                    );
                    warn!(status = status, "epoch poll returned non-success");
                    poll_owed = awaited;
                    continue;
                }
                Err(e) => {
                    telemetry::record_config_operation(
                        ConfigOperation::Reconcile,
                        ConfigOutcome::FetchError,
                    );
                    warn!(error = %e, "epoch poll failed");
                    poll_owed = awaited;
                    continue;
                }
            };

            let remote_epoch = snapshot.epoch;
            let remote_bundles_hash = snapshot.bundles_hash;
            let remote_bundle_config_hashes_hash = snapshot.bundle_config_hashes_hash;
            // Skip the bundle-hash comparison when sie-config reported the
            // empty "registry unavailable" sentinel. Treating empty as a
            // real change would make us thrash every tick while the control
            // plane is booting or hot-reloading. The epoch-drift branch
            // still runs normally.
            let bundles_hash_drift =
                !remote_bundles_hash.is_empty() && remote_bundles_hash != local_bundles_hash;
            let bundle_config_hashes_hash_drift = !remote_bundle_config_hashes_hash.is_empty()
                && remote_bundle_config_hashes_hash != local_bundle_config_hashes_hash;
            // Compared with the digest of the aliases actually installed, so
            // an alias change reaches the gateway even when no store keeps an
            // epoch for it.
            let model_aliases_drift = !snapshot.model_aliases_hash.is_empty()
                && snapshot.model_aliases_hash != registry.model_aliases_hash();
            // Compared with the value installed with the last export, so a
            // redeploy that changes only the adapter surfaces manifest (no
            // epoch, bundle or hash change) still reaches the gateway, and so
            // does the first upgraded `sie-config` after an older one.
            let adapter_surfaces_drift = !snapshot.adapter_surfaces_hash.is_empty()
                && snapshot.adapter_surfaces_hash != registry.adapter_surfaces_hash();

            // Branch priority matters when multiple axes drift in the same
            // tick (e.g. sie-config restarts with an ephemeral store: the
            // epoch rewinds AND the bundles_hash shifts because the
            // restarted instance recomputed it from the baked baseline).
            // The `remote_epoch < local_epoch` branch is the only one
            // that calls `force_set`. If we handled `bundles_hash_drift`
            // first in the combined case, `bootstrap_once` would run
            // `set_max` (a no-op while local > remote), skip the
            // `force_set`, and leave the gateway one 30-s tick ahead of
            // authority until the next poll. Checking the recovery path
            // first collapses the combined case into a single bootstrap
            // that both reinstalls bundles and rewinds the counter.
            if remote_epoch < local_epoch_val {
                // Local counter ran ahead of authority. Most innocent
                // cause: sie-config lost its persisted epoch file and
                // restarted at a lower value. Most worrying cause: a
                // forged NATS delta wedged the gateway ahead of authority
                // — without this branch the normal `remote > local`
                // catch-up trigger would be permanently unreachable.
                //
                // Order matters for retry semantics: fetch the
                // authoritative export FIRST, then force_set the local
                // counter only on success. If we force_set first and the
                // export fetch then fails, the next tick sees local ==
                // remote and logs "in sync" forever — recovery wedges
                // silently. With the order below, a failed export keeps
                // local > remote, so the next tick re-enters this branch
                // and retries.
                //
                // Note: ModelRegistry is append-only. A successful
                // bootstrap overlays authority on top of any profiles
                // admitted during the pre-recovery window; it does not
                // remove them. A restart is the clean fix if the ghost
                // entries matter.
                //
                // Logged at ERROR because neither cause is normal
                // operation.
                error!(
                    local_epoch = local_epoch_val,
                    remote_epoch = remote_epoch,
                    bundles_hash_drift,
                    bundle_config_hashes_hash_drift,
                    model_aliases_drift,
                    adapter_surfaces_drift,
                    "local epoch is ahead of sie-config authority; re-fetching export before force-reset"
                );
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
                        retry_bootstrap = false;
                        // `bootstrap_once` advanced via `set_max`, which is
                        // a no-op while local > remote. Unconditionally
                        // reset now that the registry is in a known state.
                        // This path ALSO handles a coincident
                        // `bundles_hash_drift` because `bootstrap_once`
                        // already refreshed bundles via `install_bundles`
                        // and stored the new hash inside `BundlesHash`.
                        config_epoch.force_set(remote_epoch);
                        telemetry::record_config_operation(
                            ConfigOperation::Reconcile,
                            ConfigOutcome::Success,
                        );
                    }
                    Err(e) => {
                        retry_bootstrap = true;
                        poll_owed = repeat_early(&e, awaited);
                        telemetry::record_config_operation(
                            ConfigOperation::Reconcile,
                            telemetry_outcome(&e),
                        );
                        warn!(
                            error = %e,
                            "recovery export fetch failed; keeping stale local epoch and retrying next poll"
                        );
                    }
                }
            } else if retry_bootstrap
                || remote_epoch > local_epoch_val
                || bundles_hash_drift
                || bundle_config_hashes_hash_drift
                || model_aliases_drift
                || adapter_surfaces_drift
            {
                info!(
                    local_epoch = local_epoch_val,
                    remote_epoch = remote_epoch,
                    bundles_hash_drift,
                    bundle_config_hashes_hash_drift,
                    model_aliases_drift,
                    adapter_surfaces_drift,
                    reason = if retry_bootstrap {
                        "previous bootstrap failed"
                    } else if remote_epoch > local_epoch_val {
                        "epoch ahead"
                    } else if bundles_hash_drift {
                        "bundle hash changed"
                    } else if bundle_config_hashes_hash_drift {
                        "bundle config hashes changed"
                    } else if model_aliases_drift {
                        "model aliases changed"
                    } else {
                        "adapter surfaces changed"
                    },
                    "control-plane drift detected; re-running bootstrap"
                );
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
                        retry_bootstrap = false;
                        telemetry::record_config_operation(
                            ConfigOperation::Reconcile,
                            ConfigOutcome::Success,
                        );
                    }
                    Err(e) => {
                        retry_bootstrap = true;
                        poll_owed = repeat_early(&e, awaited);
                        telemetry::record_config_operation(
                            ConfigOperation::Reconcile,
                            telemetry_outcome(&e),
                        );
                        warn!(error = %e, "catch-up bootstrap failed; will retry next poll");
                    }
                }
            } else {
                debug!(
                    local_epoch = local_epoch_val,
                    remote_epoch = remote_epoch,
                    "epoch poll: in sync"
                );
            }
        }
    });

    Some(handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;
    use tempfile::TempDir;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::types::bundle::{BundleInfo, DEFAULT_ENGINE};

    /// Empty filesystem registry with a pre-installed `default` bundle — the
    /// same shape `BootstrapClient::bootstrap` produces after the bundle
    /// fetch. Kept independent of the `config_bootstrap` test helper so
    /// these tests don't drift if that helper changes.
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

    async fn mount_bundle_endpoints(server: &MockServer) {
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

    async fn mount_bundles(server: &MockServer) {
        mount_bundle_endpoints(server).await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "snapshot_version": 1,
                "epoch": 0,
                "generated_at": "2026-04-17T00:00:00Z",
                "models": [],
            })))
            .mount(server)
            .await;
    }

    #[test]
    fn only_a_failure_that_a_new_request_can_end_is_repeated_early() {
        let failed_request = BootstrapError::BadStatus {
            status: 503,
            url: String::new(),
            body: String::new(),
        };
        assert!(repeat_early(&failed_request, true));
        assert!(!repeat_early(&failed_request, false));
        assert!(repeat_early(&BootstrapError::Superseded, false));
        let not_installed = BootstrapError::PartialApply {
            epoch: 2,
            applied: 1,
            failed: 1,
            total: 2,
        };
        assert!(!repeat_early(&not_installed, true));
    }

    #[tokio::test(start_paused = true)]
    async fn many_refused_deltas_ask_for_few_early_polls() {
        let config_epoch = ConfigEpoch::new();
        let refused = config_epoch.clone();
        let deltas = tokio::spawn(async move {
            loop {
                refused.request_poll();
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        });
        let start = tokio::time::Instant::now();
        let mut ticker = tokio::time::interval(DEFAULT_POLL_INTERVAL);
        ticker.tick().await;
        let mut gap = Duration::ZERO;
        let mut polls = Vec::new();
        for _ in 0..19 {
            let early = next_poll(&mut ticker, &mut gap, &config_epoch, false).await;
            let at = start.elapsed().as_secs();
            assert_eq!(early, at == 0 || !at.is_multiple_of(30));
            polls.push(at);
        }
        assert_eq!(polls[..10], [0, 1, 3, 7, 11, 15, 19, 23, 27, 30]);
        assert_eq!(polls[10..], [31, 33, 37, 41, 45, 49, 53, 57, 60]);

        // Once they stop, only regular polls are left, and the next refused
        // delta is answered at once.
        deltas.abort();
        next_poll(&mut ticker, &mut gap, &config_epoch, false).await;
        next_poll(&mut ticker, &mut gap, &config_epoch, false).await;
        assert_eq!(start.elapsed().as_secs(), 90);
        tokio::join!(
            next_poll(&mut ticker, &mut gap, &config_epoch, false),
            async {
                tokio::time::sleep(Duration::from_secs(5)).await;
                config_epoch.request_poll();
            }
        );
        assert_eq!(start.elapsed().as_secs(), 95);
    }

    /// The load-bearing test for the whole point of the bundles_hash
    /// plumbing: when the remote hash differs from the stored hash AND the
    /// epoch is NOT ahead, the poller must still trigger a full bootstrap.
    /// Without this, a sie-config redeploy that adds a bundle would not
    /// propagate to the gateway until the next model write bumped the
    /// epoch — exactly the operational gap that motivates this change.
    #[tokio::test]
    async fn fenced_bootstrap_retries_after_delta_closes_epoch_gap() {
        let server = MockServer::start().await;
        mount_bundle_endpoints(&server).await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 2,
                "bundles_hash": "stable",
            })))
            .mount(&server)
            .await;
        let (registry, _tmp) = make_registry();
        let epoch = ConfigEpoch::new();
        let hashes = BundlesHash::new();
        hashes.store("stable".into());
        let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = attempts.clone();
        let delta_registry = registry.clone();
        let delta_epoch = epoch.clone();
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(move |_: &wiremock::Request| {
                if observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                    delta_registry.reload();
                    delta_epoch.set_max(2);
                }
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "snapshot_version": 1,
                    "epoch": 2,
                    "generated_at": "2026-04-17T00:00:00Z",
                    "models": [],
                }))
            })
            .mount(&server)
            .await;
        let handle = spawn(
            Some(&server.uri()),
            None,
            None,
            registry,
            epoch.clone(),
            hashes,
            BundleConfigHashesHash::new(),
            Duration::from_millis(20),
        )
        .unwrap();
        let result = tokio::time::timeout(Duration::from_secs(3), async {
            while attempts.load(std::sync::atomic::Ordering::SeqCst) < 2 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        handle.abort();
        result.expect("fenced export must retry even when epochs and hashes match");
        assert_eq!(epoch.get(), 2);
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn bundles_hash_drift_triggers_bootstrap_without_epoch_advance() {
        let server = MockServer::start().await;
        mount_bundles(&server).await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 0,
                "bundles_hash": "new_hash_after_cfg_redeploy",
            })))
            .mount(&server)
            .await;

        let (registry, _tmp) = make_registry();
        let config_epoch = ConfigEpoch::new();
        let bundles_hash = BundlesHash::new();
        let bundle_config_hashes_hash = BundleConfigHashesHash::new();
        // Pretend a prior bootstrap recorded a different hash — the
        // "before the sie-config redeploy" state.
        bundles_hash.store("stale_hash".to_string());

        let handle = spawn(
            Some(&server.uri()),
            None,
            None,
            Arc::clone(&registry),
            config_epoch.clone(),
            bundles_hash.clone(),
            bundle_config_hashes_hash.clone(),
            Duration::from_millis(50),
        )
        .expect("poller should spawn");

        // Wait for the poller to observe drift and re-run bootstrap. The
        // first tick is skipped by design, so we wait several intervals.
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if bundles_hash.get() == "new_hash_after_cfg_redeploy" {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("poller should pick up bundle-hash drift within 3s");

        assert_eq!(bundles_hash.get(), "new_hash_after_cfg_redeploy");
        // Epoch path was NOT the trigger — remote == local == 0 — proving
        // the hash-drift branch stands on its own.
        assert_eq!(config_epoch.get(), 0);

        handle.abort();
    }

    /// A no-store control plane keeps its epoch at 0, so an alias change
    /// reaches the gateway only through `model_aliases_hash`. Once the
    /// installed aliases hash to the remote value the poller must settle
    /// rather than re-fetch the export on every tick.
    #[tokio::test]
    async fn model_aliases_drift_installs_aliases_then_settles() {
        let server = MockServer::start().await;
        mount_bundle_endpoints(&server).await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 0,
                "bundles_hash": "same_bundle_surface",
                "model_aliases_hash":
                    "8f148dd94bc17272f5e65f1e3cf576bba154eec674877c518d8170c554973711",
            })))
            .mount(&server)
            .await;
        let exports = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = exports.clone();
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(move |_: &wiremock::Request| {
                counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "snapshot_version": 1,
                    "epoch": 0,
                    "generated_at": "2026-04-17T00:00:00Z",
                    "models": [],
                    "model_aliases": {
                        "acme/classifier": "acme/classifier-v2",
                        "sql": "bf16:/Qwen/Qwen3-4B",
                    },
                }))
            })
            .mount(&server)
            .await;

        let (registry, _tmp) = make_registry();
        let bundles_hash = BundlesHash::new();
        bundles_hash.store("same_bundle_surface".to_string());
        let handle = spawn(
            Some(&server.uri()),
            None,
            None,
            Arc::clone(&registry),
            ConfigEpoch::new(),
            bundles_hash,
            BundleConfigHashesHash::new(),
            Duration::from_millis(20),
        )
        .expect("poller should spawn");

        tokio::time::timeout(Duration::from_secs(3), async {
            while registry.model_aliases().is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("poller should install the control plane's aliases within 3s");
        let settled = exports.load(std::sync::atomic::Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(200)).await;
        handle.abort();

        assert_eq!(
            registry.model_aliases()["acme/classifier"],
            "acme/classifier-v2"
        );
        assert_eq!(
            exports.load(std::sync::atomic::Ordering::SeqCst),
            settled,
            "matching alias fingerprints must not re-fetch the export"
        );
    }

    /// Regression for stale gateway expected-hash state: a no-store
    /// `sie-config` redeploy can rebuild filesystem baseline model configs at
    /// epoch 0 while keeping the same bundle set. Workers and sie-config then
    /// agree on a new `bundle_config_hash`, but a gateway that only watches
    /// epoch + bundle-set hash keeps routing against the old value forever.
    #[tokio::test]
    async fn bundle_config_hashes_drift_triggers_bootstrap_without_epoch_or_bundle_drift() {
        let server = MockServer::start().await;
        mount_bundle_endpoints(&server).await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 0,
                "bundles_hash": "same_bundle_surface",
                "bundle_config_hashes_hash": "new_config_hashes_fingerprint",
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "snapshot_version": 1,
                "epoch": 0,
                "generated_at": "2026-04-17T00:00:00Z",
                "bundle_config_hashes": {"default": "new_control_plane_hash"},
                "models": [],
            })))
            .mount(&server)
            .await;

        let (registry, _tmp) = make_registry();
        let config_epoch = ConfigEpoch::new();
        let bundles_hash = BundlesHash::new();
        bundles_hash.store("same_bundle_surface".to_string());
        let bundle_config_hashes_hash = BundleConfigHashesHash::new();
        bundle_config_hashes_hash.store("stale_config_hashes_fingerprint".to_string());

        let handle = spawn(
            Some(&server.uri()),
            None,
            None,
            Arc::clone(&registry),
            config_epoch.clone(),
            bundles_hash.clone(),
            bundle_config_hashes_hash.clone(),
            Duration::from_millis(50),
        )
        .expect("poller should spawn");

        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if bundle_config_hashes_hash.get() == "new_config_hashes_fingerprint" {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("poller should pick up bundle-config-hashes drift within 3s");

        assert_eq!(config_epoch.get(), 0);
        assert_eq!(bundles_hash.get(), "same_bundle_surface");
        assert_eq!(
            registry.compute_bundle_config_hash("default"),
            "new_control_plane_hash"
        );

        handle.abort();
    }

    /// Defense-in-depth for the ephemeral-store `sie-config` restart
    /// case: if `sie-config` is deployed with `config.configStore.enabled=false`
    /// (the Helm default), its persisted epoch file is gone after every
    /// pod restart and the counter comes back at 0. The normal
    /// `remote_epoch > local_epoch` trigger would stay permanently dark
    /// because local has run ahead, so without this branch the gateway
    /// would keep whatever stale catalog it had at the moment of the
    /// restart. This test drives the full poller loop through the
    /// recovery path: remote=3 vs local=10, `bootstrap_once` runs, and
    /// `force_set` rewinds the gateway's counter to the authority's
    /// value. Also guards against a forged NATS delta artificially
    /// advancing the gateway — the same recovery applies.
    #[tokio::test]
    async fn remote_epoch_behind_local_triggers_force_reset_after_bootstrap() {
        let server = MockServer::start().await;
        mount_bundles(&server).await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 3,
                "bundles_hash": "post_restart_hash",
            })))
            .mount(&server)
            .await;

        let (registry, _tmp) = make_registry();
        let config_epoch = ConfigEpoch::new();
        // Pretend earlier deltas (or a forged one) advanced the gateway
        // well past what sie-config's post-restart `/epoch` now reports.
        config_epoch.set_max(10);
        assert_eq!(config_epoch.get(), 10);
        let bundles_hash = BundlesHash::new();
        let bundle_config_hashes_hash = BundleConfigHashesHash::new();
        bundles_hash.store("pre_restart_hash".to_string());

        let handle = spawn(
            Some(&server.uri()),
            None,
            None,
            Arc::clone(&registry),
            config_epoch.clone(),
            bundles_hash.clone(),
            bundle_config_hashes_hash.clone(),
            Duration::from_millis(50),
        )
        .expect("poller should spawn");

        // Wait for force_set to rewind the local counter onto authority.
        // Using the counter — not the hash — as the observation point:
        // set_max cannot pull local *down*, so a successful recovery is
        // the only path that can produce local == 3.
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if config_epoch.get() == 3 {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("poller should force-reset local epoch to remote within 3s");

        // Bootstrap actually ran before the force_set (docs §4.2: export
        // first, reset only on success). The recorded hash proves we
        // took the recovery path, not just a hash-drift tick — though
        // either would be acceptable here since both converge on the
        // right end state.
        assert_eq!(config_epoch.get(), 3);
        assert_eq!(bundles_hash.get(), "post_restart_hash");

        handle.abort();
    }

    /// Regression: when `remote_epoch < local_epoch` AND `bundles_hash`
    /// also drifts in the same tick (ephemeral `sie-config` restart),
    /// the recovery branch must fire first so the single bootstrap that
    /// refreshes bundles also rewinds the counter. The old ordering
    /// took the hash-drift branch first, which ran `bootstrap_once`
    /// (`set_max` is a no-op while local > remote), skipped `force_set`,
    /// and required a SECOND tick (hash now equal, `remote < local`
    /// branch) to finally `force_set`. In prod that's a 30 s window of
    /// known-stale counter PLUS a duplicate `bootstrap_once` — two
    /// `/v1/configs/export` fetches instead of one. The `expect(1)`
    /// mock on `/export` locks the single-bootstrap contract in.
    #[tokio::test]
    async fn combined_epoch_rewind_and_bundle_drift_converges_in_one_bootstrap() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 3,
                "bundles_hash": "post_restart_hash",
            })))
            .mount(&server)
            .await;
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
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles/default"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
            ))
            .mount(&server)
            .await;
        // Exactly-once expectation: old ordering would fire this twice
        // (hash-drift bootstrap on tick 1, recovery bootstrap on tick 2).
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "snapshot_version": 1,
                "epoch": 3,
                "generated_at": "2026-04-17T00:00:00Z",
                "models": [],
            })))
            .expect(1)
            .mount(&server)
            .await;

        let (registry, _tmp) = make_registry();
        let config_epoch = ConfigEpoch::new();
        config_epoch.set_max(10);
        let bundles_hash = BundlesHash::new();
        let bundle_config_hashes_hash = BundleConfigHashesHash::new();
        bundles_hash.store("pre_restart_hash".to_string());

        let interval = Duration::from_millis(50);
        let handle = spawn(
            Some(&server.uri()),
            None,
            None,
            Arc::clone(&registry),
            config_epoch.clone(),
            bundles_hash.clone(),
            bundle_config_hashes_hash.clone(),
            interval,
        )
        .expect("poller should spawn");

        // Wait for the recovery branch to converge. `config_epoch == 3`
        // is the single observable that unambiguously says "force_set
        // happened": `set_max` cannot pull local down, so the only path
        // to local == 3 is the recovery branch. Poll-based wait keeps
        // the test fast on quick runners and tolerant on slow CI.
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if config_epoch.get() == 3 {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("poller should converge within 3s");
        assert_eq!(bundles_hash.get(), "post_restart_hash");

        // Give the poller a few more ticks to prove we do NOT thrash
        // (the expect(1) matcher fails verification if a second
        // bootstrap sneaks in while local == remote).
        tokio::time::sleep(interval * 4).await;
        handle.abort();
        server.verify().await;
    }

    /// Empty remote hash is the "sie-config registry unavailable" sentinel.
    /// The poller must treat it as "nothing to sync" and keep the stored
    /// hash intact rather than thrash against a degraded control plane.
    #[tokio::test]
    async fn empty_remote_bundles_hash_does_not_trigger_bootstrap() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "epoch": 0,
                "bundles_hash": "",
            })))
            .mount(&server)
            .await;
        // Lock in "no thrash" by installing expect(0) mocks on the
        // bootstrap endpoints. If the poller mistakenly enters the
        // re-fetch branch these matchers tick their counters and the
        // MockServer destructor fails the test — stronger than just
        // asserting local state is unchanged, which is ambiguous with a
        // failed bootstrap leaving the pre-state intact.
        Mock::given(method("GET"))
            .and(path("/v1/configs/bundles"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&server)
            .await;

        let (registry, _tmp) = make_registry();
        let config_epoch = ConfigEpoch::new();
        let bundles_hash = BundlesHash::new();
        let bundle_config_hashes_hash = BundleConfigHashesHash::new();
        bundles_hash.store("stale_hash".to_string());

        let handle = spawn(
            Some(&server.uri()),
            None,
            None,
            Arc::clone(&registry),
            config_epoch.clone(),
            bundles_hash.clone(),
            bundle_config_hashes_hash.clone(),
            Duration::from_millis(50),
        )
        .expect("poller should spawn");

        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(bundles_hash.get(), "stale_hash");

        handle.abort();
        server.verify().await;
    }
}
