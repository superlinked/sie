//! NATS subscriber that feeds the in-memory `ModelRegistry`.
//!
//! `sie-config` is the sole publisher on `sie.config.models.*`; this manager
//! subscribes to `sie.config.models._all` and applies each incoming
//! `ConfigNotification` to the local registry. The gateway never publishes on
//! these subjects.
//!
//! This layer is intentionally fragile: NATS Core pub/sub has no replay, so
//! deltas published during a gateway↔NATS disconnect are lost. Reconciliation
//! is not handled here — `state::config_poller` detects drift against
//! `sie-config`'s `/v1/configs/epoch` and triggers a full
//! `GET /v1/configs/export` re-fetch.

use std::collections::HashMap;
use std::sync::Arc;

use async_nats::Client;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tracing::{error, info, warn};

use crate::config::{redact_url_userinfo, NatsCredentials};
use crate::nats::{reconnect_delay, CONNECT_TIMEOUT, PING_INTERVAL};
use crate::observability::metrics::{self as telemetry, ConfigOperation, ConfigOutcome};
use crate::state::config_epoch::ConfigEpoch;
use crate::state::model_registry::{AdapterSurfaces, ModelRegistry};
use crate::types::model::ModelConfig;

const SUBJECT_ALL: &str = "sie.config.models._all";

fn notification_operation(notification: &ConfigNotification) -> ConfigOperation {
    if notification.model_config.trim().is_empty() {
        ConfigOperation::DeltaEpoch
    } else {
        ConfigOperation::DeltaModel
    }
}

/// Why `msg` did not come from a plain client publish, or `None` when it did.
///
/// sie-config publishes config notifications, and the server emits JetStream
/// advisories, with neither a reply subject nor headers. A NATS user that may
/// manage JetStream streams or consumers can make the server itself deliver
/// stored bytes to any subject, past that user's publish permissions: stream
/// republish and direct-get replies carry `Nats-Stream`/`Nats-Sequence`
/// headers, and consumer deliveries carry a `$JS.ACK` reply subject. Dropping
/// those keeps these subjects limited to the NATS users allowed to publish on
/// them.
pub(crate) fn server_originated(msg: &async_nats::Message) -> Option<&'static str> {
    if msg.reply.is_some() {
        return Some("reply subject set");
    }
    let has_server_header = msg.headers.as_ref().is_some_and(|headers| {
        headers.iter().any(|(name, _)| {
            let name: &str = name.as_ref();
            name.get(..5)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("nats-"))
        })
    });
    has_server_header.then_some("JetStream header present")
}

/// Default trusted-producer allowlist for `sie.config.models._all`. Only
/// `sie-config` is expected to publish on these subjects; every other
/// `producer_id` is dropped in `apply_notification`. Matched as exact
/// equality **or** K8s pod-name prefix (`sie-config` also matches
/// `sie-config-5f7b6d8c-kxwvr` / `sie-config-0`) — see
/// `is_trusted_producer`. Override via `new_with_trusted_producers`;
/// pass an empty `Vec` to disable validation (`run.rs` does this
/// behind `SIE_NATS_CONFIG_TRUST_ANY_PRODUCER=true`).
///
/// Used only by `NatsManager::new` (a test convenience); the release
/// binary constructs the manager with a config-driven list.
#[cfg(test)]
pub const DEFAULT_TRUSTED_PRODUCERS: &[&str] = &["sie-config"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigNotification {
    /// Identifier of the publisher that emitted this notification. In the
    /// current topology this is always `sie-config`. Accepts `router_id` as
    /// an alias because that is the key name Python publishes on the wire.
    #[serde(alias = "router_id")]
    pub producer_id: String,
    pub bundle_id: String,
    pub epoch: u64,
    pub bundle_config_hash: String,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub profiles_added: Vec<String>,
    #[serde(default)]
    pub model_config: String,
    #[serde(default)]
    pub affected_bundles: Vec<String>,
    #[serde(default)]
    pub pool: Option<String>,
    #[serde(default)]
    pub bundle_pool_config_hashes: HashMap<String, HashMap<String, String>>,
    /// Question surfaces of the adapter classes the model's profiles name.
    /// Absent or `null` from a `sie-config` that predates them or has no
    /// manifest: the compiled-in manifest then answers for this model.
    #[serde(default)]
    pub surfaces: Option<AdapterSurfaces>,
}

pub struct NatsManager {
    client: RwLock<Option<Client>>,
    gateway_id: String,
    nats_url: String,
    model_registry: Arc<ModelRegistry>,
    config_epoch: ConfigEpoch,
    reconnect_notify: Arc<tokio::sync::Notify>,
    /// Allowlist of `producer_id` values whose notifications are applied.
    /// An empty `Vec` disables validation (trust any producer).
    trusted_producers: Vec<String>,
    credentials: Option<NatsCredentials>,
}

impl NatsManager {
    /// Construct a manager with the default trusted-producer allowlist.
    /// Test-only; the release binary uses `new_with_trusted_producers` with
    /// the operator-driven list.
    #[cfg(test)]
    pub fn new(
        gateway_id: String,
        nats_url: String,
        model_registry: Arc<ModelRegistry>,
        config_epoch: ConfigEpoch,
    ) -> Self {
        Self::new_with_trusted_producers(
            gateway_id,
            nats_url,
            model_registry,
            config_epoch,
            DEFAULT_TRUSTED_PRODUCERS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        )
    }

    /// Construct a manager with an explicit trusted-producer allowlist.
    /// Pass an empty `Vec` to disable producer validation.
    pub fn new_with_trusted_producers(
        gateway_id: String,
        nats_url: String,
        model_registry: Arc<ModelRegistry>,
        config_epoch: ConfigEpoch,
        trusted_producers: Vec<String>,
    ) -> Self {
        telemetry::set_messaging_client_ready(false);
        Self {
            client: RwLock::new(None),
            gateway_id,
            nats_url,
            model_registry,
            config_epoch,
            reconnect_notify: Arc::new(tokio::sync::Notify::new()),
            trusted_producers,
            credentials: None,
        }
    }

    /// Authenticate the connection with these credentials.
    pub fn with_credentials(mut self, credentials: Option<NatsCredentials>) -> Self {
        self.credentials = credentials;
        self
    }

    /// Test-only: current trusted-producer allowlist.
    #[cfg(test)]
    pub fn trusted_producers(&self) -> &[String] {
        &self.trusted_producers
    }

    /// Identifier of this gateway replica, used by other subsystems (pools,
    /// inbox, queue) as the `router_id` component of their NATS subjects.
    pub fn router_id(&self) -> &str {
        &self.gateway_id
    }

    pub fn reconnect_notify(&self) -> Arc<tokio::sync::Notify> {
        Arc::clone(&self.reconnect_notify)
    }

    pub async fn connect(self: &Arc<Self>) -> Result<(), async_nats::ConnectError> {
        if self.nats_url.is_empty() {
            telemetry::set_messaging_client_ready(false);
            info!("NATS URL not configured, skipping connection");
            return Ok(());
        }

        telemetry::set_messaging_client_ready(false);

        let reconnect_notify_clone = Arc::clone(&self.reconnect_notify);

        let mut options = async_nats::ConnectOptions::new();
        if let Some(credentials) = &self.credentials {
            options =
                options.user_and_password(credentials.user.clone(), credentials.password.clone());
        }
        let client = options
            .retry_on_initial_connect()
            .connection_timeout(CONNECT_TIMEOUT)
            .ping_interval(PING_INTERVAL)
            .reconnect_delay_callback(reconnect_delay)
            .event_callback(move |event| {
                let notify = reconnect_notify_clone.clone();
                async move {
                    match event {
                        async_nats::Event::Disconnected => {
                            telemetry::set_messaging_client_ready(false);
                            warn!("NATS disconnected");
                        }
                        async_nats::Event::Connected => {
                            telemetry::set_messaging_client_ready(true);
                            info!("NATS reconnected");
                            notify.notify_waiters();
                        }
                        async_nats::Event::SlowConsumer(id) => {
                            warn!(subscription = id, "NATS slow consumer detected");
                        }
                        async_nats::Event::ServerError(err) => {
                            error!(error = %err, "NATS server error");
                        }
                        async_nats::Event::ClientError(err) => {
                            error!(error = %err, "NATS client error");
                        }
                        other => {
                            info!(event = ?other, "NATS event");
                        }
                    }
                }
            })
            .connect(&self.nats_url)
            .await?;

        info!(
            url = %redact_url_userinfo(&self.nats_url),
            user = self.credentials.as_ref().map_or("", |c| c.user.as_str()),
            gateway_id = %self.gateway_id,
            "connected to NATS"
        );
        telemetry::set_messaging_client_ready(true);
        *self.client.write().await = Some(client);

        Ok(())
    }

    pub async fn get_client(&self) -> Option<Client> {
        self.client.read().await.clone()
    }

    pub async fn start_subscription(self: &Arc<Self>) {
        let guard = self.client.read().await;
        let client = match guard.as_ref() {
            Some(c) => c.clone(),
            None => return,
        };
        drop(guard);

        let subscriber = match client.subscribe(SUBJECT_ALL.to_string()).await {
            Ok(s) => s,
            Err(e) => {
                error!(error = %e, "failed to subscribe to {}", SUBJECT_ALL);
                return;
            }
        };

        let manager = Arc::clone(self);
        tokio::spawn(async move {
            manager.handle_subscription(subscriber).await;
        });

        info!(subject = SUBJECT_ALL, "NATS subscription started");
    }

    async fn handle_subscription(&self, mut subscriber: async_nats::Subscriber) {
        while let Some(msg) = subscriber.next().await {
            if let Some(reason) = server_originated(&msg) {
                telemetry::record_config_operation(
                    ConfigOperation::DeltaModel,
                    ConfigOutcome::RejectedUntrusted,
                );
                warn!(
                    reason,
                    "dropping config notification that was not published directly by a client"
                );
                continue;
            }
            let notification: ConfigNotification = match serde_json::from_slice(&msg.payload) {
                Ok(n) => n,
                Err(e) => {
                    telemetry::record_config_operation(
                        ConfigOperation::DeltaModel,
                        ConfigOutcome::ParseError,
                    );
                    warn!(error = %e, "failed to parse config notification");
                    continue;
                }
            };

            info!(
                from = %notification.producer_id,
                bundle = %notification.bundle_id,
                epoch = notification.epoch,
                "received config notification"
            );

            self.apply_notification(&notification).await;
        }

        warn!("NATS subscription ended");
    }

    /// Returns `true` when `producer_id` is allowed to publish config
    /// notifications. An empty allowlist means "trust everyone".
    ///
    /// Matches exact equality **or** a Kubernetes-style pod-name prefix
    /// (`"sie-config"` matches both `"sie-config"` and
    /// `"sie-config-5f7b6d8c-kxwvr"`). Python's `NatsPublisher` sources
    /// the `router_id` from `POD_NAME`, which is the Deployment- or
    /// StatefulSet-managed pod name (e.g. `sie-config-5f7b6d8c-kxwvr`
    /// or `sie-config-0`), so an exact match alone would reject every
    /// notification in a real cluster. The prefix check requires a
    /// literal `-` separator so `sie-config` does not match, e.g.,
    /// `sie-configuration`.
    fn is_trusted_producer(&self, producer_id: &str) -> bool {
        if self.trusted_producers.is_empty() {
            return true;
        }
        self.trusted_producers.iter().any(|trusted| {
            trusted == producer_id
                || producer_id
                    .strip_prefix(trusted.as_str())
                    .is_some_and(|rest| rest.starts_with('-'))
        })
    }

    /// Apply a single incoming notification to the in-memory registry.
    ///
    /// The registry's append-only semantics handle duplicate/stale replays
    /// safely (equal profiles are skipped, truly divergent ones surface as
    /// append-only conflicts, which we log as warnings rather than crashing).
    ///
    /// Epoch-advance policy: `ConfigEpoch` is **only** advanced when the
    /// delta either (a) has no body and is therefore a pure epoch bump, or
    /// (b) parses cleanly and the registry accepts it. If the body fails to
    /// parse or the registry rejects it, the epoch stays where it is so
    /// `state::config_poller` still sees drift (local < remote) and triggers
    /// a full re-export. This prevents a malformed or schema-incompatible
    /// delta from silently claiming we're caught up while the registry
    /// actually missed the change. A refused delta also asks for that poll at
    /// once: until it is through, this gateway expects the old bundle hash and
    /// sends no work to a worker that already reports the new one.
    ///
    /// Notifications from untrusted producers are dropped before any
    /// registry mutation or epoch advance; see `is_trusted_producer`.
    async fn apply_notification(&self, notification: &ConfigNotification) {
        // Decide the `kind` label once up-front so every outcome
        // branch attaches the same, accurate kind to its counter:
        // an empty `model_config` is a pure epoch bump regardless of
        // which branch we end up in.
        let operation = notification_operation(notification);

        if !self.is_trusted_producer(&notification.producer_id) {
            telemetry::record_config_operation(operation, ConfigOutcome::RejectedUntrusted);
            warn!(
                producer_id = %notification.producer_id,
                trusted_producers = ?self.trusted_producers,
                epoch = notification.epoch,
                model = %notification.model_id,
                "rejecting config notification from untrusted producer; epoch NOT advanced"
            );
            return;
        }

        if operation == ConfigOperation::DeltaEpoch {
            // Pure epoch bump (no config body to apply). Advance the
            // counter so the poller doesn't treat this as drift.
            self.config_epoch.set_max(notification.epoch);
            telemetry::record_config_operation(operation, ConfigOutcome::Success);
            return;
        }

        let config: ModelConfig = match serde_saphyr::from_str(&notification.model_config) {
            Ok(config) => config,
            Err(e) => {
                telemetry::record_config_operation(operation, ConfigOutcome::ParseError);
                warn!(
                    error = %e,
                    model = %notification.model_id,
                    epoch = notification.epoch,
                    "failed to parse model_config from config notification; epoch NOT advanced (poller will recover)"
                );
                self.config_epoch.request_poll();
                return;
            }
        };

        match self
            .model_registry
            .add_model_config_with_surfaces(config, notification.surfaces.clone())
        {
            Ok(_) => {
                if !notification.bundle_config_hash.is_empty() {
                    self.model_registry
                        .install_bundle_config_hashes(HashMap::from([(
                            notification.bundle_id.clone(),
                            notification.bundle_config_hash.clone(),
                        )]));
                }
                if !notification.bundle_pool_config_hashes.is_empty() {
                    self.model_registry.install_bundle_pool_config_hashes(
                        notification.bundle_pool_config_hashes.clone(),
                    );
                }
                self.config_epoch.set_max(notification.epoch);
                telemetry::record_config_operation(operation, ConfigOutcome::Success);
            }
            Err(e) => {
                telemetry::record_config_operation(operation, ConfigOutcome::ApplyError);
                warn!(
                    error = %e,
                    model = %notification.model_id,
                    epoch = notification.epoch,
                    "failed to apply model_config from config notification; epoch NOT advanced (poller will recover)"
                );
                self.config_epoch.request_poll();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, HashMap};
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;

    use tempfile::TempDir;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};

    use crate::state::bundle_config_hashes_hash::BundleConfigHashesHash;
    use crate::state::bundles_hash::BundlesHash;
    use crate::state::config_poller;

    fn config_message(
        reply: Option<&str>,
        headers: Option<async_nats::HeaderMap>,
    ) -> async_nats::Message {
        async_nats::Message {
            subject: SUBJECT_ALL.into(),
            reply: reply.map(Into::into),
            payload: bytes::Bytes::from_static(b"{}"),
            headers,
            status: None,
            description: None,
            length: 0,
        }
    }

    #[test]
    fn server_originated_accepts_only_plain_client_publishes() {
        assert_eq!(server_originated(&config_message(None, None)), None);

        let mut app_headers = async_nats::HeaderMap::new();
        app_headers.insert("traceparent", "00-abc-def-01");
        assert_eq!(
            server_originated(&config_message(None, Some(app_headers))),
            None
        );

        assert!(server_originated(&config_message(
            Some("$JS.ACK.WORK_x.pushc.1.1.1.1.0"),
            None
        ))
        .is_some());

        for name in ["Nats-Stream", "nats-sequence", "NATS-SUBJECT"] {
            let mut headers = async_nats::HeaderMap::new();
            headers.insert(name, "WORK_x");
            assert!(
                server_originated(&config_message(None, Some(headers))).is_some(),
                "{name}"
            );
        }
    }

    #[test]
    fn test_config_notification_serde() {
        let notification = ConfigNotification {
            producer_id: "sie-config".to_string(),
            bundle_id: "default".to_string(),
            epoch: 12345,
            bundle_config_hash: "abc123".to_string(),
            model_id: "BAAI/bge-m3".to_string(),
            profiles_added: vec!["default".to_string(), "fast".to_string()],
            model_config: "name: bge-m3\nprofiles: {}\n".to_string(),
            affected_bundles: vec!["default".to_string(), "premium".to_string()],
            pool: Some("default".to_string()),
            bundle_pool_config_hashes: HashMap::from([(
                "default".to_string(),
                HashMap::from([("default".to_string(), "pool-hash".to_string())]),
            )]),
            surfaces: None,
        };

        let json = serde_json::to_string(&notification).unwrap();
        let parsed: ConfigNotification = serde_json::from_str(&json).unwrap();

        assert_eq!(parsed.producer_id, "sie-config");
        assert_eq!(parsed.bundle_id, "default");
        assert_eq!(parsed.epoch, 12345);
        assert_eq!(parsed.bundle_config_hash, "abc123");
        assert_eq!(parsed.model_id, "BAAI/bge-m3");
        assert_eq!(parsed.profiles_added, vec!["default", "fast"]);
        assert_eq!(parsed.affected_bundles, vec!["default", "premium"]);
        assert_eq!(parsed.pool.as_deref(), Some("default"));
        assert_eq!(
            parsed
                .bundle_pool_config_hashes
                .get("default")
                .and_then(|hashes| hashes.get("default"))
                .map(String::as_str),
            Some("pool-hash")
        );
    }

    #[test]
    fn config_notification_shape_selects_bounded_telemetry_operation() {
        let mut notification = ConfigNotification {
            producer_id: "sie-config".to_string(),
            bundle_id: "default".to_string(),
            epoch: 1,
            bundle_config_hash: String::new(),
            model_id: String::new(),
            profiles_added: Vec::new(),
            model_config: " \n\t".to_string(),
            affected_bundles: Vec::new(),
            pool: None,
            bundle_pool_config_hashes: HashMap::new(),
            surfaces: None,
        };
        assert_eq!(
            notification_operation(&notification),
            ConfigOperation::DeltaEpoch
        );
        notification.model_config = "sie_id: example/model".to_string();
        assert_eq!(
            notification_operation(&notification),
            ConfigOperation::DeltaModel
        );
    }

    #[test]
    fn test_config_notification_accepts_router_id_wire_key() {
        // Python's `sie_config.nats_publisher` emits the publisher identity
        // under the key `router_id`. The Rust struct stores it in
        // `producer_id` via `#[serde(alias = "router_id")]`.
        let json = r#"{
            "router_id": "sie-config-abc",
            "bundle_id": "default",
            "epoch": 1,
            "bundle_config_hash": "x"
        }"#;
        let parsed: ConfigNotification = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.producer_id, "sie-config-abc");
        assert!(parsed.model_id.is_empty());
        assert!(parsed.profiles_added.is_empty());
        assert!(parsed.model_config.is_empty());
        assert!(parsed.affected_bundles.is_empty());
        assert!(parsed.pool.is_none());
        assert!(parsed.bundle_pool_config_hashes.is_empty());
        assert!(parsed.surfaces.is_none());
        let null: ConfigNotification =
            serde_json::from_str(&json.replace("\"x\"", "\"x\", \"surfaces\": null")).unwrap();
        assert!(null.surfaces.is_none());
    }

    /// A delta installs the surfaces it carries together with its model, and
    /// a class it lists with none stops answering. A delta that carries none,
    /// from a `sie-config` that predates them, defers to the compiled-in
    /// manifest.
    #[tokio::test]
    async fn test_apply_notification_installs_the_surfaces_it_carries() {
        use crate::state::model_registry::{SURFACE_DECISIONS, SURFACE_FIXED_QUESTIONS};
        const DECIDER: &str = "sie_server.adapters.gliner2.decide:GLiNER2DecideAdapter";

        let temp_dir = tempfile::TempDir::new().unwrap();
        fs::write(
            temp_dir.path().join("default.yaml"),
            "name: default\nadapters:\n  - sie_server.adapters.gliner2.decide\n",
        )
        .unwrap();
        // The manifest beside the bundles lists nothing, so only deltas answer.
        fs::write(
            temp_dir.path().join("adapter_surfaces.json"),
            r#"{"adapters": {}}"#,
        )
        .unwrap();
        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            temp_dir.path(),
            temp_dir.path(),
            true,
        ));
        let manager = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            Arc::clone(&registry),
            ConfigEpoch::new(),
        );
        let delta =
            |model: &str, epoch: u64, surfaces: Option<AdapterSurfaces>| ConfigNotification {
                producer_id: "sie-config".to_string(),
                bundle_id: "default".to_string(),
                epoch,
                bundle_config_hash: String::new(),
                model_id: model.to_string(),
                profiles_added: vec!["default".to_string()],
                model_config: format!(
                    "sie_id: {model}\nprofiles:\n  default:\n    adapter_path: {DECIDER}\n"
                ),
                affected_bundles: vec!["default".to_string()],
                pool: None,
                bundle_pool_config_hashes: HashMap::new(),
                surfaces,
            };
        let answers = || registry.adapter_answers(DECIDER, SURFACE_DECISIONS);
        assert!(!answers());

        let stamped = HashMap::from([(DECIDER.to_string(), vec!["decisions".to_string()])]);
        manager
            .apply_notification(&delta("acme/one", 1, Some(stamped)))
            .await;
        assert!(answers());
        assert!(!registry.adapter_answers(DECIDER, SURFACE_FIXED_QUESTIONS));

        manager
            .apply_notification(&delta("acme/two", 2, Some(AdapterSurfaces::new())))
            .await;
        assert!(registry.get_model_info("acme/two").is_some());
        assert!(!answers());

        manager
            .apply_notification(&delta("acme/three", 3, None))
            .await;
        assert!(answers());
    }

    #[test]
    fn test_reconnect_notify_exists() {
        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            "", "", false,
        ));
        let mgr = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            registry,
            ConfigEpoch::new(),
        );
        let notify = mgr.reconnect_notify();
        notify.notify_waiters();
    }

    /// Regression for the chart-rendered Deployment name pattern. The
    /// default allowlist (`"sie-config"`) does NOT match the production
    /// pod-name prefix `sie-sie-cluster-config-...` produced by the Helm
    /// chart (`{Release.Name}-{Chart.Name}-config`), so the
    /// `gateway-deployment.yaml` template must wire
    /// `SIE_NATS_CONFIG_TRUSTED_PRODUCERS` to the rendered Deployment
    /// name. This test locks the matcher contract in: an operator-supplied
    /// allowlist of the actual Deployment name accepts the suffixed pod
    /// name, while the bare default does not.
    #[test]
    fn test_chart_rendered_pod_name_requires_helm_override() {
        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            "", "", false,
        ));
        // Default allowlist must reject the chart-rendered pod name —
        // proves the helm override is load-bearing, not redundant.
        let default_mgr = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            Arc::clone(&registry),
            ConfigEpoch::new(),
        );
        assert!(
            !default_mgr.is_trusted_producer("sie-sie-cluster-config-5f7b6d8c-kxwvr"),
            "default allowlist must NOT match chart-rendered pod names; the helm chart \
             passes the rendered Deployment name via SIE_NATS_CONFIG_TRUSTED_PRODUCERS"
        );
        // Operator-supplied allowlist (what the chart sets) accepts the
        // Deployment-name prefix with the per-replica suffix.
        let cluster_mgr = NatsManager::new_with_trusted_producers(
            "gw1".to_string(),
            String::new(),
            Arc::clone(&registry),
            ConfigEpoch::new(),
            vec!["sie-sie-cluster-config".to_string()],
        );
        assert!(cluster_mgr.is_trusted_producer("sie-sie-cluster-config-5f7b6d8c-kxwvr"));
        assert!(cluster_mgr.is_trusted_producer("sie-sie-cluster-config-0"));
        assert!(!cluster_mgr.is_trusted_producer("sie-sie-cluster-configuration"));
    }

    #[test]
    fn test_default_trusted_producers_is_sie_config() {
        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            "", "", false,
        ));
        let mgr = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            registry,
            ConfigEpoch::new(),
        );
        assert_eq!(mgr.trusted_producers(), &["sie-config".to_string()]);
        // Exact match (non-K8s / local process): sie-config is allowed.
        assert!(mgr.is_trusted_producer("sie-config"));
        // K8s Deployment pod-name prefix (`{deploy-name}-{hash}-{rand}`).
        assert!(mgr.is_trusted_producer("sie-config-5f7b6d8c-kxwvr"));
        // K8s StatefulSet pod-name prefix (`{sts-name}-{ordinal}`).
        assert!(mgr.is_trusted_producer("sie-config-0"));
        // Dash-separator is required: substring without dash does NOT match.
        assert!(!mgr.is_trusted_producer("sie-configuration"));
        // Random unrelated publisher is rejected.
        assert!(!mgr.is_trusted_producer("evil-publisher"));
        assert!(!mgr.is_trusted_producer(""));
    }

    #[test]
    fn test_empty_allowlist_trusts_everyone() {
        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            "", "", false,
        ));
        let mgr = NatsManager::new_with_trusted_producers(
            "gw1".to_string(),
            String::new(),
            registry,
            ConfigEpoch::new(),
            Vec::new(),
        );
        assert!(mgr.is_trusted_producer("sie-config"));
        assert!(mgr.is_trusted_producer("anyone-else"));
        assert!(mgr.is_trusted_producer(""));
    }

    #[test]
    fn test_custom_allowlist_blocks_non_members() {
        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            "", "", false,
        ));
        let mgr = NatsManager::new_with_trusted_producers(
            "gw1".to_string(),
            String::new(),
            registry,
            ConfigEpoch::new(),
            vec!["sie-config".to_string(), "staging-config".to_string()],
        );
        assert!(mgr.is_trusted_producer("sie-config"));
        assert!(mgr.is_trusted_producer("staging-config"));
        // Prefix match applies to every entry in the allowlist.
        assert!(mgr.is_trusted_producer("staging-config-0"));
        assert!(mgr.is_trusted_producer("sie-config-abc"));
        assert!(!mgr.is_trusted_producer("evil-publisher"));
        // No dash separator → no prefix match.
        assert!(!mgr.is_trusted_producer("sie-configuration"));
    }

    #[tokio::test]
    async fn test_apply_notification_rejects_untrusted_producer() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let bundles_dir = temp_dir.path().join("bundles");
        let models_dir = temp_dir.path().join("models");
        fs::create_dir_all(&bundles_dir).unwrap();
        fs::create_dir_all(&models_dir).unwrap();
        fs::write(
            bundles_dir.join("default.yaml"),
            "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
        )
        .unwrap();
        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            &bundles_dir,
            &models_dir,
            true,
        ));
        let epoch = ConfigEpoch::new();
        let manager = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            Arc::clone(&registry),
            epoch.clone(),
        );

        // Pure epoch bump from an untrusted producer — must NOT advance
        // the local epoch (that is the core attack surface: a forged
        // bump would wedge config_poller's catch-up trigger).
        let notification = ConfigNotification {
            producer_id: "rogue-publisher".to_string(),
            bundle_id: "default".to_string(),
            epoch: 99,
            bundle_config_hash: String::new(),
            model_id: String::new(),
            profiles_added: Vec::new(),
            model_config: String::new(),
            affected_bundles: Vec::new(),
            pool: None,
            bundle_pool_config_hashes: HashMap::new(),
            surfaces: None,
        };
        manager.apply_notification(&notification).await;
        assert_eq!(
            epoch.get(),
            0,
            "untrusted producer must not advance the config epoch"
        );

        // And the same producer sending a real body must also be dropped.
        let notification_with_body = ConfigNotification {
            producer_id: "rogue-publisher".to_string(),
            bundle_id: "default".to_string(),
            epoch: 1,
            bundle_config_hash: String::new(),
            model_id: "evil/model".to_string(),
            profiles_added: vec!["default".to_string()],
            model_config: r#"
sie_id: evil/model
profiles:
  default:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: 4096
"#
            .to_string(),
            affected_bundles: vec!["default".to_string()],
            pool: None,
            bundle_pool_config_hashes: HashMap::new(),
            surfaces: None,
        };
        manager.apply_notification(&notification_with_body).await;
        assert_eq!(
            registry.get_model_profile_names("evil/model").len(),
            0,
            "untrusted producer must not be able to register a model"
        );
        assert_eq!(
            epoch.get(),
            0,
            "untrusted producer must not advance the config epoch"
        );
    }

    #[tokio::test]
    async fn test_apply_notification_applies_new_profile() {
        use crate::types::model::{ModelConfig, ProfileConfig};

        let temp_dir = tempfile::TempDir::new().unwrap();
        let bundles_dir = temp_dir.path().join("bundles");
        let models_dir = temp_dir.path().join("models");
        fs::create_dir_all(&bundles_dir).unwrap();
        fs::create_dir_all(&models_dir).unwrap();

        fs::write(
            bundles_dir.join("default.yaml"),
            r#"
name: default
priority: 10
adapters:
  - sie_server.adapters.sentence_transformer
"#,
        )
        .unwrap();

        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            &bundles_dir,
            &models_dir,
            true,
        ));

        // Pre-seed an existing config so the test doubles as a no-crash check
        // for the append-only pathway.
        let seed = ModelConfig {
            name: "test/model".to_string(),
            hf_revision: None,
            description: None,
            release_date: None,
            routing: None,
            adapter_module: None,
            default_bundle: None,
            pool: None,
            profiles: {
                let mut profiles = HashMap::new();
                profiles.insert(
                    "default".to_string(),
                    ProfileConfig {
                        kv_budget_tokens: None,
                        max_output_tokens: None,
                        grammar_profile: None,
                        chat_template_kwargs: None,
                        reasoning_effort: None,
                        adapter_path: Some(
                            "sie_server.adapters.sentence_transformer:Adapter".to_string(),
                        ),
                        max_batch_tokens: Some(4096),
                        compute_precision: None,
                        adapter_options: None,
                        extends: None,
                    },
                );
                profiles
            },
            inputs: None,
            max_sequence_length: None,
            tasks: None,
        };
        registry.add_model_config(seed).unwrap();

        let manager = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            Arc::clone(&registry),
            ConfigEpoch::new(),
        );

        let notification = ConfigNotification {
            producer_id: "sie-config".to_string(),
            bundle_id: "default".to_string(),
            epoch: 3,
            bundle_config_hash: "hash3".to_string(),
            model_id: "test/model".to_string(),
            profiles_added: vec!["fast".to_string()],
            model_config: r#"
sie_id: test/model
profiles:
  fast:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: 8192
"#
            .to_string(),
            affected_bundles: vec!["default".to_string()],
            pool: None,
            bundle_pool_config_hashes: HashMap::from([(
                "default".to_string(),
                HashMap::from([("default".to_string(), "pool-hash3".to_string())]),
            )]),
            surfaces: None,
        };

        manager.apply_notification(&notification).await;

        let mut profiles = registry.get_model_profile_names("test/model");
        profiles.sort();
        assert_eq!(profiles, vec!["default".to_string(), "fast".to_string()]);
        assert_eq!(registry.compute_bundle_config_hash("default"), "hash3");
        assert_eq!(
            registry.compute_bundle_config_hash_for_pool("default", "default"),
            "pool-hash3"
        );
    }

    #[tokio::test]
    async fn test_apply_notification_empty_body_is_noop() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let bundles_dir = temp_dir.path().join("bundles");
        let models_dir = temp_dir.path().join("models");
        fs::create_dir_all(&bundles_dir).unwrap();
        fs::create_dir_all(&models_dir).unwrap();
        fs::write(
            bundles_dir.join("default.yaml"),
            "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
        )
        .unwrap();

        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            &bundles_dir,
            &models_dir,
            true,
        ));
        let manager = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            Arc::clone(&registry),
            ConfigEpoch::new(),
        );

        let notification = ConfigNotification {
            producer_id: "sie-config".to_string(),
            bundle_id: "default".to_string(),
            epoch: 1,
            bundle_config_hash: "h".to_string(),
            model_id: "m".to_string(),
            profiles_added: vec![],
            model_config: "   \n\t".to_string(),
            affected_bundles: vec![],
            pool: None,
            bundle_pool_config_hashes: HashMap::new(),
            surfaces: None,
        };

        manager.apply_notification(&notification).await;
        assert!(registry.get_model_profile_names("m").is_empty());
    }

    #[tokio::test]
    async fn test_apply_notification_bad_yaml_is_logged_not_crash() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let bundles_dir = temp_dir.path().join("bundles");
        let models_dir = temp_dir.path().join("models");
        fs::create_dir_all(&bundles_dir).unwrap();
        fs::create_dir_all(&models_dir).unwrap();
        fs::write(
            bundles_dir.join("default.yaml"),
            "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
        )
        .unwrap();

        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            &bundles_dir,
            &models_dir,
            true,
        ));
        let manager = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            Arc::clone(&registry),
            ConfigEpoch::new(),
        );

        let notification = ConfigNotification {
            producer_id: "sie-config".to_string(),
            bundle_id: "default".to_string(),
            epoch: 1,
            bundle_config_hash: "h".to_string(),
            model_id: "malformed/model".to_string(),
            profiles_added: vec![],
            model_config: "::: not valid yaml :::".to_string(),
            affected_bundles: vec![],
            pool: None,
            bundle_pool_config_hashes: HashMap::new(),
            surfaces: None,
        };

        manager.apply_notification(&notification).await;
        assert!(registry
            .get_model_profile_names("malformed/model")
            .is_empty());
    }

    #[tokio::test]
    async fn test_apply_notification_ignores_unknown_fields() {
        let json = r#"{
            "producer_id": "sie-config",
            "bundle_id": "default",
            "epoch": 1,
            "bundle_config_hash": "x",
            "model_id": "unknown/model",
            "future_field_we_dont_know_about": 42,
            "bundle_adapters": {"default": ["sie_server.adapters.sentence_transformer"]},
            "model_config": ""
        }"#;
        let parsed: ConfigNotification = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.producer_id, "sie-config");
        assert_eq!(parsed.model_id, "unknown/model");
    }

    #[tokio::test]
    async fn test_apply_notification_advances_epoch_on_pure_bump() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let bundles_dir = temp_dir.path().join("bundles");
        let models_dir = temp_dir.path().join("models");
        fs::create_dir_all(&bundles_dir).unwrap();
        fs::create_dir_all(&models_dir).unwrap();
        fs::write(
            bundles_dir.join("default.yaml"),
            "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
        )
        .unwrap();
        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            &bundles_dir,
            &models_dir,
            true,
        ));
        let epoch = ConfigEpoch::new();
        let manager = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            Arc::clone(&registry),
            epoch.clone(),
        );

        // Empty body → treated as a pure epoch bump, counter advances.
        let notification = ConfigNotification {
            producer_id: "sie-config".to_string(),
            bundle_id: "default".to_string(),
            epoch: 42,
            bundle_config_hash: "h".to_string(),
            model_id: "m".to_string(),
            profiles_added: vec![],
            model_config: String::new(),
            affected_bundles: vec![],
            pool: None,
            bundle_pool_config_hashes: HashMap::new(),
            surfaces: None,
        };
        manager.apply_notification(&notification).await;
        assert_eq!(epoch.get(), 42);

        // A lower-epoch delta must not move the counter backward.
        let older = ConfigNotification {
            epoch: 7,
            ..notification.clone()
        };
        manager.apply_notification(&older).await;
        assert_eq!(epoch.get(), 42);
    }

    #[tokio::test]
    async fn test_apply_notification_does_not_advance_epoch_on_bad_yaml() {
        // If the notification body fails to parse, the epoch must NOT
        // advance. Otherwise the poller would treat the replica as
        // caught up and skip the re-export that would actually heal the
        // registry.
        let temp_dir = tempfile::TempDir::new().unwrap();
        let bundles_dir = temp_dir.path().join("bundles");
        let models_dir = temp_dir.path().join("models");
        fs::create_dir_all(&bundles_dir).unwrap();
        fs::create_dir_all(&models_dir).unwrap();
        fs::write(
            bundles_dir.join("default.yaml"),
            "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
        )
        .unwrap();
        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            &bundles_dir,
            &models_dir,
            true,
        ));
        let epoch = ConfigEpoch::new();
        let manager = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            Arc::clone(&registry),
            epoch.clone(),
        );

        let notification = ConfigNotification {
            producer_id: "sie-config".to_string(),
            bundle_id: "default".to_string(),
            epoch: 99,
            bundle_config_hash: "h".to_string(),
            model_id: "broken/model".to_string(),
            profiles_added: vec![],
            model_config: "::: not yaml :::".to_string(),
            affected_bundles: vec!["default".to_string()],
            pool: None,
            bundle_pool_config_hashes: HashMap::new(),
            surfaces: None,
        };
        manager.apply_notification(&notification).await;
        assert_eq!(
            epoch.get(),
            0,
            "epoch must stay at 0 so the poller still detects drift"
        );
        assert!(
            registry.get_model_profile_names("broken/model").is_empty(),
            "broken config should not leak into registry"
        );
    }

    #[tokio::test]
    async fn test_apply_notification_does_not_advance_epoch_on_registry_reject() {
        // Apply-reject branch: if `add_model_config` returns an error
        // (e.g. append-only conflict, unroutable adapter), the epoch
        // must NOT advance.
        let temp_dir = tempfile::TempDir::new().unwrap();
        let bundles_dir = temp_dir.path().join("bundles");
        let models_dir = temp_dir.path().join("models");
        fs::create_dir_all(&bundles_dir).unwrap();
        fs::create_dir_all(&models_dir).unwrap();
        fs::write(
            bundles_dir.join("default.yaml"),
            "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
        )
        .unwrap();
        let registry = Arc::new(crate::state::model_registry::ModelRegistry::new(
            &bundles_dir,
            &models_dir,
            true,
        ));
        let epoch = ConfigEpoch::new();
        let manager = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            Arc::clone(&registry),
            epoch.clone(),
        );

        // adapter_path points at a module no bundle advertises — registry
        // will reject with "Adapter(s) not in any known bundle".
        let notification = ConfigNotification {
            producer_id: "sie-config".to_string(),
            bundle_id: "default".to_string(),
            epoch: 55,
            bundle_config_hash: "h".to_string(),
            model_id: "reject/model".to_string(),
            profiles_added: vec![],
            model_config: r#"
sie_id: reject/model
profiles:
  default:
    adapter_path: unknown.module:Adapter
"#
            .to_string(),
            affected_bundles: vec!["default".to_string()],
            pool: None,
            bundle_pool_config_hashes: HashMap::new(),
            surfaces: None,
        };
        manager.apply_notification(&notification).await;
        assert_eq!(
            epoch.get(),
            0,
            "epoch must stay at 0 so the poller still detects drift"
        );
    }

    /// The epoch of a `sie-config`, and the length that each model has.
    type ConfigState = Arc<Mutex<(u64, BTreeMap<&'static str, usize>)>>;

    /// A `sie-config` whose models a test changes, with a slow export.
    struct ConfigService {
        server: MockServer,
        state: ConfigState,
        exports: Arc<AtomicUsize>,
        /// The route that answers its next request with `503`.
        fails_once: Arc<Mutex<Option<&'static str>>>,
    }

    impl ConfigService {
        const EXPORT_TIME: Duration = Duration::from_millis(600);

        fn yaml(model: &str, length: usize) -> String {
            format!(
                "sie_id: {model}\nprofiles:\n  default:\n    \
                 adapter_path: sie_server.adapters.sentence_transformer:Adapter\n    \
                 adapter_options:\n      loadtime:\n        max_seq_length: {length}\n"
            )
        }

        async fn start() -> Self {
            let server = MockServer::start().await;
            let state = ConfigState::default();
            let exports = Arc::new(AtomicUsize::new(0));
            let fails_once = Arc::new(Mutex::new(None));
            let failing = Arc::clone(&fails_once);
            Mock::given(move |request: &Request| {
                failing
                    .lock()
                    .unwrap()
                    .take_if(|route: &mut &str| *route == request.url.path())
                    .is_some()
            })
            .respond_with(ResponseTemplate::new(503))
            .with_priority(1)
            .mount(&server)
            .await;
            let bundle =
                "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n";
            let get = |route: &str| Mock::given(method("GET")).and(path(route.to_string()));
            get("/v1/configs/bundles")
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(serde_json::json!({"bundles": [{"bundle_id": "default"}]})),
                )
                .mount(&server)
                .await;
            get("/v1/configs/bundles/default")
                .respond_with(ResponseTemplate::new(200).set_body_string(bundle))
                .mount(&server)
                .await;
            let current = Arc::clone(&state);
            get("/v1/configs/epoch")
                .respond_with(move |_: &Request| {
                    let epoch = current.lock().unwrap().0;
                    ResponseTemplate::new(200)
                        .set_body_json(serde_json::json!({"epoch": epoch, "bundles_hash": "b"}))
                })
                .mount(&server)
                .await;
            let current = Arc::clone(&state);
            let count = Arc::clone(&exports);
            get("/v1/configs/export")
                .respond_with(move |_: &Request| {
                    count.fetch_add(1, Ordering::SeqCst);
                    let (epoch, models) = current.lock().unwrap().clone();
                    let models: Vec<_> = models
                        .iter()
                        .map(|(model, length)| {
                            serde_json::json!({
                                "model_id": model,
                                "raw_yaml": Self::yaml(model, *length),
                            })
                        })
                        .collect();
                    ResponseTemplate::new(200)
                        .set_delay(Self::EXPORT_TIME)
                        .set_body_json(serde_json::json!({
                            "epoch": epoch,
                            "bundle_config_hashes": {"default": format!("hash-{epoch}")},
                            "models": models,
                        }))
                })
                .mount(&server)
                .await;
            Self {
                server,
                state,
                exports,
                fails_once,
            }
        }

        /// Write a model and return the notification of that write.
        fn write(&self, model: &'static str, length: usize) -> ConfigNotification {
            let mut state = self.state.lock().unwrap();
            state.0 += 1;
            state.1.insert(model, length);
            ConfigNotification {
                producer_id: "sie-config".to_string(),
                bundle_id: "default".to_string(),
                epoch: state.0,
                bundle_config_hash: format!("hash-{}", state.0),
                model_id: model.to_string(),
                profiles_added: vec!["default".to_string()],
                model_config: Self::yaml(model, length),
                affected_bundles: vec!["default".to_string()],
                pool: None,
                bundle_pool_config_hashes: HashMap::new(),
                surfaces: None,
            }
        }

        async fn export_requested(&self, count: usize) {
            tokio::time::timeout(EARLY, async {
                while self.exports.load(Ordering::SeqCst) < count {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("the export is requested early");
        }
    }

    /// A gateway that has taken over `org/changed` in its first version, with
    /// its poller running at the regular interval.
    async fn gateway_behind(
        config: &ConfigService,
    ) -> (NatsManager, Arc<ModelRegistry>, ConfigEpoch, TempDir) {
        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join("default.yaml"),
            "name: default\npriority: 10\nadapters:\n  - sie_server.adapters.sentence_transformer\n",
        )
        .unwrap();
        let registry = Arc::new(ModelRegistry::new(dir.path(), dir.path(), true));
        let epoch = ConfigEpoch::new();
        let bundles_hash = BundlesHash::new();
        bundles_hash.store("b".to_string());
        config_poller::spawn(
            Some(&config.server.uri()),
            None,
            None,
            Arc::clone(&registry),
            epoch.clone(),
            bundles_hash,
            BundleConfigHashesHash::new(),
            config_poller::DEFAULT_POLL_INTERVAL,
        )
        .unwrap();
        let manager = NatsManager::new(
            "gw1".to_string(),
            String::new(),
            Arc::clone(&registry),
            epoch.clone(),
        );
        manager
            .apply_notification(&config.write("org/changed", 512))
            .await;
        assert_eq!(registry.compute_bundle_config_hash("default"), "hash-1");
        (manager, registry, epoch, dir)
    }

    /// Below the regular interval of 30 s, and above an early poll, its gap and
    /// a second one.
    const EARLY: Duration = Duration::from_secs(10);

    async fn wait_for_hash(registry: &ModelRegistry, hash: &str) {
        tokio::time::timeout(EARLY, async {
            while registry.compute_bundle_config_hash("default") != hash {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("the gateway does not expect {hash}"));
    }

    #[tokio::test]
    async fn a_refused_change_is_fetched_before_the_next_regular_poll() {
        let config = ConfigService::start().await;
        let (manager, registry, epoch, _dir) = gateway_behind(&config).await;

        let refused = config.write("org/changed", 1024);
        manager.apply_notification(&refused).await;
        assert_eq!(epoch.get(), 1, "the changed profile is refused");
        // The next change is refused while the slow export of this one is on
        // its way, so that export does not have it.
        config.export_requested(1).await;
        manager
            .apply_notification(&config.write("org/changed", 2048))
            .await;
        wait_for_hash(&registry, "hash-2").await;
        wait_for_hash(&registry, "hash-3").await;
        assert_eq!(epoch.get(), 3);
        assert_eq!(config.exports.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn a_failed_request_for_a_refused_change_is_repeated_early() {
        for route in ["/v1/configs/epoch", "/v1/configs/export"] {
            let config = ConfigService::start().await;
            let (manager, registry, _epoch, _dir) = gateway_behind(&config).await;
            *config.fails_once.lock().unwrap() = Some(route);
            manager
                .apply_notification(&config.write("org/changed", 1024))
                .await;
            wait_for_hash(&registry, "hash-2").await;
            assert_eq!(*config.fails_once.lock().unwrap(), None, "{route}");
        }
    }

    #[tokio::test]
    async fn an_export_that_an_accepted_change_overtakes_is_fetched_again_at_once() {
        let config = ConfigService::start().await;
        let (manager, registry, epoch, _dir) = gateway_behind(&config).await;

        manager
            .apply_notification(&config.write("org/changed", 1024))
            .await;
        config.export_requested(1).await;
        manager
            .apply_notification(&config.write("org/added", 512))
            .await;
        assert_eq!(epoch.get(), 3, "the new model is accepted");
        let changed = ConfigService::yaml("org/changed", 1024);
        tokio::time::timeout(EARLY, async {
            // Equal content is accepted, a different profile is refused.
            while registry
                .add_model_config(serde_saphyr::from_str(&changed).unwrap())
                .is_err()
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the gateway still has the old profile");
        assert!(registry.get_model_info("org/added").is_some());
        assert_eq!(config.exports.load(Ordering::SeqCst), 2);
    }
}
