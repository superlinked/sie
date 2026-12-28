//! A worker process that restarts behind a running sidecar gets its configs
//! back while `sie-config` stays at the same epoch.
//!
//! The sidecar runs in local-ingest mode, so no NATS server is needed. The
//! worker is a fake that keeps the configs it receives in memory and starts
//! empty after each restart.

mod support;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sie_server_sidecar::backend::{AdapterWorkerPool, InferenceBackend};
use sie_server_sidecar::config_restorer;
use sie_server_sidecar::config_subscriber::ConfigApplyState;
use sie_server_sidecar::ipc_client::IpcError;
use sie_server_sidecar::ipc_mux::mux_enabled;
use sie_server_sidecar::ipc_types::{
    ApplyModelConfigRequest, ProcessGenerateRequest, ReplaceModelConfigEntry,
    ReplaceModelConfigsRequest, RunBatchRequest, IPC_VERSION,
};
use sie_server_sidecar::runtime_state::RuntimeState;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::process::{Child, Command};
use tokio::sync::Notify;
use tokio::task::{JoinHandle, JoinSet};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const PING_INTERVAL: Duration = Duration::from_millis(200);
const MODEL: &str = "org/runtime-model";

#[derive(Default)]
struct Registry {
    models: BTreeSet<String>,
    pinned: BTreeSet<String>,
    /// The models held when the last pins arrived.
    models_when_pinned: BTreeSet<String>,
    replaces: usize,
    /// Calls that load or run a model.
    work: usize,
    /// Kept when a request carries no list, as the Python worker does.
    adapters: Value,
}

impl Registry {
    fn hash(&self) -> String {
        format!("{:?}{}", self.models, self.adapters)
    }

    fn reply_hash(&self, body: &Value, faults: &Faults) -> String {
        if faults.echo_hash.load(Ordering::Acquire) {
            return body["bundle_config_hash"].as_str().unwrap().to_string();
        }
        self.hash()
    }

    fn set_adapters(&mut self, body: &Value) {
        if !body["bundle_adapters"].is_null() {
            self.adapters = body["bundle_adapters"].clone();
        }
    }
}

/// Faults a test can switch on.
#[derive(Default)]
struct Faults {
    /// Number of `ReplaceModelConfigs` calls answered by closing the socket.
    drop_replaces: Mutex<usize>,
    /// Become a new, empty process just before the next `ApplyModelConfig`.
    restart_on_apply: AtomicBool,
    /// Close the connection on this many `ApplyModelConfig` calls.
    drop_applies: Mutex<usize>,
    /// Answer config calls with the hash of the request.
    echo_hash: AtomicBool,
    /// Do not answer pings while this is set.
    hang_pings: AtomicBool,
    /// Notified when a ping arrives that is not answered.
    ping_held: Notify,
    /// Set `hang_pings` at the next `ReplaceModelConfigs`.
    hang_pings_after_replace: AtomicBool,
    /// Close the connection on this many `SetPinnedModels` calls.
    drop_pins: Mutex<usize>,
    /// Report these models as unsupported after a `ReplaceModelConfigs`.
    unsupported: Mutex<Vec<String>>,
}

struct FakeWorker {
    socket: PathBuf,
    reports_instance: bool,
    starts: usize,
    registry: Arc<Mutex<Registry>>,
    faults: Arc<Faults>,
    server: Option<JoinHandle<()>>,
}

impl FakeWorker {
    fn start(socket: PathBuf, reports_instance: bool) -> Self {
        let mut worker = Self {
            socket,
            reports_instance,
            starts: 0,
            registry: Arc::default(),
            faults: Arc::default(),
            server: None,
        };
        worker.boot();
        worker
    }

    fn boot(&mut self) {
        self.starts += 1;
        self.registry = Arc::default();
        let _ = std::fs::remove_file(&self.socket);
        let listener = UnixListener::bind(&self.socket).expect("bind fake worker socket");
        let registry = Arc::clone(&self.registry);
        let faults = Arc::clone(&self.faults);
        let instance = if self.reports_instance {
            format!("{}#{}", self.socket.display(), self.starts)
        } else {
            String::new()
        };
        let instance = Arc::new(Mutex::new(instance));
        self.server = Some(tokio::spawn(async move {
            let mut connections = JoinSet::new();
            while let Ok((stream, _)) = listener.accept().await {
                connections.spawn(serve(
                    stream,
                    Arc::clone(&instance),
                    Arc::clone(&registry),
                    Arc::clone(&faults),
                ));
            }
        }));
    }

    /// Like SIGKILL: every connection closes and the socket file stays.
    async fn kill(&mut self) {
        let server = self.server.take().expect("fake worker is running");
        server.abort();
        let _ = server.await;
    }

    fn models(&self) -> Vec<String> {
        let registry = self.registry.lock().unwrap();
        registry.models.iter().cloned().collect()
    }

    fn pinned(&self) -> Vec<String> {
        let registry = self.registry.lock().unwrap();
        registry.pinned.iter().cloned().collect()
    }

    fn work(&self) -> usize {
        self.registry.lock().unwrap().work
    }

    fn replaces(&self) -> usize {
        self.registry.lock().unwrap().replaces
    }
}

#[derive(serde::Deserialize)]
struct RequestHead {
    method: String,
    request_id: String,
}

async fn serve(
    mut stream: UnixStream,
    instance: Arc<Mutex<String>>,
    registry: Arc<Mutex<Registry>>,
    faults: Arc<Faults>,
) {
    loop {
        let mut length = [0_u8; 4];
        if stream.read_exact(&mut length).await.is_err() {
            return;
        }
        let mut frame = vec![0_u8; u32::from_be_bytes(length) as usize];
        if stream.read_exact(&mut frame).await.is_err() {
            return;
        }
        let head: RequestHead = rmp_serde::from_slice(&frame).expect("decode IPC request");
        let request: Value = match head.method.as_str() {
            // Its body holds raw bytes, which JSON cannot.
            "ProcessGenerate" => Value::Null,
            _ => rmp_serde::from_slice(&frame).expect("decode IPC request"),
        };
        let body = &request["body"];
        if head.method == "Ping" && faults.hang_pings.load(Ordering::Acquire) {
            faults.ping_held.notify_one();
        }
        while head.method == "Ping" && faults.hang_pings.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let response = match head.method.as_str() {
            "Ping" => json!({
                "timestamp_ms": 0.0,
                "worker_id": "fake",
                "ready": true,
                "runtime_instance_id": *instance.lock().unwrap(),
            }),
            "WorkerCapabilities" => json!({}),
            "ReplaceModelConfigs" => {
                {
                    let mut drops = faults.drop_replaces.lock().unwrap();
                    if *drops > 0 {
                        *drops -= 1;
                        return;
                    }
                }
                if faults
                    .hang_pings_after_replace
                    .swap(false, Ordering::AcqRel)
                {
                    faults.hang_pings.store(true, Ordering::Release);
                }
                let mut registry = registry.lock().unwrap();
                registry.replaces += 1;
                registry.set_adapters(body);
                registry.models = body["models"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|model| model["model_id"].as_str().unwrap().to_string())
                    .collect();
                json!({
                    "applied": true,
                    "bundle_config_hash": registry.reply_hash(body, &faults),
                    "applied_models": registry.models,
                    "unsupported_models": *faults.unsupported.lock().unwrap(),
                })
            }
            "ApplyModelConfig" => {
                {
                    let mut drops = faults.drop_applies.lock().unwrap();
                    if *drops > 0 {
                        *drops -= 1;
                        return;
                    }
                }
                let mut registry = registry.lock().unwrap();
                if faults.restart_on_apply.swap(false, Ordering::AcqRel) {
                    *registry = Registry::default();
                    instance.lock().unwrap().push_str("-replaced");
                }
                registry.set_adapters(body);
                // A rejected delta leaves the model's earlier config in place.
                if !body["model_config"].as_str().unwrap().contains("rejected") {
                    let model = body["model_id"].as_str().unwrap().to_string();
                    registry.models.insert(model);
                }
                json!({"applied": true, "bundle_config_hash": registry.reply_hash(body, &faults)})
            }
            "EnsureModelReady" => {
                registry.lock().unwrap().work += 1;
                json!({"state": "ready"})
            }
            "RunBatch" => {
                registry.lock().unwrap().work += 1;
                json!({"outcomes": []})
            }
            "ProcessGenerate" => {
                registry.lock().unwrap().work += 1;
                json!({"kind": "done"})
            }
            "SetPinnedModels" => {
                {
                    let mut drops = faults.drop_pins.lock().unwrap();
                    if *drops > 0 {
                        *drops -= 1;
                        return;
                    }
                }
                let mut registry = registry.lock().unwrap();
                registry.models_when_pinned = registry.models.clone();
                registry.pinned = body["models"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|model| model.as_str().unwrap().to_string())
                    .collect();
                json!({"applied": true, "pinned_count": registry.pinned.len()})
            }
            other => panic!("unexpected IPC method {other}"),
        };
        let payload = rmp_serde::to_vec_named(&json!({
            "version": IPC_VERSION,
            "request_id": head.request_id,
            "ok": true,
            "error": null,
            "body": response,
        }))
        .unwrap();
        let mut frame = (payload.len() as u32).to_be_bytes().to_vec();
        frame.extend(payload);
        if stream.write_all(&frame).await.is_err() {
            return;
        }
    }
}

async fn wait_for(what: &str, mut done: impl FnMut() -> bool) -> Duration {
    let started = Instant::now();
    while !done() {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "timed out waiting until {what}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    started.elapsed()
}

async fn wait_for_heartbeats(pool: &AdapterWorkerPool, what: &str, done: impl Fn() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "timed out waiting until {what}"
        );
        pool.ping_all(0.0).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn socket_dir() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("siewr-")
        .tempdir_in("/tmp")
        .expect("create short socket dir")
}

/// `sie-config` at a constant epoch, serving one model that is not in the image.
async fn config_service() -> MockServer {
    config_service_at(Arc::new(AtomicU64::new(7))).await
}

/// The same content at an epoch that a test can raise, as an alias change does.
async fn config_service_at(epoch: Arc<AtomicU64>) -> MockServer {
    let server = MockServer::start().await;
    let current = Arc::clone(&epoch);
    Mock::given(method("GET"))
        .and(path("/v1/configs/epoch"))
        .respond_with(move |_: &Request| {
            ResponseTemplate::new(200).set_body_json(json!({
                "epoch": current.load(Ordering::Acquire),
                "bundle_config_hashes_hash": "unchanged",
            }))
        })
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/configs/export"))
        .respond_with(move |_: &Request| {
            ResponseTemplate::new(200).set_body_json(json!({
                "epoch": epoch.load(Ordering::Acquire),
                "models": [{
                    "model_id": MODEL,
                    "raw_yaml": format!("sie_id: {MODEL}\n"),
                    "affected_bundles": ["default"],
                }],
            }))
        })
        .mount(&server)
        .await;
    server
}

async fn wait_for_exports(config: &MockServer, count: usize) {
    let started = Instant::now();
    loop {
        let requests = config.received_requests().await.unwrap();
        let exports = requests
            .iter()
            .filter(|request| request.url.path() == "/v1/configs/export")
            .count();
        if exports >= count {
            return;
        }
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "timed out waiting for export {count}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

struct Sidecar {
    _child: Child,
    readyz: String,
}

impl Sidecar {
    async fn spawn(dir: &Path, sockets: &[PathBuf], config_url: &str) -> Self {
        let sockets: Vec<&str> = sockets.iter().map(|path| path.to_str().unwrap()).collect();
        let mut command = Command::new(env!("CARGO_BIN_EXE_sie-server-sidecar"));
        command
            .env("SIE_SIDECAR_INGEST", "local")
            .env("SIE_SIDECAR_LOCAL_SOCKET", dir.join("local.sock"))
            .env("SIE_POOL", "default")
            .env("SIE_MACHINE_PROFILE", "cpu")
            .env("SIE_BUNDLE", "default")
            .env("SIE_IPC_SOCKET_PATHS", sockets.join(","))
            .env("SIE_CONFIG_SERVICE_URL", config_url)
            .env("NO_PROXY", "127.0.0.1")
            .env("SIE_WORKER_CONFIG_POLL_INTERVAL_MS", "200")
            .env("SIE_WORKER_ID", "restart-worker")
            .env(
                "SIE_WORKER_PING_INTERVAL_MS",
                PING_INTERVAL.as_millis().to_string(),
            )
            .env("RUST_LOG", "info")
            .env_remove("SIE_NATS_URL")
            .stderr(Stdio::inherit())
            .kill_on_drop(true);
        let (child, port) = support::spawn_sidecar(command).await;
        Self {
            _child: child,
            readyz: format!("http://127.0.0.1:{port}/readyz"),
        }
    }

    async fn wait_until_ready(&self, ready: bool) {
        // The sidecar is local, so HTTP_PROXY must not apply.
        let http = reqwest::Client::builder().no_proxy().build();
        let http = http.expect("HTTP client");
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let response = http.get(&self.readyz).send().await;
            if response.is_ok_and(|response| response.status().is_success() == ready) {
                return;
            }
            assert!(Instant::now() < deadline, "/readyz never became {ready}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

#[tokio::test]
async fn restarted_worker_gets_its_configs_back_at_an_unchanged_epoch() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let config = config_service().await;
    let mut worker = FakeWorker::start(socket.clone(), true);
    let sidecar = Sidecar::spawn(dir.path(), &[socket], &config.uri()).await;
    wait_for("the startup export is applied", || {
        worker.models() == [MODEL]
    })
    .await;
    sidecar.wait_until_ready(true).await;

    worker.kill().await;
    sidecar.wait_until_ready(false).await;
    worker.boot();
    let elapsed = wait_for("the restarted worker has the configs", || {
        worker.models() == [MODEL]
    })
    .await;
    eprintln!("configs restored {elapsed:?} after the worker came back");
    sidecar.wait_until_ready(true).await;

    // sie-config may be down when the worker restarts.
    worker.kill().await;
    sidecar.wait_until_ready(false).await;
    drop(config);
    worker.boot();
    wait_for("the configs are restored without sie-config", || {
        worker.models() == [MODEL]
    })
    .await;
    sidecar.wait_until_ready(true).await;
}

/// An epoch increase without a config change sends the worker nothing, so it
/// must not take the place of the restore, or undo it.
#[tokio::test]
async fn restarted_worker_keeps_its_configs_when_only_the_epoch_changes() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let epoch = Arc::new(AtomicU64::new(7));
    let config = config_service_at(Arc::clone(&epoch)).await;
    let mut worker = FakeWorker::start(socket.clone(), true);
    let _sidecar = Sidecar::spawn(dir.path(), &[socket], &config.uri()).await;
    wait_for("the startup export is applied", || {
        worker.models() == [MODEL]
    })
    .await;
    wait_for_exports(&config, 1).await;

    // The worker restarts, then the epoch changes.
    worker.kill().await;
    worker.boot();
    wait_for("the restarted worker has the configs", || {
        worker.models() == [MODEL]
    })
    .await;
    epoch.store(8, Ordering::Release);
    wait_for_exports(&config, 2).await;
    tokio::time::sleep(PING_INTERVAL * 3).await;
    assert_eq!(worker.models(), [MODEL]);
    assert_eq!(worker.replaces(), 1, "the configs were sent again");

    // The epoch changes while the worker is down.
    worker.kill().await;
    epoch.store(9, Ordering::Release);
    wait_for_exports(&config, 3).await;
    worker.boot();
    wait_for(
        "the worker has the configs after the second restart",
        || worker.models() == [MODEL],
    )
    .await;
    tokio::time::sleep(PING_INTERVAL * 3).await;
    assert_eq!(worker.replaces(), 1, "the configs were sent again");
}

#[tokio::test]
async fn only_the_restarted_child_is_configured_again() {
    let dir = socket_dir();
    let sockets = [dir.path().join("ipc-0.sock"), dir.path().join("ipc-1.sock")];
    let config = config_service().await;
    let sibling = FakeWorker::start(sockets[0].clone(), true);
    let mut worker = FakeWorker::start(sockets[1].clone(), true);
    let _sidecar = Sidecar::spawn(dir.path(), &sockets, &config.uri()).await;
    wait_for("the startup export is applied", || {
        sibling.models() == [MODEL] && worker.models() == [MODEL]
    })
    .await;
    let sibling_replaces = sibling.replaces();

    worker.kill().await;
    worker.boot();
    wait_for("the restarted child has the configs", || {
        worker.models() == [MODEL]
    })
    .await;
    assert_eq!(sibling.replaces(), sibling_replaces);
}

fn pool(sockets: &[PathBuf]) -> Arc<AdapterWorkerPool> {
    AdapterWorkerPool::new(sockets, 1, 5, 5, Arc::new(RuntimeState::new()))
}

fn export(models: &[&str]) -> ReplaceModelConfigsRequest {
    ReplaceModelConfigsRequest {
        bundle_id: "default".into(),
        epoch: 7,
        bundle_config_hash: String::new(),
        models: models
            .iter()
            .map(|model| ReplaceModelConfigEntry {
                model_id: (*model).into(),
                model_config: format!("sie_id: {model}\n"),
            })
            .collect(),
        bundle_adapters: None,
    }
}

fn delta(model: &str) -> ApplyModelConfigRequest {
    ApplyModelConfigRequest {
        bundle_id: "default".into(),
        model_id: model.into(),
        epoch: 8,
        bundle_config_hash: String::new(),
        profiles_added: Vec::new(),
        model_config: format!("sie_id: {model}\n"),
        bundle_adapters: None,
    }
}

#[tokio::test]
async fn restore_covers_the_export_later_deltas_and_pins() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();
    pool.apply_model_config(delta("b")).await.unwrap();
    pool.set_pinned_models(vec!["b".into()]).await.unwrap();
    let pinned_revision = pool.pinned_assignment_revision();

    worker.kill().await;
    worker.boot();
    pool.ping_all(0.0).await;
    assert_eq!(pool.ready_child_count(), 0, "ready without its configs");
    assert_ne!(pool.pinned_assignment_revision(), pinned_revision);

    pool.restore_replaced_children().await;
    assert_eq!(worker.models(), ["a", "b"]);
    assert_eq!(worker.pinned(), ["b"]);
    pool.ping_all(0.0).await;
    assert_eq!(pool.ready_child_count(), 1);
    pool.restore_replaced_children().await;
    assert_eq!(worker.replaces(), 1, "restored more than once");
}

#[tokio::test]
async fn delta_reaching_a_replaced_worker_first_is_applied_on_top_of_its_lost_configs() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();
    pool.set_pinned_models(vec!["a".into()]).await.unwrap();

    worker.kill().await;
    worker.boot();
    pool.apply_model_config(delta("b")).await.unwrap();
    assert_eq!(worker.models(), ["a", "b"]);
    assert_eq!(worker.pinned(), ["a"]);
    assert_eq!(
        worker.registry.lock().unwrap().models_when_pinned.len(),
        2,
        "pins start a load that the delta would wait for"
    );
    assert_eq!(pool.ready_child_count(), 1);

    worker.kill().await;
    worker.boot();
    pool.ping_all(0.0).await;
    pool.restore_replaced_children().await;
    assert_eq!(worker.models(), ["a", "b"]);
}

#[tokio::test]
async fn restore_keeps_the_delta_that_a_later_rejected_one_left_in_place() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();
    pool.apply_model_config(delta("b")).await.unwrap();
    let mut rejected = delta("b");
    rejected.model_config.push_str("rejected: true\n");
    pool.apply_model_config(rejected).await.unwrap();

    worker.kill().await;
    worker.boot();
    pool.ping_all(0.0).await;
    pool.restore_replaced_children().await;
    assert_eq!(worker.models(), ["a", "b"]);
}

#[tokio::test]
async fn worker_replaced_during_a_restore_is_not_ready_until_the_next_one() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    // Like the Candle worker, whose hash does not show that configs are missing.
    worker.faults.echo_hash.store(true, Ordering::Release);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();
    pool.apply_model_config(delta("b")).await.unwrap();

    worker.kill().await;
    worker.boot();
    pool.ping_all(0.0).await;
    worker
        .faults
        .restart_on_apply
        .store(true, Ordering::Release);
    pool.restore_replaced_children().await;
    assert_eq!(worker.models(), ["b"]);
    assert_eq!(pool.ready_child_count(), 0, "ready without its configs");
    pool.restore_replaced_children().await;
    assert_eq!(worker.models(), ["a", "b"]);
    assert_eq!(pool.ready_child_count(), 1);
}

#[tokio::test]
async fn restore_is_not_complete_until_the_worker_answers_after_it() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();

    worker.kill().await;
    worker.boot();
    pool.ping_all(0.0).await;
    let faults = Arc::clone(&worker.faults);
    faults
        .hang_pings_after_replace
        .store(true, Ordering::Release);
    pool.restore_replaced_children().await;
    assert_eq!(worker.replaces(), 1);
    assert_eq!(pool.ready_child_count(), 0);

    faults.hang_pings.store(false, Ordering::Release);
    pool.ping_all(0.0).await;
    pool.restore_replaced_children().await;
    assert_eq!(pool.ready_child_count(), 1);
}

#[tokio::test]
async fn slow_answer_after_a_restore_does_not_repeat_it() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();

    worker.kill().await;
    worker.boot();
    pool.ping_all(0.0).await;
    let faults = Arc::clone(&worker.faults);
    faults
        .hang_pings_after_replace
        .store(true, Ordering::Release);
    tokio::join!(pool.restore_replaced_children(), async {
        faults.ping_held.notified().await;
        // Longer than the limit for a ping before an apply.
        tokio::time::sleep(Duration::from_millis(2500)).await;
        faults.hang_pings.store(false, Ordering::Release);
    });
    assert_eq!(pool.ready_child_count(), 1);
    assert_eq!(worker.replaces(), 1);
}

#[tokio::test]
async fn replaced_worker_gets_no_inference_or_pins_before_its_configs() {
    if mux_enabled() {
        return; // Relies on pooled connections.
    }
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();

    worker.kill().await;
    pool.ping_all(0.0).await;
    worker.boot();
    for what in ["before a ping saw the new process", "before the restore"] {
        let error = pool
            .ensure_model_ready_on_placed_child("a")
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("not restored yet"),
            "{what}: {error}"
        );
        assert_eq!(worker.work(), 0, "{what}");
        // Pins start a load too.
        pool.set_pinned_models(vec!["a".into()]).await.unwrap_err();
        assert!(worker.pinned().is_empty(), "{what}");
        assert_eq!(pool.ready_child_count(), 0, "{what}");
        pool.ping_all(0.0).await;
    }
}

fn batch() -> RunBatchRequest {
    RunBatchRequest {
        model_id: "a".into(),
        batch_id: 1,
        lora_key: String::new(),
        total_cost: 1,
        items: Vec::new(),
        accepts_batched_f16_multivectors: true,
    }
}

#[tokio::test]
async fn work_does_not_reach_a_process_that_no_heartbeat_has_seen() {
    if mux_enabled() {
        return; // Relies on pooled connections.
    }
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    let generate = || ProcessGenerateRequest {
        model_id: "a".into(),
        work_item_msgpack: Vec::new(),
    };
    pool.replace_model_configs(export(&["a"])).await.unwrap();
    pool.run_batch(batch()).await.unwrap();
    pool.process_generate(generate(), |_| async { Ok(()) })
        .await
        .unwrap();
    assert_eq!(worker.work(), 2);

    worker.kill().await;
    worker.boot();
    let refused = [
        pool.run_batch(batch()).await.unwrap_err().to_string(),
        pool.ensure_model_ready_on_placed_child("a")
            .await
            .unwrap_err()
            .to_string(),
        pool.process_generate(generate(), |_| async { Ok(()) })
            .await
            .unwrap_err()
            .to_string(),
        pool.set_pinned_models(vec!["a".into()])
            .await
            .unwrap_err()
            .to_string(),
    ];
    for error in refused {
        assert!(error.contains("not restored yet"), "{error}");
    }
    assert_eq!(worker.work(), 0);
    assert!(worker.pinned().is_empty());

    pool.ping_all(0.0).await;
    pool.restore_replaced_children().await;
    pool.run_batch(batch()).await.unwrap();
    assert_eq!(worker.work(), 1);
}

#[tokio::test]
async fn batch_waiting_for_a_connection_does_not_reach_a_replaced_process() {
    if mux_enabled() {
        return; // Relies on pooled connections.
    }
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();

    // The heartbeat holds the only connection and the batch waits for it.
    worker.faults.hang_pings.store(true, Ordering::Release);
    let mut heartbeat = std::pin::pin!(pool.ping_all(0.0));
    let mut waiting = std::pin::pin!(pool.run_batch(batch()));
    let wait = Duration::from_millis(100);
    assert!(tokio::time::timeout(wait, &mut heartbeat).await.is_err());
    assert!(tokio::time::timeout(wait, &mut waiting).await.is_err());

    worker.kill().await;
    worker.faults.hang_pings.store(false, Ordering::Release);
    worker.boot();
    let (_, result) = tokio::join!(heartbeat, waiting);
    let error = result.unwrap_err().to_string();
    assert!(error.contains("not restored yet"), "{error}");
    assert_eq!(worker.work(), 0);
}

#[tokio::test]
async fn heartbeat_retries_pins_that_failed_after_a_restore() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();
    pool.set_pinned_models(vec!["a".into()]).await.unwrap();
    let state = Arc::new(ConfigApplyState::new(String::new()));
    let restorer = config_restorer::spawn(Arc::clone(&pool), state);

    worker.kill().await;
    // The IPC client repeats a call once after a closed connection.
    *worker.faults.drop_pins.lock().unwrap() = 2;
    worker.boot();
    pool.ping_all(0.0).await;
    let faults = Arc::clone(&worker.faults);
    wait_for("the first push failed", || {
        *faults.drop_pins.lock().unwrap() == 0
    })
    .await;
    assert_eq!(worker.models(), ["a"]);
    assert!(worker.pinned().is_empty());

    wait_for_heartbeats(&pool, "the pins are back", || worker.pinned() == ["a"]).await;
    assert_eq!(worker.replaces(), 1, "the configs were sent again");
    restorer.abort();
}

#[tokio::test]
async fn sibling_of_a_replaced_worker_still_gets_pins() {
    let dir = socket_dir();
    let sockets = [dir.path().join("ipc-0.sock"), dir.path().join("ipc-1.sock")];
    let mut worker = FakeWorker::start(sockets[0].clone(), true);
    let sibling = FakeWorker::start(sockets[1].clone(), true);
    let pool = pool(&sockets);
    pool.replace_model_configs(export(&["a"])).await.unwrap();

    worker.kill().await;
    worker.boot();
    pool.ping_all(0.0).await;
    pool.set_pinned_models(vec!["a".into()]).await.unwrap_err();
    assert!(worker.pinned().is_empty());
    assert_eq!(sibling.pinned(), ["a"]);
}

#[tokio::test]
async fn pins_return_when_the_delta_after_a_restore_needs_a_retry() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();
    pool.set_pinned_models(vec!["a".into()]).await.unwrap();

    worker.kill().await;
    // The IPC client repeats a call once after a closed connection.
    *worker.faults.drop_applies.lock().unwrap() = 2;
    worker.boot();
    pool.apply_model_config(delta("b")).await.unwrap_err();
    assert_eq!(worker.models(), ["a"]);
    pool.apply_model_config(delta("b")).await.unwrap();
    assert_eq!(worker.models(), ["a", "b"]);
    assert_eq!(worker.pinned(), ["a"]);
}

#[tokio::test]
async fn delta_succeeds_on_a_worker_that_is_slow_to_answer_pings() {
    if mux_enabled() {
        return; // Relies on pooled connections.
    }
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();

    worker.faults.hang_pings.store(true, Ordering::Release);
    pool.apply_model_config(delta("b")).await.unwrap();
    assert_eq!(worker.models(), ["a", "b"]);
}

#[tokio::test]
async fn worker_replaced_during_a_delta_fails_the_apply_and_the_retry_restores_it() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();

    // The replacement answers the delta before any ping.
    worker
        .faults
        .restart_on_apply
        .store(true, Ordering::Release);
    let error = pool.apply_model_config(delta("b")).await.unwrap_err();
    assert!(matches!(error, IpcError::Io(_)), "not retried: {error}");
    assert_eq!(worker.models(), ["b"]);

    pool.apply_model_config(delta("b")).await.unwrap();
    assert_eq!(worker.models(), ["a", "b"]);
    worker.kill().await;
    worker.boot();
    pool.ping_all(0.0).await;
    pool.restore_replaced_children().await;
    assert_eq!(worker.models(), ["a", "b"]);
    assert_eq!(pool.ready_child_count(), 1);
}

#[tokio::test]
async fn replaced_worker_gets_an_adapter_list_that_the_last_export_omitted() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    let mut scoped = export(&["a"]);
    scoped.bundle_adapters = Some(vec!["pkg.adapter".into()]);
    pool.replace_model_configs(scoped).await.unwrap();
    pool.replace_model_configs(export(&["a"])).await.unwrap();

    worker.kill().await;
    worker.boot();
    pool.ping_all(0.0).await;
    pool.restore_replaced_children().await;
    assert_eq!(worker.models(), ["a"]);
    assert_eq!(pool.ready_child_count(), 1);

    // The next export can also reach the new process before a restore.
    worker.kill().await;
    worker.boot();
    pool.replace_model_configs(export(&["a"])).await.unwrap();
    assert_eq!(
        worker.registry.lock().unwrap().adapters,
        json!(["pkg.adapter"])
    );
}

#[tokio::test]
async fn restore_is_retried_when_the_worker_dies_during_it() {
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), true);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();
    let state = Arc::new(ConfigApplyState::new(String::new()));
    let restorer = config_restorer::spawn(Arc::clone(&pool), state);

    worker.kill().await;
    // The IPC client repeats a call once after a closed connection.
    *worker.faults.drop_replaces.lock().unwrap() = 2;
    worker.boot();
    pool.ping_all(0.0).await;
    let faults = Arc::clone(&worker.faults);
    wait_for("the first restore failed", || {
        *faults.drop_replaces.lock().unwrap() == 0
    })
    .await;
    worker.kill().await;
    worker.boot();
    assert!(worker.models().is_empty());

    pool.ping_all(0.0).await;
    wait_for("the second restore succeeded", || worker.models() == ["a"]).await;
    restorer.abort();
}

#[tokio::test]
async fn restore_replaces_what_the_previous_process_could_not_serve() {
    let dir = socket_dir();
    let sockets = [dir.path().join("ipc-0.sock"), dir.path().join("ipc-1.sock")];
    let sibling = FakeWorker::start(sockets[0].clone(), true);
    let mut worker = FakeWorker::start(sockets[1].clone(), true);
    *sibling.faults.unsupported.lock().unwrap() = vec!["a".into()];
    *worker.faults.unsupported.lock().unwrap() = vec!["b".into()];
    let pool = pool(&sockets);
    pool.replace_model_configs(export(&["a", "b"]))
        .await
        .unwrap();
    let state = Arc::new(ConfigApplyState::new(String::new()));
    let unsupported = state.unsupported_models();
    let restorer = config_restorer::spawn(Arc::clone(&pool), state);

    worker.kill().await;
    worker.boot();
    pool.ping_all(0.0).await;
    wait_for("both children's models are listed", || {
        *unsupported.read().unwrap() == ["a", "b"]
    })
    .await;

    worker.kill().await;
    worker.faults.unsupported.lock().unwrap().clear();
    worker.boot();
    pool.ping_all(0.0).await;
    wait_for("only the sibling's model is listed", || {
        *unsupported.read().unwrap() == ["a"]
    })
    .await;
    restorer.abort();
}

#[tokio::test]
async fn broken_connection_identifies_a_restart_of_a_worker_that_reports_no_instance() {
    if mux_enabled() {
        return; // Relies on pooled connections.
    }
    let dir = socket_dir();
    let socket = dir.path().join("ipc.sock");
    let mut worker = FakeWorker::start(socket.clone(), false);
    let pool = pool(&[socket]);
    pool.replace_model_configs(export(&["a"])).await.unwrap();
    pool.ping_all(0.0).await;
    assert_eq!(pool.ready_child_count(), 1);

    for ping_while_down in [true, false] {
        worker.kill().await;
        if ping_while_down {
            pool.ping_all(0.0).await;
        }
        worker.boot();
        pool.ping_all(0.0).await;
        assert_eq!(pool.ready_child_count(), 0, "ready without its configs");
        pool.restore_replaced_children().await;
        assert_eq!(worker.models(), ["a"]);
        assert_eq!(pool.ready_child_count(), 1);
    }
}
