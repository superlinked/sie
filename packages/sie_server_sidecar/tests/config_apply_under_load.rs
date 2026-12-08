//! Work that arrives while the sidecar takes over a new config epoch is served
//! without a refusal.
//!
//! A refused group comes back only after the NAK delay (5 s by default), so a
//! refusal shows as a slow request. The sidecar runs in local-ingest mode
//! against a fake worker whose config replace is slow.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use sie_server_sidecar::ipc_types::IPC_VERSION;
use sie_server_sidecar::work_types::{WorkItem, WorkResult};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::process::{Child, Command};
use tokio::task::JoinSet;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const MODEL: &str = "org/model";
const REPLACE_TIME: Duration = Duration::from_millis(500);
/// Above the replace time and below the NAK delay.
const MAX_LATENCY: Duration = Duration::from_secs(3);

#[derive(Default)]
struct FakeWorker {
    replaces: AtomicUsize,
    finished_replaces: AtomicUsize,
}

impl FakeWorker {
    fn start(socket: &Path) -> Arc<Self> {
        let worker = Arc::new(Self::default());
        let listener = UnixListener::bind(socket).expect("bind fake worker socket");
        let shared = Arc::clone(&worker);
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(serve(stream, Arc::clone(&shared)));
            }
        });
        worker
    }
}

async fn serve(mut stream: UnixStream, worker: Arc<FakeWorker>) {
    loop {
        let mut length = [0_u8; 4];
        if stream.read_exact(&mut length).await.is_err() {
            return;
        }
        let mut frame = vec![0_u8; u32::from_be_bytes(length) as usize];
        if stream.read_exact(&mut frame).await.is_err() {
            return;
        }
        let request: rmpv::Value = rmp_serde::from_slice(&frame).expect("decode IPC request");
        let body = &request["body"];
        let response = match request["method"].as_str().unwrap() {
            "Ping" => json!({"timestamp_ms": 0.0, "worker_id": "fake", "ready": true}),
            "EnsureModelReady" => json!({"state": "ready"}),
            "ReplaceModelConfigs" => {
                worker.replaces.fetch_add(1, Ordering::AcqRel);
                tokio::time::sleep(REPLACE_TIME).await;
                worker.finished_replaces.fetch_add(1, Ordering::AcqRel);
                json!({"applied": true, "bundle_config_hash": "", "applied_models": [MODEL]})
            }
            "RunBatch" | "ProcessEncodeBatch" => {
                let outcomes: Vec<Value> = body["items"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|item| {
                        let item = if item["encode"].is_map() {
                            &item["encode"]
                        } else {
                            item
                        };
                        json!({
                            "work_item_id": item["work_item_id"].as_str().unwrap(),
                            "request_id": item["request_id"].as_str().unwrap(),
                            "item_index": item["item_index"].as_u64().unwrap(),
                            "disposition": "publish_and_ack",
                        })
                    })
                    .collect();
                json!({"outcomes": outcomes})
            }
            _ => json!({}),
        };
        let payload = rmp_serde::to_vec_named(&json!({
            "version": IPC_VERSION,
            "request_id": request["request_id"].as_str().unwrap(),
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

/// `sie-config` whose epoch and model config a test can change.
struct ConfigService {
    server: MockServer,
    epoch: Arc<AtomicU64>,
    model_config: Arc<Mutex<String>>,
}

impl ConfigService {
    async fn start() -> Self {
        let server = MockServer::start().await;
        let epoch = Arc::new(AtomicU64::new(7));
        let model_config = Arc::new(Mutex::new(format!("sie_id: {MODEL}\n")));
        let current = Arc::clone(&epoch);
        Mock::given(method("GET"))
            .and(path("/v1/configs/epoch"))
            .respond_with(move |_: &Request| {
                ResponseTemplate::new(200)
                    .set_body_json(json!({"epoch": current.load(Ordering::Acquire)}))
            })
            .mount(&server)
            .await;
        let current = Arc::clone(&epoch);
        let config = Arc::clone(&model_config);
        Mock::given(method("GET"))
            .and(path("/v1/configs/export"))
            .respond_with(move |_: &Request| {
                ResponseTemplate::new(200).set_body_json(json!({
                    "epoch": current.load(Ordering::Acquire),
                    "models": [{
                        "model_id": MODEL,
                        "raw_yaml": *config.lock().unwrap(),
                        "affected_bundles": ["default"],
                    }],
                }))
            })
            .mount(&server)
            .await;
        Self {
            server,
            epoch,
            model_config,
        }
    }

    async fn exports(&self) -> usize {
        let requests = self.server.received_requests().await.unwrap();
        requests
            .iter()
            .filter(|request| request.url.path() == "/v1/configs/export")
            .count()
    }
}

struct Sidecar {
    _child: Child,
    ingest: PathBuf,
}

impl Sidecar {
    fn spawn(dir: &Path, ipc: &Path, config_url: &str) -> Self {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let ingest = dir.join("ingest.sock");
        let child = Command::new(env!("CARGO_BIN_EXE_sie-server-sidecar"))
            .env("SIE_SIDECAR_INGEST", "local")
            .env("SIE_SIDECAR_LOCAL_SOCKET", &ingest)
            .env("SIE_POOL", "default")
            .env("SIE_MACHINE_PROFILE", "l4")
            .env("SIE_BUNDLE", "default")
            .env("SIE_IPC_SOCKET_PATH", ipc)
            .env("SIE_CONFIG_SERVICE_URL", config_url)
            .env("SIE_WORKER_CONFIG_POLL_INTERVAL_MS", "200")
            .env("SIE_WORKER_PROBE_PORT", port.to_string())
            .env("SIE_WORKER_ID", "apply-worker")
            .env("RUST_LOG", "info")
            .env_remove("SIE_NATS_URL")
            .env_remove("SIE_NAK_DELAY_S")
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn sie-server-sidecar");
        Self {
            _child: child,
            ingest,
        }
    }
}

async fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting until {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn publish_work(request_id: &str) -> rmpv::Value {
    let item: WorkItem = serde_json::from_value(json!({
        "work_item_id": format!("{request_id}.0"),
        "request_id": request_id,
        "item_index": 0,
        "total_items": 1,
        "operation": "encode",
        "model_id": MODEL,
        "profile_id": "default",
        "engine": "",
        "pool_name": "default",
        "admission_pool": "default",
        "machine_profile": "l4",
        "item": {"text": "hello"},
        "output_types": ["dense"],
        "bundle_config_hash": "",
        "router_id": "test",
        "reply_subject": "",
        "timestamp": 0.0,
    }))
    .expect("build work item");
    let items = rmp_serde::to_vec_named(&[item]).unwrap();
    let params = rmp_serde::to_vec_named(&json!({})).unwrap();
    let timeout_ms = 20_000_i64;
    let lane = "default|l4|default";
    let mut hasher = Sha256::new();
    hasher.update(b"sie-local-ingest-v1\0");
    let fields: [&[u8]; 10] = [
        b"test",
        lane.as_bytes(),
        b"encode",
        MODEL.as_bytes(),
        b"",
        b"default",
        b"",
        request_id.as_bytes(),
        &params,
        &items,
    ];
    for field in fields {
        hasher.update((field.len() as u64).to_be_bytes());
        hasher.update(field);
    }
    hasher.update(timeout_ms.to_be_bytes());
    let text = |value: &str| rmpv::Value::from(value);
    let body = rmpv::Value::Map(vec![
        (text("lane"), text(lane)),
        (text("endpoint"), text("encode")),
        (text("model"), text(MODEL)),
        (text("engine"), text("")),
        (text("admission_pool"), text("default")),
        (text("bundle_config_hash"), text("")),
        (text("request_id"), text(request_id)),
        (text("params"), rmpv::Value::Binary(params)),
        (text("items"), rmpv::Value::Binary(items)),
        (
            text("dispatch_context"),
            rmpv::Value::Binary(b"test".to_vec()),
        ),
        (
            text("payload_digest"),
            rmpv::Value::Binary(hasher.finalize().to_vec()),
        ),
        (text("timeout_ms"), rmpv::Value::from(timeout_ms)),
    ]);
    rmpv::Value::Map(vec![
        (text("id"), rmpv::Value::from(1)),
        (text("op"), text("publish_work")),
        (text("body"), body),
    ])
}

/// Send one request on its own connection and return how long it took.
async fn encode(ingest: PathBuf, request_id: String) -> Duration {
    let started = Instant::now();
    let mut stream = UnixStream::connect(&ingest).await.expect("connect ingest");
    let payload = rmp_serde::to_vec(&publish_work(&request_id)).unwrap();
    let mut frame = (payload.len() as u32).to_le_bytes().to_vec();
    frame.extend(payload);
    stream.write_all(&frame).await.unwrap();
    let mut length = [0_u8; 4];
    stream.read_exact(&mut length).await.unwrap();
    let mut payload = vec![0_u8; u32::from_le_bytes(length) as usize];
    stream.read_exact(&mut payload).await.unwrap();
    let response: rmpv::Value = rmp_serde::from_slice(&payload).unwrap();
    assert_eq!(response["ok"].as_bool(), Some(true), "{response}");
    let results = response["body"]["results"].as_slice().expect("results");
    let results: Vec<WorkResult> = rmp_serde::from_slice(results).unwrap();
    assert!(results.iter().all(|result| result.success), "{results:?}");
    started.elapsed()
}

struct Setup {
    _dir: tempfile::TempDir,
    worker: Arc<FakeWorker>,
    config: ConfigService,
    sidecar: Sidecar,
}

async fn setup() -> Setup {
    let dir = tempfile::Builder::new()
        .prefix("siecal-")
        .tempdir_in("/tmp")
        .expect("create short socket dir");
    let ipc = dir.path().join("ipc.sock");
    let worker = FakeWorker::start(&ipc);
    let config = ConfigService::start().await;
    let sidecar = Sidecar::spawn(dir.path(), &ipc, &config.server.uri());
    wait_for("the startup export is applied", || {
        worker.finished_replaces.load(Ordering::Acquire) == 1 && sidecar.ingest.exists()
    })
    .await;
    encode(sidecar.ingest.clone(), "warmup".into()).await;
    Setup {
        _dir: dir,
        worker,
        config,
        sidecar,
    }
}

/// Send a request every 20 ms for two seconds, change the config meanwhile, and
/// return the longest request.
async fn slowest_request_during(setup: &Setup, change: impl FnOnce(&ConfigService)) -> Duration {
    let mut requests = JoinSet::new();
    let mut change = Some(change);
    for index in 0..100 {
        if index == 10 {
            change.take().unwrap()(&setup.config);
        }
        requests.spawn(encode(setup.sidecar.ingest.clone(), format!("r{index}")));
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let latencies = requests.join_all().await;
    latencies.into_iter().max().unwrap()
}

#[tokio::test]
async fn epoch_increase_without_a_config_change_does_not_touch_the_worker() {
    let setup = setup().await;
    let exports = setup.config.exports().await;
    // An alias change raises the epoch and leaves every model config as it is.
    let slowest = slowest_request_during(&setup, |config| {
        config.epoch.store(8, Ordering::Release);
    })
    .await;
    assert_eq!(setup.worker.replaces.load(Ordering::Acquire), 1);
    assert!(slowest < REPLACE_TIME, "slowest request took {slowest:?}");
    assert_eq!(
        setup.config.exports().await,
        exports + 1,
        "the sidecar did not take over the new epoch"
    );
}

#[tokio::test]
async fn work_that_arrives_during_a_config_apply_is_not_refused() {
    let setup = setup().await;
    let slowest = slowest_request_during(&setup, |config| {
        config
            .model_config
            .lock()
            .unwrap()
            .push_str("description: changed\n");
        config.epoch.store(8, Ordering::Release);
    })
    .await;
    assert_eq!(setup.worker.finished_replaces.load(Ordering::Acquire), 2);
    assert!(slowest < MAX_LATENCY, "slowest request took {slowest:?}");
}
