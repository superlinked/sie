//! End-to-end smoke test for the worker-sidecar.
//!
//! What this proves:
//!   * The Rust `sie-server-sidecar` binary compiles and starts.
//!   * It can reach a real NATS JetStream server and create the expected
//!     pool stream + durable pull consumer.
//!   * It can open the UDS to the Python `IpcServer` and exchange
//!     msgpack-framed RPCs (Ping, EnsureModelReady, RunBatch).
//!   * It can direct-dispatch generation work to `ProcessGenerate`, stream
//!     generation events back over IPC, publish the raw response, and ACK.
//!   * It publishes a `WorkResult` to the reply subject whose shape matches
//!     what `sie_gateway` expects.
//!
//! What it does **not** prove:
//!   * Real inference. The Python side runs a stub executor
//!     (`sie_server._ipc_test_harness`) that returns a canned
//!     `result_msgpack` without loading any model.
//!   * Anything about the gateway publisher / collector.
//!   * Production configuration of S3 and other external services.
//!
//! External deps required: `nats-server` on `$PATH` and `uv` (for the
//! Python harness). If either is missing the test is skipped so clean
//! dev machines / CI without these tools still `cargo test` green.

use std::collections::HashSet;
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use sie_server_sidecar::subject::normalize_model_id;
use sie_server_sidecar::work_types::{ResultChunkV1, WorkItem, WorkResult};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::time::{sleep, timeout};

static SMOKE_TEST_SEMAPHORE: OnceLock<Arc<Semaphore>> = OnceLock::new();

fn msg_value(value: serde_json::Value) -> rmpv::Value {
    let bytes = rmp_serde::to_vec_named(&value).expect("msgpack encode fixture value");
    rmp_serde::from_slice(&bytes).expect("msgpack decode fixture value")
}

fn text_item(text: impl Into<String>) -> rmpv::Value {
    let text = text.into();
    msg_value(serde_json::json!({ "text": text }))
}

#[cfg(target_os = "linux")]
fn document_item(data: Vec<u8>, format: &str) -> rmpv::Value {
    rmpv::Value::Map(vec![(
        rmpv::Value::from("document"),
        rmpv::Value::Map(vec![
            (rmpv::Value::from("data"), rmpv::Value::Binary(data)),
            (rmpv::Value::from("format"), rmpv::Value::from(format)),
        ]),
    )])
}

fn msg_value_key_eq(key: &rmpv::Value, expected: &str) -> bool {
    match key {
        rmpv::Value::String(s) => s.as_str() == Some(expected),
        rmpv::Value::Binary(b) => std::str::from_utf8(b).ok() == Some(expected),
        _ => false,
    }
}

fn msg_map_get<'a>(value: &'a rmpv::Value, key: &str) -> Option<&'a rmpv::Value> {
    let rmpv::Value::Map(entries) = value else {
        return None;
    };
    entries
        .iter()
        .find(|(k, _)| msg_value_key_eq(k, key))
        .map(|(_, v)| v)
}

#[cfg(target_os = "linux")]
fn msg_as_bool(value: &rmpv::Value) -> Option<bool> {
    match value {
        rmpv::Value::Boolean(value) => Some(*value),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn msg_as_str(value: &rmpv::Value) -> Option<&str> {
    match value {
        rmpv::Value::String(value) => value.as_str(),
        rmpv::Value::Binary(value) => std::str::from_utf8(value).ok(),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn msg_as_u64(value: &rmpv::Value) -> Option<u64> {
    match value {
        rmpv::Value::Integer(value) => value.as_u64(),
        _ => None,
    }
}

async fn smoke_test_guard() -> OwnedSemaphorePermit {
    SMOKE_TEST_SEMAPHORE
        .get_or_init(|| Arc::new(Semaphore::new(1)))
        .clone()
        .acquire_owned()
        .await
        .expect("smoke test semaphore is open")
}

async fn receive_chunked_work_result(
    sub: &mut async_nats::Subscriber,
    expected_request_id: &str,
) -> WorkResult {
    let first = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("timed out waiting for first ResultChunkV1")
        .expect("reply stream closed");
    let first: ResultChunkV1 =
        rmp_serde::from_slice(&first.payload).expect("decode first ResultChunkV1");
    assert_eq!(first.kind, "result_chunk_v1");
    assert_eq!(first.request_id, expected_request_id);
    assert!(!first.work_item_id.is_empty());
    assert!((1..=64).contains(&first.chunk_count));
    assert!(first.chunk_index < first.chunk_count);
    assert_eq!(first.transfer_digest.len(), 32);

    let chunk_count = first.chunk_count as usize;
    let total_bytes = first.total_bytes as usize;
    let digest = first.transfer_digest.clone();
    let work_item_id = first.work_item_id.clone();
    let item_index = first.item_index;
    let mut chunks = vec![None; chunk_count];
    chunks[first.chunk_index as usize] = Some(first.payload);

    while chunks.iter().any(Option::is_none) {
        let message = timeout(Duration::from_secs(30), sub.next())
            .await
            .expect("timed out waiting for ResultChunkV1")
            .expect("reply stream closed");
        let chunk: ResultChunkV1 =
            rmp_serde::from_slice(&message.payload).expect("decode ResultChunkV1");
        assert_eq!(chunk.kind, "result_chunk_v1");
        assert_eq!(chunk.request_id, expected_request_id);
        assert_eq!(chunk.work_item_id, work_item_id);
        assert_eq!(chunk.item_index, item_index);
        assert_eq!(chunk.chunk_count as usize, chunk_count);
        assert_eq!(chunk.total_bytes as usize, total_bytes);
        assert_eq!(chunk.transfer_digest, digest);
        let slot = chunks
            .get_mut(chunk.chunk_index as usize)
            .expect("chunk index within advertised count");
        assert!(slot.is_none(), "duplicate chunk index");
        *slot = Some(chunk.payload);
    }

    let mut encoded = Vec::with_capacity(total_bytes);
    for chunk in chunks {
        encoded.extend_from_slice(&chunk.expect("complete chunk set"));
    }
    assert_eq!(encoded.len(), total_bytes);
    assert_eq!(&Sha256::digest(&encoded)[..], digest.as_slice());
    rmp_serde::from_slice(&encoded).expect("decode reassembled WorkResult")
}

fn pool_work_subject(pool: &str, machine_profile: &str, bundle: &str, model_id: &str) -> String {
    format!(
        "sie.work.{}.{}.{}.{}",
        pool,
        normalize_model_id(machine_profile),
        normalize_model_id(bundle),
        normalize_model_id(model_id)
    )
}

fn worker_work_subject(
    pool: &str,
    machine_profile: &str,
    bundle: &str,
    model_id: &str,
    worker_id: &str,
) -> String {
    format!(
        "sie.work.{}.{}.{}.{}.{}",
        pool,
        normalize_model_id(machine_profile),
        normalize_model_id(bundle),
        normalize_model_id(model_id),
        normalize_model_id(worker_id)
    )
}

// ---------------------------------------------------------------------------
// Skip helpers — keep the test happy on bare-bones dev machines
// ---------------------------------------------------------------------------

fn which(bin: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths).find_map(|dir| {
            let p = dir.join(bin);
            if p.is_file() {
                Some(p)
            } else {
                None
            }
        })
    })
}

fn skip_unless_tools_available() -> bool {
    let mut missing = vec![];
    if which("nats-server").is_none() {
        missing.push("nats-server");
    }
    if which("mise").is_none() && which("uv").is_none() {
        missing.push("mise/uv");
    }
    if !missing.is_empty() {
        eprintln!(
            "integration_smoke: skipping — missing tools on $PATH: {}",
            missing.join(", ")
        );
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// NATS harness
// ---------------------------------------------------------------------------

fn find_free_tcp_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().unwrap().port()
}

struct NatsHarness {
    child: Child,
    url: String,
    port: u16,
}

impl NatsHarness {
    async fn start() -> Self {
        let port = find_free_tcp_port();
        let store_dir = tempfile::tempdir().expect("jetstream dir");
        let child = Command::new("nats-server")
            .arg("-p")
            .arg(port.to_string())
            .arg("-js")
            .arg("-sd")
            .arg(store_dir.path())
            .arg("-m")
            .arg("0")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn nats-server");

        // Keep the temp dir alive for the server's lifetime.
        std::mem::forget(store_dir);

        let url = format!("nats://127.0.0.1:{port}");
        wait_for_tcp(port, Duration::from_secs(10))
            .await
            .expect("nats-server ready");

        Self { child, url, port }
    }
}

async fn wait_for_tcp(port: u16, budget: Duration) -> Result<(), String> {
    let deadline = Instant::now() + budget;
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return Ok(());
        }
        sleep(Duration::from_millis(50)).await;
    }
    Err(format!("timeout waiting for 127.0.0.1:{port}"))
}

impl Drop for NatsHarness {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

// ---------------------------------------------------------------------------
// Gateway pool-status harness
// ---------------------------------------------------------------------------

struct GatewayPoolHarness {
    url: String,
    assigned: Arc<AtomicBool>,
    handle: tokio::task::JoinHandle<()>,
}

impl GatewayPoolHarness {
    async fn start(
        pool: &'static str,
        worker_id: &'static str,
        machine_profile: &'static str,
    ) -> Self {
        Self::start_with_queue_pool(pool, pool, worker_id, machine_profile).await
    }

    async fn start_with_queue_pool(
        pool: &'static str,
        queue_pool: &'static str,
        worker_id: &'static str,
        machine_profile: &'static str,
    ) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind fake gateway");
        let addr = listener.local_addr().expect("fake gateway local addr");
        let assigned = Arc::new(AtomicBool::new(false));
        let assigned_for_task = Arc::clone(&assigned);
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let assigned = Arc::clone(&assigned_for_task);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 2048];
                    let Ok(n) = socket.read(&mut buf).await else {
                        return;
                    };
                    let request = String::from_utf8_lossy(&buf[..n]);
                    let ok_path = request.lines().next().is_some_and(|line| {
                        let mut parts = line.split_whitespace();
                        matches!(parts.next(), Some("GET"))
                            && parts.next().is_some_and(|target| {
                                target == "/v1/pools" || target.starts_with("/v1/pools?")
                            })
                    });
                    let (status, body) = if ok_path {
                        let assigned_workers = if assigned.load(Ordering::Acquire) {
                            format!(
                                r#"[{{"name":"{worker_id}","url":"http://{worker_id}","gpu":"{machine_profile}"}}]"#
                            )
                        } else {
                            "[]".to_string()
                        };
                        (
                            "200 OK",
                            format!(
                                r#"{{"pools":[{{"spec":{{"name":"{pool}","queue_pool":"{queue_pool}","gpu_caps":{{"{machine_profile}":1}}}},"status":{{"state":"active","assigned_workers":{assigned_workers}}}}}]}}"#
                            ),
                        )
                    } else {
                        ("404 Not Found", "{}".to_string())
                    };
                    let response = format!(
                        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                });
            }
        });

        Self {
            url: format!("http://{addr}"),
            assigned,
            handle,
        }
    }

    fn set_assigned(&self, value: bool) {
        self.assigned.store(value, Ordering::Release);
    }
}

impl Drop for GatewayPoolHarness {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

// ---------------------------------------------------------------------------
// Python IPC harness
// ---------------------------------------------------------------------------

struct PythonHarness {
    child: Child,
    socket_path: PathBuf,
}

impl PythonHarness {
    async fn start(socket_path: PathBuf) -> Self {
        Self::start_with_extra_args(socket_path, 0, Vec::new()).await
    }

    /// Like [`Self::start`] but injects a fixed `per_request_delay_ms`
    /// into every `process_*_batch` RPC on the Python side. Tests use
    /// this to distinguish concurrent from serialized execution by latency.
    async fn start_with_delay_ms(socket_path: PathBuf, per_request_delay_ms: u64) -> Self {
        Self::start_with_extra_args(socket_path, per_request_delay_ms, Vec::new()).await
    }

    async fn start_with_descriptor(
        socket_path: PathBuf,
        tokenizer_path: &std::path::Path,
        max_seq_len: u32,
    ) -> Self {
        Self::start_with_extra_args(
            socket_path,
            0,
            vec![
                "--tokenizer-path".to_string(),
                tokenizer_path.display().to_string(),
                "--max-seq-len".to_string(),
                max_seq_len.to_string(),
            ],
        )
        .await
    }

    async fn start_with_fake_generate(socket_path: PathBuf, model_id: &str) -> Self {
        Self::start_with_extra_args(
            socket_path,
            0,
            vec!["--fake-generate-model".to_string(), model_id.to_string()],
        )
        .await
    }

    async fn start_with_fake_generate_after_capability_polls(
        socket_path: PathBuf,
        model_id: &str,
        hidden_polls: u32,
    ) -> Self {
        Self::start_with_extra_args(
            socket_path,
            0,
            vec![
                "--fake-generate-model".to_string(),
                model_id.to_string(),
                "--fake-generate-hidden-polls".to_string(),
                hidden_polls.to_string(),
            ],
        )
        .await
    }

    async fn start_with_extra_args(
        socket_path: PathBuf,
        per_request_delay_ms: u64,
        extra_args: Vec<String>,
    ) -> Self {
        let (program, base_args) = if which("mise").is_some() {
            (
                "mise",
                vec![
                    "exec".to_string(),
                    "--".to_string(),
                    "uv".to_string(),
                    "run".to_string(),
                    "--no-sync".to_string(),
                ],
            )
        } else {
            ("uv", vec!["run".to_string(), "--no-sync".to_string()])
        };

        let workspace = workspace_root();
        let delay_str = per_request_delay_ms.to_string();
        let mut harness_args = vec![
            "python".to_string(),
            "-m".to_string(),
            "sie_server._ipc_test_harness".to_string(),
            "--socket".to_string(),
            socket_path.to_str().unwrap().to_string(),
            "--worker-id".to_string(),
            "smoke-harness".to_string(),
            "--log-level".to_string(),
            "INFO".to_string(),
            "--per-request-delay-ms".to_string(),
            delay_str,
        ];
        harness_args.extend(extra_args);

        let mut cmd = Command::new(program);
        cmd.current_dir(&workspace)
            .args(&base_args)
            .args(&harness_args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd.spawn().expect("spawn python harness");

        let stdout = child.stdout.take().expect("stdout");
        let mut reader = BufReader::new(stdout).lines();

        let ready_deadline = Instant::now() + Duration::from_secs(45);
        let mut ready = false;
        while Instant::now() < ready_deadline {
            match timeout(Duration::from_millis(500), reader.next_line()).await {
                Ok(Ok(Some(line))) => {
                    eprintln!("[python-harness] {line}");
                    if line.contains("HARNESS_READY") {
                        ready = true;
                        break;
                    }
                }
                Ok(Ok(None)) => break,
                Ok(Err(e)) => panic!("read python stdout: {e}"),
                Err(_) => {
                    if let Some(status) = child.try_wait().expect("try_wait") {
                        panic!("python harness exited early: status={status:?}");
                    }
                }
            }
        }
        if !ready {
            panic!(
                "python harness never printed HARNESS_READY within 45s (socket={})",
                socket_path.display()
            );
        }

        // Drain remaining stdout in background so the pipe doesn't fill up.
        tokio::spawn(async move {
            while let Ok(Some(line)) = reader.next_line().await {
                eprintln!("[python-harness] {line}");
            }
        });

        // Drain stderr too.
        if let Some(stderr) = child.stderr.take() {
            let mut stderr_reader = BufReader::new(stderr).lines();
            tokio::spawn(async move {
                while let Ok(Some(line)) = stderr_reader.next_line().await {
                    eprintln!("[python-harness:stderr] {line}");
                }
            });
        }

        Self { child, socket_path }
    }
}

impl Drop for PythonHarness {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

fn workspace_root() -> PathBuf {
    // tests/ → package root; package root → workspace root is two levels up
    // (packages/sie_server_sidecar).
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .canonicalize()
        .expect("canonicalize workspace root")
}

// ---------------------------------------------------------------------------
// sie-server-sidecar binary harness
// ---------------------------------------------------------------------------

struct WorkerHarness {
    child: Child,
}

impl WorkerHarness {
    fn spawn(
        nats_url: &str,
        ipc_socket: &std::path::Path,
        pool: &str,
        bundle: &str,
        probe_port: u16,
        payload_store_url: Option<&str>,
    ) -> Self {
        Self::spawn_with_env(
            nats_url,
            ipc_socket,
            pool,
            bundle,
            probe_port,
            payload_store_url,
            &[],
        )
    }

    /// Same as [`Self::spawn`] but allows injecting additional env vars
    /// (used e.g. to set `SIE_IPC_POOL_SIZE` for pool integration tests).
    fn spawn_with_env(
        nats_url: &str,
        ipc_socket: &std::path::Path,
        pool: &str,
        bundle: &str,
        probe_port: u16,
        payload_store_url: Option<&str>,
        extra_env: &[(&str, &str)],
    ) -> Self {
        let exe = env!("CARGO_BIN_EXE_sie-server-sidecar");
        let mut cmd = Command::new(exe);
        cmd.env("SIE_NATS_URL", nats_url)
            .env("SIE_POOL", pool)
            .env("SIE_MACHINE_PROFILE", pool)
            .env("SIE_BUNDLE", bundle)
            .env("SIE_IPC_SOCKET_PATH", ipc_socket)
            .env("SIE_WORKER_PROBE_PORT", probe_port.to_string())
            .env("SIE_WORKER_ID", "smoke-worker")
            .env("SIE_WORKER_PING_INTERVAL_MS", "500")
            .env("RUST_LOG", "info,sie_server_sidecar=debug,async_nats=warn")
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);
        if let Some(url) = payload_store_url {
            cmd.env("SIE_PAYLOAD_STORE_URL", url);
        }
        for (k, v) in extra_env {
            cmd.env(k, v);
        }
        let child = cmd.spawn().expect("spawn sie-server-sidecar");
        Self { child }
    }
}

impl Drop for WorkerHarness {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

// ---------------------------------------------------------------------------
// Short-socket helper — macOS AF_UNIX has a ~104-char limit on paths, and the
// `$TMPDIR` on this platform is ~50 chars. We create a dir under /tmp (short)
// instead.
// ---------------------------------------------------------------------------

struct ShortSocket {
    path: PathBuf,
    _dir: tempfile::TempDir,
}

impl ShortSocket {
    fn new(name: &str) -> Self {
        let dir = tempfile::Builder::new()
            .prefix("siews-")
            .tempdir_in("/tmp")
            .expect("create short socket dir");
        let path = dir.path().join(name);
        Self { path, _dir: dir }
    }
}

// ---------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn smoke_encode_request_round_trips_through_rust_worker() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    // 1. Start NATS.
    let nats = NatsHarness::start().await;
    eprintln!("nats: {} (port {})", nats.url, nats.port);

    // 2. Start Python IPC harness.
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start(sock.path.clone()).await;
    eprintln!("python harness: socket={}", python.socket_path.display());

    // 3. Start the worker-sidecar.
    let pool = "smoke";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);

    // Wait until the worker probe endpoint responds; this proves the binary
    // started the NATS, IPC, and probe stack.
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");

    // Let the worker create the consumer before publishing. Without this the
    // publish could arrive before the stream exists.
    sleep(Duration::from_millis(500)).await;

    // Connect our own NATS client for publish/subscribe.
    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");

    let reply_subject = format!("_INBOX.smoke.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    // 6. Publish a synthetic encode WorkItem on the pool subject.
    let model_id = "BAAI/bge-m3";
    let subject = pool_work_subject(pool, pool, bundle, model_id);
    let request_id = "smoke-req-1";

    // Stamp `timestamp` at `now - 0.25s` so the worker sees a realistic
    // queue latency (Python computes `(time.time() - wi.timestamp) * 1000`).
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let work_item = WorkItem {
        work_item_id: format!("{request_id}.0"),
        request_id: request_id.into(),
        item_index: 0,
        total_items: 1,
        operation: "encode".into(),
        model_id: model_id.into(),
        profile_id: String::new(),
        engine: String::new(),
        pool_name: pool.into(),
        admission_pool: String::new(),
        machine_profile: pool.into(),
        item: Some(text_item("hello rust worker")),
        payload_ref: None,
        output_types: Some(vec!["dense".into()]),
        instruction: None,
        is_query: false,
        options: None,
        query_item: None,
        query_payload_ref: None,
        score_items: None,
        labels: None,
        output_schema: None,
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: String::new(),
        router_id: "smoke-gw".into(),
        accepts_result_chunks: true,
        reply_subject: reply_subject.clone(),
        traceparent: None,
        tracestate: None,
        timestamp: now_s - 0.25,
        deadline: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    };
    let payload = rmp_serde::to_vec_named(&work_item).expect("encode WorkItem");

    // JetStream publish so the stream actually captures the message.
    let js = async_nats::jetstream::new(client.clone());
    let (stream, sequence) = publish_jetstream_with_retry(&js, &subject, payload).await;
    eprintln!("published WorkItem, stream={} seq={}", stream, sequence);

    // 7. Wait for the reply.
    let reply = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("timed out waiting for WorkResult")
        .expect("reply stream closed");

    let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
    eprintln!("got WorkResult: {result:?}");

    assert!(
        result.success,
        "expected success, got error={:?}",
        result.error
    );
    assert_eq!(result.request_id, request_id);
    assert_eq!(result.work_item_id, format!("{request_id}.0"));
    assert_eq!(result.item_index, 0);
    assert!(!result.result_msgpack.is_empty(), "result_msgpack is empty");

    // Decode the canned payload from the stub executor.
    let canned: serde_json::Value =
        rmp_serde::from_slice(&result.result_msgpack).expect("decode canned");
    assert_eq!(canned["smoke"], "ok");
    assert_eq!(canned["source"], "ipc_test_harness");

    // worker_id must be set by publisher::build_work_result.
    assert_eq!(result.worker_id.as_deref(), Some("smoke-worker"));

    // Parity #1: Rust-computed timing fields must be populated on the
    // success/ack path.
    //
    // - `queue_ms` comes from `(now - WorkItem.timestamp) * 1000`; we
    //   stamp `timestamp = now() - 0.25s` so we expect ~250ms + scheduling.
    // - `processing_ms` is set to 0.0 to match Python's placeholder.
    // - `payload_fetch_ms` is omitted because the WorkItem has an inline
    //   `item` (no payload_ref resolution).
    let queue_ms = result.queue_ms.expect("queue_ms should be populated");
    assert!(
        (100.0..5_000.0).contains(&queue_ms),
        "queue_ms out of expected range: {queue_ms}",
    );
    assert_eq!(
        result.processing_ms,
        Some(0.0),
        "processing_ms should match Python placeholder",
    );
    assert!(
        result.payload_fetch_ms.is_none(),
        "payload_fetch_ms should be None for inline items, got {:?}",
        result.payload_fetch_ms,
    );

    // Production-boundary proof #1: force the Python response envelope above
    // the 32 MiB legacy UDS frame limit. Receiving the sidecar's compact public
    // error proves that the negotiated IPC chunks were reassembled and decoded;
    // without IPC chunking the Rust client rejects the first physical frame and
    // no WorkResult can be published.
    let ipc_request_id = "smoke-ipc-chunk-1";
    let mut ipc_oversized = work_item.clone();
    ipc_oversized.request_id = ipc_request_id.into();
    ipc_oversized.work_item_id = format!("{ipc_request_id}.0");
    ipc_oversized.timestamp = now_s;
    ipc_oversized.options = Some(serde_json::json!({
        "ipc_test_result_bytes": 33 * 1024 * 1024,
    }));
    let payload = rmp_serde::to_vec_named(&ipc_oversized).expect("IPC-oversized WorkItem");
    let _ = publish_jetstream_with_retry(&js, &subject, payload).await;
    let reply = timeout(Duration::from_secs(60), sub.next())
        .await
        .expect("timed out waiting for IPC-chunked WorkResult")
        .expect("reply stream closed");
    let ipc_result: WorkResult =
        rmp_serde::from_slice(&reply.payload).expect("decode IPC-chunked WorkResult");
    assert_eq!(ipc_result.request_id, ipc_request_id);
    assert!(!ipc_result.success);
    assert_eq!(ipc_result.error_code.as_deref(), Some("PAYLOAD_TOO_LARGE"));

    // Production-boundary proof #2: keep the logical result below the 16 MiB
    // WorkResult cap but above the real NATS server's negotiated max_payload.
    // The sidecar must publish actual ResultChunkV1 messages over NATS, which
    // this test independently reassembles and verifies.
    let nats_max_payload = client.max_payload();
    let public_result_bytes = nats_max_payload.saturating_add(256 * 1024);
    assert!(
        public_result_bytes < 8 * 1024 * 1024,
        "smoke NATS max_payload unexpectedly too large to exercise bounded chunking: {nats_max_payload}",
    );
    let nats_request_id = "smoke-nats-chunk-1";
    let mut nats_oversized = work_item.clone();
    nats_oversized.request_id = nats_request_id.into();
    nats_oversized.work_item_id = format!("{nats_request_id}.0");
    nats_oversized.timestamp = now_s;
    nats_oversized.options = Some(serde_json::json!({
        "ipc_test_result_bytes": public_result_bytes,
    }));
    let payload = rmp_serde::to_vec_named(&nats_oversized).expect("NATS-oversized WorkItem");
    let _ = publish_jetstream_with_retry(&js, &subject, payload).await;
    let nats_result = receive_chunked_work_result(&mut sub, nats_request_id).await;
    assert!(
        nats_result.success,
        "chunked WorkResult should stay successful"
    );
    assert_eq!(nats_result.request_id, nats_request_id);
    let canned: rmpv::Value =
        rmp_serde::from_slice(&nats_result.result_msgpack).expect("decode binary canned result");
    let test_blob = msg_map_get(&canned, "test_blob").expect("test_blob field");
    let rmpv::Value::Binary(test_blob) = test_blob else {
        panic!("test_blob must stay msgpack binary");
    };
    assert_eq!(test_blob.len(), public_result_bytes);
    // Drop everything in reverse order (workers/python/nats) via Drop impls.
    drop(_worker);
    drop(python);
    drop(nats);
    // Keep sock alive just a tick so the drain has a moment.
    let _ = sock;

    // Brief courtesy wait so kill-on-drop children get reaped before the
    // test harness returns — avoids noisy zombie warnings.
    sleep(Duration::from_millis(200)).await;

    // Silence unused warning on Arc in case the compiler complains.
    let _ = Arc::new(());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn smoke_encode_direct_dispatch_round_trips_through_worker_stream() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    eprintln!("nats: {} (port {})", nats.url, nats.port);

    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start(sock.path.clone()).await;
    eprintln!("python harness: socket={}", python.socket_path.display());

    let pool = "smoke-direct";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());

    let reply_subject = format!("_INBOX.smoke-direct.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    let model_id = "BAAI/bge-m3";
    let subject = worker_work_subject(pool, pool, bundle, model_id, "smoke-worker");
    publish_work_item(
        &js,
        &subject,
        "smoke-direct-encode-1",
        model_id,
        "BAAI__bge-m3",
        pool,
        &reply_subject,
    )
    .await;

    let reply = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("timed out waiting for direct-dispatch WorkResult")
        .expect("reply stream closed");
    let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
    assert!(
        result.success,
        "expected direct-dispatch success, got error={:?}",
        result.error
    );
    assert_eq!(result.request_id, "smoke-direct-encode-1");
    assert_eq!(result.worker_id.as_deref(), Some("smoke-worker"));

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn work_cancel_is_namespaced_acks_before_ipc_and_excludes_generation() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    let generation_model = "Qwen/Qwen3-0.6B";
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start_with_extra_args(
        sock.path.clone(),
        1_500,
        vec![
            "--fake-generate-model".to_string(),
            generation_model.to_string(),
        ],
    )
    .await;

    let pool = "smoke-cancel";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());
    let reply_subject = format!("_INBOX.smoke-cancel.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");
    let encode_model = "BAAI/bge-m3";
    let encode_subject = pool_work_subject(pool, pool, bundle, encode_model);

    let namespace_request = "smoke-cancel-wrong-router";
    client
        .publish(
            format!("work_cancel.other-gw.{namespace_request}"),
            Vec::new().into(),
        )
        .await
        .expect("publish wrong-router cancellation");
    client
        .flush()
        .await
        .expect("flush wrong-router cancellation");
    sleep(Duration::from_millis(100)).await;
    publish_work_item(
        &js,
        &encode_subject,
        namespace_request,
        encode_model,
        "BAAI__bge-m3",
        pool,
        &reply_subject,
    )
    .await;
    let reply = timeout(Duration::from_secs(10), sub.next())
        .await
        .expect("wrong-router cancellation must not suppress encode")
        .expect("reply stream closed");
    let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
    assert!(result.success);
    assert_eq!(result.request_id, namespace_request);

    let cancelled_request = "smoke-cancel-correct-router";
    client
        .publish(
            format!("work_cancel.stress-gw.{cancelled_request}"),
            Vec::new().into(),
        )
        .await
        .expect("publish request cancellation");
    client.flush().await.expect("flush request cancellation");
    sleep(Duration::from_millis(100)).await;
    let (stream_name, cancelled_sequence) = publish_work_item(
        &js,
        &encode_subject,
        cancelled_request,
        encode_model,
        "BAAI__bge-m3",
        pool,
        &reply_subject,
    )
    .await;

    // WorkQueue retention removes an item only after its consumer ACKs it.
    // Poll the concrete published sequence instead of a telemetry backend:
    // disappearance before the deliberately slow 1.5 s IPC response proves
    // the cancellation tombstone ACK-dropped the encode at intake.
    let stream = js
        .get_stream(&stream_name)
        .await
        .expect("get cancellation work stream");
    let ack_deadline = Instant::now() + Duration::from_secs(1);
    let acknowledged_before_ipc = loop {
        if stream.get_raw_message(cancelled_sequence).await.is_err() {
            break true;
        }
        if Instant::now() >= ack_deadline {
            break false;
        }
        sleep(Duration::from_millis(25)).await;
    };
    assert!(
        acknowledged_before_ipc,
        "cancelled encode was not ACK-dropped before the 1.5s backend delay",
    );
    assert!(
        timeout(Duration::from_millis(250), sub.next())
            .await
            .is_err(),
        "cancelled encode unexpectedly published a result",
    );

    let generation_subject =
        worker_work_subject(pool, pool, bundle, generation_model, "smoke-worker");
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let generation_work = WorkItem {
        work_item_id: format!("{cancelled_request}.0"),
        request_id: cancelled_request.into(),
        item_index: 0,
        total_items: 1,
        operation: "generate".into(),
        model_id: generation_model.into(),
        profile_id: String::new(),
        engine: String::new(),
        pool_name: pool.into(),
        admission_pool: String::new(),
        machine_profile: pool.into(),
        item: None,
        payload_ref: None,
        output_types: None,
        instruction: None,
        is_query: false,
        options: None,
        query_item: None,
        query_payload_ref: None,
        score_items: None,
        labels: None,
        output_schema: None,
        generate: Some(msg_value(serde_json::json!({
            "prompt": "generation is not request-cancelled",
            "max_new_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
        }))),
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: String::new(),
        router_id: "stress-gw".into(),
        accepts_result_chunks: false,
        reply_subject: reply_subject.clone(),
        traceparent: None,
        tracestate: None,
        timestamp: now_s,
        deadline: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    };
    let payload = rmp_serde::to_vec_named(&generation_work).expect("encode generate WorkItem");
    let _ = publish_jetstream_with_retry(&js, &generation_subject, payload).await;
    let reply = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("generation sharing a request tombstone must still execute")
        .expect("reply stream closed");
    let body: serde_json::Value =
        rmp_serde::from_slice(&reply.payload).expect("decode raw generate payload");
    assert_eq!(body["smoke"], "generate");
    assert_eq!(body["request_id"], cancelled_request);

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

/// End-to-end smoke test for generation direct-dispatch through the
/// sidecar. The Python harness exposes one fake generation model and
/// answers `ProcessGenerate` with the same event sequence a real
/// StreamingProcessor would use: progress ACK, raw publish, final ACK.
///
/// This is intentionally below the full gateway/backend integration layer. It proves
/// the sidecar-only contract that endpoint tests cannot isolate:
/// worker-specific stream creation, direct generation subject routing,
/// streaming IPC frames, raw NATS publish, and JetStream settlement.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn smoke_generate_direct_dispatch_round_trips_through_rust_worker() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    eprintln!("nats: {} (port {})", nats.url, nats.port);

    let model_id = "Qwen/Qwen3-0.6B";
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start_with_fake_generate(sock.path.clone(), model_id).await;
    eprintln!("python harness: socket={}", python.socket_path.display());

    let pool = "smoke-gen";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let reply_subject = format!("_INBOX.smoke-gen.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    let request_id = "smoke-generate-1";
    let subject = worker_work_subject(pool, pool, bundle, model_id, "smoke-worker");
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let work_item = WorkItem {
        work_item_id: format!("{request_id}.0"),
        request_id: request_id.into(),
        item_index: 0,
        total_items: 1,
        operation: "generate".into(),
        model_id: model_id.into(),
        profile_id: String::new(),
        engine: String::new(),
        pool_name: pool.into(),
        admission_pool: String::new(),
        machine_profile: pool.into(),
        item: None,
        payload_ref: None,
        output_types: None,
        instruction: None,
        is_query: false,
        options: None,
        query_item: None,
        query_payload_ref: None,
        score_items: None,
        labels: None,
        output_schema: None,
        generate: Some(msg_value(serde_json::json!({
            "prompt": "hello",
            "max_new_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
        }))),
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: String::new(),
        router_id: "smoke-gw".into(),
        accepts_result_chunks: false,
        reply_subject: reply_subject.clone(),
        traceparent: None,
        tracestate: None,
        timestamp: now_s - 0.25,
        deadline: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    };
    let payload = rmp_serde::to_vec_named(&work_item).expect("encode generate WorkItem");
    let js = async_nats::jetstream::new(client.clone());
    let (stream, sequence) = publish_jetstream_with_retry(&js, &subject, payload).await;
    eprintln!(
        "published generate WorkItem, stream={} seq={}",
        stream, sequence
    );

    let reply = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("timed out waiting for raw generate reply")
        .expect("reply stream closed");
    let body: serde_json::Value =
        rmp_serde::from_slice(&reply.payload).expect("decode raw generate payload");
    eprintln!("got raw generate payload: {body}");

    assert_eq!(body["smoke"], "generate");
    assert_eq!(body["source"], "ipc_test_harness");
    assert_eq!(body["model_id"], model_id);
    assert_eq!(body["request_id"], request_id);
    assert_eq!(body["work_item_id"], format!("{request_id}.0"));

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

/// Worker direct-dispatch is not gated by WorkerCapabilities. The harness hides
/// generation capability from the first probe, but the worker-specific stream
/// must still be available for direct generation work immediately.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn smoke_generation_direct_dispatch_is_active_before_capability_reconcile() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    eprintln!("nats: {} (port {})", nats.url, nats.port);

    let model_id = "Qwen/Qwen3-0.6B";
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start_with_fake_generate_after_capability_polls(
        sock.path.clone(),
        model_id,
        1,
    )
    .await;
    eprintln!("python harness: socket={}", python.socket_path.display());

    let pool = "smoke-gen-hot-add";
    let bundle = "default";
    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());
    js.create_stream(async_nats::jetstream::stream::Config {
        name: "AUTHORITY_SETUP_BLOCKER".into(),
        subjects: vec![format!(
            "sie.work.{pool}.{pool}.{bundle}.*.smoke-worker.execution-authority-v1"
        )],
        ..Default::default()
    })
    .await
    .expect("create temporary authority subject conflict");
    let probe_port = find_free_tcp_port();
    let _worker =
        WorkerHarness::spawn_with_env(&nats.url, &sock.path, pool, bundle, probe_port, None, &[]);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let reply_subject = format!("_INBOX.smoke-gen-hot-add.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    let request_id = "smoke-generate-hot-add-1";
    let subject = worker_work_subject(pool, pool, bundle, model_id, "smoke-worker");
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let work_item = WorkItem {
        work_item_id: format!("{request_id}.0"),
        request_id: request_id.into(),
        item_index: 0,
        total_items: 1,
        operation: "generate".into(),
        model_id: model_id.into(),
        profile_id: String::new(),
        engine: String::new(),
        pool_name: pool.into(),
        admission_pool: String::new(),
        machine_profile: pool.into(),
        item: None,
        payload_ref: None,
        output_types: None,
        instruction: None,
        is_query: false,
        options: None,
        query_item: None,
        query_payload_ref: None,
        score_items: None,
        labels: None,
        output_schema: None,
        generate: Some(msg_value(serde_json::json!({
            "prompt": "hello after config",
            "max_new_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
        }))),
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: String::new(),
        router_id: "smoke-gw".into(),
        accepts_result_chunks: false,
        reply_subject: reply_subject.clone(),
        traceparent: None,
        tracestate: None,
        timestamp: now_s,
        deadline: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    };
    let payload = rmp_serde::to_vec_named(&work_item).expect("encode generate WorkItem");
    let js = async_nats::jetstream::new(client.clone());
    let (stream, sequence) = publish_jetstream_with_retry(&js, &subject, payload).await;
    eprintln!(
        "published hot-add generate WorkItem, stream={} seq={}",
        stream, sequence
    );

    let reply = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("timed out waiting for raw generate reply")
        .expect("reply stream closed");
    let body: serde_json::Value =
        rmp_serde::from_slice(&reply.payload).expect("decode raw generate payload");
    assert_eq!(body["smoke"], "generate");
    assert_eq!(body["model_id"], model_id);
    assert_eq!(body["request_id"], request_id);
    assert!(js
        .get_stream("WORK_AUTHORITY_V1_smoke-worker")
        .await
        .is_err());
    js.delete_stream("AUTHORITY_SETUP_BLOCKER")
        .await
        .expect("remove temporary authority conflict");
    timeout(Duration::from_secs(15), async {
        loop {
            if js
                .get_stream("WORK_AUTHORITY_V1_smoke-worker")
                .await
                .is_ok()
            {
                break;
            }
            sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .expect("authority setup retries and recovers");

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

/// End-to-end smoke test for the payload-store offload path.
///
/// The gateway normally offloads large item payloads to a
/// `LocalPayloadStore` (which writes to a shared volume) and stamps the
/// resulting absolute path on the WorkItem as `payload_ref` with `item =
/// None`. The worker is expected to pull the bytes back, decode them
/// from msgpack, and only then dispatch the batch to Python.
///
/// What this proves on top of the inline-item test:
///   * The worker-sidecar honors `SIE_PAYLOAD_STORE_URL`.
///   * `LocalPayloadStore::get` resolves the absolute path and returns
///     the bytes the gateway wrote.
///   * The dispatcher feeds the decoded item into the Rust scheduler and
///     gets a successful `RunBatch` outcome back.
///   * `payload_fetch_ms` is populated (> 0) on the success path.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn smoke_payload_ref_request_round_trips_through_rust_worker() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    // 1. NATS.
    let nats = NatsHarness::start().await;
    eprintln!("nats: {} (port {})", nats.url, nats.port);

    // 2. Python IPC harness.
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start(sock.path.clone()).await;
    eprintln!("python harness: socket={}", python.socket_path.display());

    // 3. A shared "payload store" directory — stand-in for the gateway's
    //    LocalPayloadStore base_dir. We use /tmp for short paths.
    let payload_dir = tempfile::Builder::new()
        .prefix("siews-payloads-")
        .tempdir_in("/tmp")
        .expect("create payload dir");
    let payload_store_url = payload_dir
        .path()
        .to_str()
        .expect("payload dir utf-8")
        .to_string();

    // Mimic the gateway's offload protocol: msgpack-encode the item and
    // persist it as `{request_id}_{item_index}.bin`. The `payload_ref`
    // is the absolute path, which is what `LocalPayloadStore::put`
    // returns in production.
    let request_id = "smoke-payload-ref-1";
    let item_key = format!("{request_id}_0.bin");
    let item_path = payload_dir.path().join(&item_key);
    let item_body = serde_json::json!({"text": "hello from payload store"});
    let item_bytes = rmp_serde::to_vec_named(&item_body).expect("msgpack encode item");
    tokio::fs::write(&item_path, &item_bytes)
        .await
        .expect("write payload");
    let payload_ref = item_path.to_str().expect("payload path utf-8").to_string();
    eprintln!("wrote payload: {payload_ref} ({} bytes)", item_bytes.len());

    // 4. worker-sidecar wired to the payload store.
    let pool = "smoke";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(
        &nats.url,
        &sock.path,
        pool,
        bundle,
        probe_port,
        Some(&payload_store_url),
    );
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    // 5. Publish a WorkItem with item=None and payload_ref set.
    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let reply_subject = format!("_INBOX.smoke.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    let model_id = "BAAI/bge-m3";
    let subject = pool_work_subject(pool, pool, bundle, model_id);
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let work_item = WorkItem {
        work_item_id: format!("{request_id}.0"),
        request_id: request_id.into(),
        item_index: 0,
        total_items: 1,
        operation: "encode".into(),
        model_id: model_id.into(),
        profile_id: String::new(),
        engine: String::new(),
        pool_name: pool.into(),
        admission_pool: String::new(),
        machine_profile: pool.into(),
        item: None,
        payload_ref: Some(payload_ref.clone()),
        output_types: Some(vec!["dense".into()]),
        instruction: None,
        is_query: false,
        options: None,
        query_item: None,
        query_payload_ref: None,
        score_items: None,
        labels: None,
        output_schema: None,
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: String::new(),
        router_id: "smoke-gw".into(),
        accepts_result_chunks: false,
        reply_subject: reply_subject.clone(),
        traceparent: None,
        tracestate: None,
        timestamp: now_s,
        deadline: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    };
    let payload = rmp_serde::to_vec_named(&work_item).expect("encode WorkItem");

    let js = async_nats::jetstream::new(client.clone());
    let (stream, sequence) = publish_jetstream_with_retry(&js, &subject, payload).await;
    eprintln!(
        "published payload-ref WorkItem, stream={} seq={}",
        stream, sequence
    );

    // 6. Reply must arrive, decode, and reflect a successful publish_and_ack.
    let reply = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("timed out waiting for WorkResult")
        .expect("reply stream closed");
    let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
    eprintln!("got WorkResult: {result:?}");

    assert!(
        result.success,
        "expected success, got error={:?}",
        result.error
    );
    assert_eq!(result.request_id, request_id);
    assert_eq!(result.work_item_id, format!("{request_id}.0"));
    assert_eq!(result.item_index, 0);

    // The canned stub payload must still round-trip.
    let canned: serde_json::Value =
        rmp_serde::from_slice(&result.result_msgpack).expect("decode canned");
    assert_eq!(canned["smoke"], "ok");
    assert_eq!(canned["source"], "ipc_test_harness");

    // Parity: payload_fetch_ms is populated for the offloaded path.
    // The read is from local tmpfs so the duration is tiny — just
    // assert it exists and is non-negative. A hard upper bound would
    // flake under CI load.
    let fetch_ms = result
        .payload_fetch_ms
        .expect("payload_fetch_ms should be populated when item is offloaded");
    assert!(
        (0.0..5_000.0).contains(&fetch_ms),
        "payload_fetch_ms out of expected range: {fetch_ms}"
    );

    // Drop in reverse startup order.
    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    let _ = payload_dir;

    sleep(Duration::from_millis(200)).await;
}

/// Regression: document bytes must remain msgpack `bin` from the offloaded
/// WorkItem payload through the Rust dispatcher and into the Python IPC item.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn smoke_extract_payload_ref_preserves_document_bytes_through_ipc() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    eprintln!("nats: {} (port {})", nats.url, nats.port);

    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start(sock.path.clone()).await;
    eprintln!("python harness: socket={}", python.socket_path.display());

    let payload_dir = tempfile::Builder::new()
        .prefix("siews-doc-payloads-")
        .tempdir_in("/tmp")
        .expect("create payload dir");
    let payload_store_url = payload_dir
        .path()
        .to_str()
        .expect("payload dir utf-8")
        .to_string();

    let request_id = "smoke-doc-payload-ref-1";
    let pdf_bytes = b"%PDF-1.4 tiny sidecar regression".to_vec();
    let item_path = payload_dir.path().join(format!("{request_id}_0.bin"));
    let item_body = document_item(pdf_bytes.clone(), "pdf");
    let item_bytes = rmp_serde::to_vec_named(&item_body).expect("msgpack encode document item");
    tokio::fs::write(&item_path, &item_bytes)
        .await
        .expect("write document payload");
    let payload_ref = item_path.to_str().expect("payload path utf-8").to_string();
    eprintln!(
        "wrote document payload: {payload_ref} ({} bytes)",
        item_bytes.len()
    );

    let pool = "smoke-doc";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(
        &nats.url,
        &sock.path,
        pool,
        bundle,
        probe_port,
        Some(&payload_store_url),
    );
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let reply_subject = format!("_INBOX.smoke-doc.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    let model_id = "docling";
    let subject = pool_work_subject(pool, pool, bundle, model_id);
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let work_item = WorkItem {
        work_item_id: format!("{request_id}.0"),
        request_id: request_id.into(),
        item_index: 0,
        total_items: 1,
        operation: "extract".into(),
        model_id: model_id.into(),
        profile_id: String::new(),
        engine: String::new(),
        pool_name: pool.into(),
        admission_pool: String::new(),
        machine_profile: pool.into(),
        item: None,
        payload_ref: Some(payload_ref.clone()),
        output_types: None,
        instruction: None,
        is_query: false,
        options: None,
        query_item: None,
        query_payload_ref: None,
        score_items: None,
        labels: Some(vec!["document".into()]),
        output_schema: None,
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: String::new(),
        router_id: "smoke-gw".into(),
        accepts_result_chunks: false,
        reply_subject: reply_subject.clone(),
        traceparent: None,
        tracestate: None,
        timestamp: now_s,
        deadline: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    };
    let payload = rmp_serde::to_vec_named(&work_item).expect("encode extract WorkItem");
    let js = async_nats::jetstream::new(client.clone());
    let (stream, sequence) = publish_jetstream_with_retry(&js, &subject, payload).await;
    eprintln!(
        "published document payload-ref WorkItem, stream={} seq={}",
        stream, sequence
    );

    let reply = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("timed out waiting for extract WorkResult")
        .expect("reply stream closed");
    let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
    assert!(
        result.success,
        "expected success, got error={:?}",
        result.error
    );
    assert_eq!(result.request_id, request_id);
    assert_eq!(result.work_item_id, format!("{request_id}.0"));

    let echo: rmpv::Value =
        rmp_serde::from_slice(&result.result_msgpack).expect("decode extract echo");
    assert_eq!(msg_map_get(&echo, "smoke").and_then(msg_as_str), Some("ok"));
    assert_eq!(
        msg_map_get(&echo, "source").and_then(msg_as_str),
        Some("ipc_test_harness")
    );
    let document = msg_map_get(&echo, "extract_document").expect("extract_document echo");
    assert_eq!(
        msg_map_get(document, "present").and_then(msg_as_bool),
        Some(true)
    );
    assert_eq!(
        msg_map_get(document, "data_is_bytes").and_then(msg_as_bool),
        Some(true),
        "Python IPC harness did not receive document.data as bytes; echo={echo:?}",
    );
    assert_eq!(
        msg_map_get(document, "data_len").and_then(msg_as_u64),
        Some(pdf_bytes.len() as u64)
    );
    assert_eq!(
        msg_map_get(document, "format").and_then(msg_as_str),
        Some("pdf")
    );
    assert_eq!(
        msg_map_get(document, "data"),
        Some(&rmpv::Value::Binary(pdf_bytes)),
        "document.data changed before reaching Python IPC; echo={echo:?}",
    );

    let fetch_ms = result
        .payload_fetch_ms
        .expect("payload_fetch_ms should be populated when item is offloaded");
    assert!(
        (0.0..5_000.0).contains(&fetch_ms),
        "payload_fetch_ms out of expected range: {fetch_ms}"
    );

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    let _ = payload_dir;
    sleep(Duration::from_millis(200)).await;
}

// ---------------------------------------------------------------------------
// Concurrent / stress scenarios for the pull loop
//
// These exist because we regressed from "N concurrent requests all succeed
// in ~tens of ms" to "1 succeeds in ~30 ms, N-1 hit 30 s gateway timeout" by
// recreating the async-nats pull stream every iteration with a 1-20 ms
// expiry. Under concurrency any message the server had routed to the
// dropped stream became `ack_pending` until `ack_wait=30s` elapsed.
//
// The floor the tests defend is:
//
//   * a **burst** of N concurrent publishes resolves end-to-end in a wall
//     clock comfortably below `ack_wait` (30 s), with **no redelivery
//     count > 1** on any message (i.e. we never hit the stream-drop path).
//
// Both assertions were false before the long-lived-stream fix and are
// true after it. This is effectively the cheapest stress test that would
// have caught the production regression without the whole helm stack.
// ---------------------------------------------------------------------------

async fn publish_jetstream_with_retry(
    js: &async_nats::jetstream::Context,
    subject: &str,
    payload: Vec<u8>,
) -> (String, u64) {
    let mut last_error = String::new();
    for attempt in 0..50 {
        let ack = js
            .publish(subject.to_string(), payload.clone().into())
            .await
            .expect("jetstream publish");
        match ack.await {
            Ok(ack) => return (ack.stream, ack.sequence),
            Err(e) => {
                last_error = format!("{e:?}");
                if !last_error.contains("StreamNotFound") {
                    panic!("await publish ack: {last_error}");
                }
                eprintln!(
                    "publish ack stream not ready yet (attempt={attempt}, subject={subject})"
                );
                sleep(Duration::from_millis(100)).await;
            }
        }
    }
    panic!("stream was never ready for {subject}: {last_error}");
}

async fn publish_work_item(
    js: &async_nats::jetstream::Context,
    subject: &str,
    request_id: &str,
    model_id: &str,
    normalized: &str,
    pool: &str,
    reply_subject: &str,
) -> (String, u64) {
    publish_work_item_with_admission_pool(
        js,
        subject,
        request_id,
        model_id,
        normalized,
        pool,
        "",
        reply_subject,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn publish_work_item_with_admission_pool(
    js: &async_nats::jetstream::Context,
    subject: &str,
    request_id: &str,
    model_id: &str,
    normalized: &str,
    pool: &str,
    admission_pool: &str,
    reply_subject: &str,
) -> (String, u64) {
    let _ = normalized; // subject is pre-built by caller
    publish_encode_work_item(
        js,
        subject,
        request_id,
        model_id,
        pool,
        admission_pool,
        reply_subject,
        None,
    )
    .await
}

/// `(timestamp, deadline)` for an item published `age_s` ago whose deadline is
/// `budget_s` after publication.
fn deadline_timing(age_s: f64, budget_s: f64) -> Option<(f64, f64)> {
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    Some((now_s - age_s, now_s - age_s + budget_s))
}

#[allow(clippy::too_many_arguments)]
async fn publish_encode_work_item(
    js: &async_nats::jetstream::Context,
    subject: &str,
    request_id: &str,
    model_id: &str,
    pool: &str,
    admission_pool: &str,
    reply_subject: &str,
    timing: Option<(f64, f64)>,
) -> (String, u64) {
    let work_item = encode_work_item(
        request_id,
        model_id,
        pool,
        admission_pool,
        reply_subject,
        timing,
    );
    let payload = rmp_serde::to_vec_named(&work_item).expect("encode WorkItem");
    publish_jetstream_with_retry(js, subject, payload).await
}

fn encode_work_item(
    request_id: &str,
    model_id: &str,
    pool: &str,
    admission_pool: &str,
    reply_subject: &str,
    timing: Option<(f64, f64)>,
) -> WorkItem {
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let (timestamp, deadline) = timing.map_or((now_s, None), |(timestamp, deadline)| {
        (timestamp, Some(deadline))
    });
    WorkItem {
        work_item_id: format!("{request_id}.0"),
        request_id: request_id.into(),
        item_index: 0,
        total_items: 1,
        operation: "encode".into(),
        model_id: model_id.into(),
        profile_id: String::new(),
        engine: String::new(),
        pool_name: pool.into(),
        admission_pool: admission_pool.into(),
        machine_profile: pool.into(),
        item: Some(text_item(format!("concurrent-{request_id}"))),
        payload_ref: None,
        output_types: Some(vec!["dense".into()]),
        instruction: None,
        is_query: false,
        options: None,
        query_item: None,
        query_payload_ref: None,
        score_items: None,
        labels: None,
        output_schema: None,
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: String::new(),
        router_id: "stress-gw".into(),
        accepts_result_chunks: false,
        reply_subject: reply_subject.into(),
        traceparent: None,
        tracestate: None,
        timestamp,
        deadline,
        fallback_reason: None,
        numerical_admission_sha256: None,
    }
}

/// WorkQueue retention removes an item only after its consumer ACKs it, so
/// the sequence disappearing before the harness's slow backend response
/// proves the worker settled the delivery without running it.
async fn assert_acked_before_ipc(
    js: &async_nats::jetstream::Context,
    stream_name: &str,
    sequence: u64,
    what: &str,
) {
    let stream = js.get_stream(stream_name).await.expect("get work stream");
    let ack_deadline = Instant::now() + Duration::from_secs(1);
    loop {
        if stream.get_raw_message(sequence).await.is_err() {
            return;
        }
        assert!(
            Instant::now() < ack_deadline,
            "{what} was not ACK-dropped before the slow backend call"
        );
        sleep(Duration::from_millis(25)).await;
    }
}

/// With `SIE_WORK_DEADLINE_ENFORCE=true`, gateway deadlines and the gateway's
/// request cancel both stop encode work that has not started, while live
/// items, items from a gateway that predates deadlines, items whose deadline
/// exceeds the maximum budget, and generation still run.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn expired_or_cancelled_encode_work_is_acked_before_ipc() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    let generation_model = "Qwen/Qwen3-0.6B";
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start_with_extra_args(
        sock.path.clone(),
        1_500,
        vec![
            "--fake-generate-model".to_string(),
            generation_model.to_string(),
        ],
    )
    .await;
    let pool = "smoke-deadline";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn_with_env(
        &nats.url,
        &sock.path,
        pool,
        bundle,
        probe_port,
        None,
        &[("SIE_WORK_DEADLINE_ENFORCE", "true")],
    );
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());
    let reply_subject = format!("_INBOX.smoke-deadline.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");
    let model = "BAAI/bge-m3";
    let subject = pool_work_subject(pool, pool, bundle, model);

    for (request_id, timing) in [
        ("smoke-deadline-live", deadline_timing(0.0, 120.0)),
        ("smoke-deadline-predates-deadlines", None),
        (
            "smoke-deadline-over-budget",
            deadline_timing(1_000.0, 990.0),
        ),
    ] {
        publish_encode_work_item(
            &js,
            &subject,
            request_id,
            model,
            pool,
            "",
            &reply_subject,
            timing,
        )
        .await;
        let reply = timeout(Duration::from_secs(10), sub.next())
            .await
            .expect("live work must execute")
            .expect("reply stream closed");
        let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
        assert!(result.success);
        assert_eq!(result.request_id, request_id);
    }

    let (stream_name, expired_sequence) = publish_encode_work_item(
        &js,
        &subject,
        "smoke-deadline-expired",
        model,
        pool,
        "",
        &reply_subject,
        deadline_timing(180.0, 120.0),
    )
    .await;
    assert_acked_before_ipc(&js, &stream_name, expired_sequence, "expired encode").await;
    assert!(
        timeout(Duration::from_millis(250), sub.next())
            .await
            .is_err(),
        "expired encode unexpectedly published a result",
    );

    let cancelled_request = "smoke-deadline-cancelled";
    client
        .publish(
            format!("cancel.stress-gw.{cancelled_request}"),
            Vec::new().into(),
        )
        .await
        .expect("publish request cancel");
    client.flush().await.expect("flush request cancel");
    sleep(Duration::from_millis(100)).await;
    let (stream_name, cancelled_sequence) = publish_encode_work_item(
        &js,
        &subject,
        cancelled_request,
        model,
        pool,
        "",
        &reply_subject,
        deadline_timing(0.0, 120.0),
    )
    .await;
    assert_acked_before_ipc(&js, &stream_name, cancelled_sequence, "cancelled encode").await;
    assert!(
        timeout(Duration::from_millis(250), sub.next())
            .await
            .is_err(),
        "cancelled encode unexpectedly published a result",
    );

    let (timestamp, deadline) = deadline_timing(180.0, 120.0).expect("timing");
    let generation_request = "smoke-deadline-generation";
    let generation_work = WorkItem {
        work_item_id: format!("{generation_request}.0"),
        request_id: generation_request.into(),
        item_index: 0,
        total_items: 1,
        operation: "generate".into(),
        model_id: generation_model.into(),
        profile_id: String::new(),
        engine: String::new(),
        pool_name: pool.into(),
        admission_pool: String::new(),
        machine_profile: pool.into(),
        item: None,
        payload_ref: None,
        output_types: None,
        instruction: None,
        is_query: false,
        options: None,
        query_item: None,
        query_payload_ref: None,
        score_items: None,
        labels: None,
        output_schema: None,
        generate: Some(msg_value(serde_json::json!({
            "prompt": "generation keeps its own timeout contract",
            "max_new_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
        }))),
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: String::new(),
        router_id: "stress-gw".into(),
        accepts_result_chunks: false,
        reply_subject: reply_subject.clone(),
        traceparent: None,
        tracestate: None,
        timestamp,
        deadline: Some(deadline),
        fallback_reason: None,
        numerical_admission_sha256: None,
    };
    let payload = rmp_serde::to_vec_named(&generation_work).expect("encode generate WorkItem");
    let generation_subject =
        worker_work_subject(pool, pool, bundle, generation_model, "smoke-worker");
    let _ = publish_jetstream_with_retry(&js, &generation_subject, payload).await;
    let reply = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("an expired generation item is not dropped by the work-item deadline")
        .expect("reply stream closed");
    let body: serde_json::Value =
        rmp_serde::from_slice(&reply.payload).expect("decode raw generate payload");
    assert_eq!(body["request_id"], generation_request);

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

/// By default deadline enforcement is off: an expired encode item is counted
/// and logged but still executes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn expired_encode_work_executes_while_deadline_enforcement_is_off() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start(sock.path.clone()).await;
    let pool = "smoke-deadline-shadow";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());
    let reply_subject = format!("_INBOX.smoke-deadline-shadow.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");
    let model = "BAAI/bge-m3";
    publish_encode_work_item(
        &js,
        &pool_work_subject(pool, pool, bundle, model),
        "smoke-deadline-shadow-expired",
        model,
        pool,
        "",
        &reply_subject,
        deadline_timing(180.0, 120.0),
    )
    .await;
    let reply = timeout(Duration::from_secs(10), sub.next())
        .await
        .expect("expired work executes while enforcement is off")
        .expect("reply stream closed");
    let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
    assert!(result.success);
    assert_eq!(result.request_id, "smoke-deadline-shadow-expired");

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pool_admission_pauses_until_gateway_assigns_worker() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let pool = "gated";
    let worker_id = "smoke-worker";
    let gateway = GatewayPoolHarness::start(pool, worker_id, pool).await;

    let nats = NatsHarness::start().await;
    let sock = ShortSocket::new("ipc.sock");
    let _python = PythonHarness::start(sock.path.clone()).await;

    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn_with_env(
        &nats.url,
        &sock.path,
        pool,
        bundle,
        probe_port,
        None,
        &[
            ("SIE_GATEWAY_URL", gateway.url.as_str()),
            ("SIE_POOL_ADMISSION_CHECK_INTERVAL_S", "1"),
            ("SIE_POOL_ADMISSION_PAUSE_S", "0.1"),
            ("SIE_POOL_ADMISSION_STALE_AFTER_S", "0"),
            ("SIE_NAK_DELAY_S", "0.1"),
        ],
    );
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());

    let reply_subject = format!("_INBOX.gated.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    let model_id = "BAAI/bge-m3";
    let normalized = "BAAI__bge-m3";
    let subject = pool_work_subject(pool, pool, bundle, model_id);
    publish_work_item(
        &js,
        &subject,
        "gated-req-1",
        model_id,
        normalized,
        pool,
        &reply_subject,
    )
    .await;

    match timeout(Duration::from_millis(700), sub.next()).await {
        Err(_) => {}
        Ok(Some(msg)) => panic!(
            "worker pulled while not assigned; payload bytes={}",
            msg.payload.len()
        ),
        Ok(None) => panic!("reply subscription closed while worker was not assigned"),
    }

    gateway.set_assigned(true);
    let reply = timeout(Duration::from_secs(5), sub.next())
        .await
        .expect("timed out waiting for WorkResult after assignment")
        .expect("reply stream closed after assignment");
    let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
    assert!(
        result.success,
        "expected success after assignment, got error={:?}",
        result.error
    );
    assert_eq!(result.request_id, "gated-req-1");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn logical_pool_admission_naks_until_assigned_worker_serves_item() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let physical_pool = "default";
    let logical_pool = "tenant-a";
    let worker_id = "smoke-worker";
    let gateway = GatewayPoolHarness::start_with_queue_pool(
        logical_pool,
        physical_pool,
        worker_id,
        physical_pool,
    )
    .await;

    let nats = NatsHarness::start().await;
    let sock = ShortSocket::new("ipc.sock");
    let _python = PythonHarness::start(sock.path.clone()).await;

    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn_with_env(
        &nats.url,
        &sock.path,
        physical_pool,
        bundle,
        probe_port,
        None,
        &[
            ("SIE_GATEWAY_URL", gateway.url.as_str()),
            ("SIE_POOL_ADMISSION_CHECK_INTERVAL_S", "1"),
            ("SIE_POOL_ADMISSION_PAUSE_S", "0.1"),
            ("SIE_POOL_ADMISSION_STALE_AFTER_S", "0"),
            ("SIE_NAK_DELAY_S", "0.1"),
        ],
    );
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());
    let reply_subject = format!("_INBOX.logical.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    let model_id = "BAAI/bge-m3";
    let normalized = "BAAI__bge-m3";
    let subject = pool_work_subject(physical_pool, physical_pool, bundle, model_id);
    publish_work_item_with_admission_pool(
        &js,
        &subject,
        "logical-req-1",
        model_id,
        normalized,
        physical_pool,
        logical_pool,
        &reply_subject,
    )
    .await;

    match timeout(Duration::from_millis(700), sub.next()).await {
        Err(_) => {}
        Ok(Some(msg)) => panic!(
            "worker served logical pool before assignment; payload bytes={}",
            msg.payload.len()
        ),
        Ok(None) => panic!("reply subscription closed before logical assignment"),
    }

    gateway.set_assigned(true);
    let reply = timeout(Duration::from_secs(5), sub.next())
        .await
        .expect("timed out waiting for WorkResult after logical assignment")
        .expect("reply stream closed after logical assignment");
    let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
    assert!(
        result.success,
        "expected success after logical assignment, got error={:?}",
        result.error
    );
    assert_eq!(result.request_id, "logical-req-1");
}

/// Fire N concurrent publishes on distinct reply subjects and assert that
/// **every one** gets a reply within a budget well short of `ack_wait`.
///
/// Regression guard: the pre-fix code reliably failed this at N >= 2 with
/// 1 reply arriving fast and the rest timing out after 30 s. Anything
/// near that pattern re-appearing should trip this test.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stress_concurrent_requests_do_not_stall_on_ack_wait() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    const CONCURRENCY: usize = 16;
    // Budget must be comfortably below `ack_wait=30s`. The pre-fix code
    // took ~30.002 s to service the N-1 stragglers; 10 s gives us a 20 s
    // margin while being forgiving of CI noise.
    const REPLY_BUDGET: Duration = Duration::from_secs(10);

    let nats = NatsHarness::start().await;
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start(sock.path.clone()).await;

    let pool = "stress";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());

    let model_id = "BAAI/bge-m3";
    let normalized = "BAAI__bge-m3";
    let subject = pool_work_subject(pool, pool, bundle, model_id);

    // One subscription per request on a unique inbox; collect all N in a
    // concurrent `JoinSet` so the publishes are temporally clustered.
    let mut join = tokio::task::JoinSet::new();
    let start = Instant::now();
    for i in 0..CONCURRENCY {
        let reply_subject = format!("_INBOX.stress.{}", uuid::Uuid::new_v4());
        let mut sub = client
            .subscribe(reply_subject.clone())
            .await
            .expect("subscribe reply");
        let subject = subject.clone();
        let model_id = model_id.to_string();
        let normalized = normalized.to_string();
        let pool = pool.to_string();
        let js = js.clone();
        join.spawn(async move {
            let request_id = format!("stress-req-{i}");
            publish_work_item(
                &js,
                &subject,
                &request_id,
                &model_id,
                &normalized,
                &pool,
                &reply_subject,
            )
            .await;
            let msg = timeout(REPLY_BUDGET, sub.next())
                .await
                .unwrap_or_else(|_| {
                    panic!(
                        "request {request_id} did not receive a WorkResult within {:?} \
                         (pre-fix regression would stall here at ~30s)",
                        REPLY_BUDGET,
                    )
                })
                .expect("reply stream closed");
            let result: WorkResult =
                rmp_serde::from_slice(&msg.payload).expect("decode WorkResult");
            assert!(
                result.success,
                "request {} got success=false: {:?}",
                request_id, result.error,
            );
            assert_eq!(result.request_id, request_id);
            result
        });
    }

    let mut seen = 0usize;
    while let Some(res) = join.join_next().await {
        res.expect("stress task panicked");
        seen += 1;
    }
    assert_eq!(seen, CONCURRENCY, "missing replies");

    let elapsed = start.elapsed();
    // Global wall-clock guard. Even with 1 ms per request serially this
    // should finish fast; 10 s is the ack_wait safety rail.
    assert!(
        elapsed < Duration::from_secs(15),
        "concurrent burst took {:?} (pre-fix would be ~30s)",
        elapsed,
    );

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

/// Stands in for the network between the sidecar and NATS. Once `Vanished`, the
/// first connection stays open but delivers nothing in either direction, as when
/// the server's machine is lost. Later connections work.
struct VanishingLink {
    url: String,
    state: tokio::sync::watch::Sender<Link>,
    connections: tokio::sync::watch::Receiver<u32>,
}

#[derive(Clone, Copy, PartialEq)]
enum Link {
    Up,
    /// NATS still reaches the sidecar, but what the sidecar sends is lost.
    SidecarUnheard,
    Vanished,
}

impl VanishingLink {
    async fn start(nats_port: u16) -> Self {
        Self::with_dead_attempts(nats_port, 0).await
    }

    /// After the loss, the first `dead` connection attempts get no answer.
    async fn with_dead_attempts(nats_port: u16, dead: u32) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind link");
        let url = format!("nats://{}", listener.local_addr().expect("link address"));
        let (state, _) = tokio::sync::watch::channel(Link::Up);
        let (accepted, connections) = tokio::sync::watch::channel(0);
        let states = state.clone();
        tokio::spawn(async move {
            while let Ok((mut sidecar, _)) = listener.accept().await {
                let earlier = *accepted.borrow();
                let can_vanish = earlier == 0;
                accepted.send_modify(|count| *count += 1);
                let mut state = states.subscribe();
                tokio::spawn(async move {
                    if (1..=dead).contains(&earlier) {
                        let _unanswered = sidecar;
                        return std::future::pending().await;
                    }
                    let mut nats = tokio::net::TcpStream::connect(("127.0.0.1", nats_port))
                        .await
                        .expect("connect to nats-server");
                    let state = tokio::select! {
                        _ = tokio::io::copy_bidirectional(&mut sidecar, &mut nats) => return,
                        Ok(state) = state.wait_for(|state| *state != Link::Up && can_vanish) => *state,
                    };
                    // Keep reading, so that neither side sees a full socket.
                    let (mut from_sidecar, mut to_sidecar) = sidecar.split();
                    let (mut from_nats, _to_nats) = nats.split();
                    let (mut sink, mut nats_sink) = (tokio::io::sink(), tokio::io::sink());
                    let discard = tokio::io::copy(&mut from_sidecar, &mut sink);
                    if state == Link::SidecarUnheard {
                        let _ =
                            tokio::join!(discard, tokio::io::copy(&mut from_nats, &mut to_sidecar));
                    } else {
                        let _ =
                            tokio::join!(discard, tokio::io::copy(&mut from_nats, &mut nats_sink));
                    }
                });
            }
        });
        Self {
            url,
            state,
            connections,
        }
    }

    fn set(&self, state: Link) {
        self.state.send_replace(state);
    }

    async fn replaced(&mut self) {
        timeout(
            Duration::from_secs(10),
            self.connections.wait_for(|count| *count > 1),
        )
        .await
        .expect("the sidecar reconnects")
        .expect("link");
    }
}

/// The items of `stream` that its consumers delivered and that are not yet
/// acknowledged.
async fn unacknowledged_deliveries(stream: &async_nats::jetstream::stream::Stream) -> usize {
    stream
        .consumers()
        .map(|info| info.expect("consumer info").num_ack_pending)
        .fold(0, |total, pending| async move { total + pending })
        .await
}

/// The sidecar notices a vanished server after 3 s and then sends the results
/// that went to the old connection again. Only work that JetStream
/// delivered to that connection, until the open pull requests expired (200 ms),
/// waits for its redelivery.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn work_is_answered_soon_after_the_sidecars_nats_server_vanishes() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    const REQUESTS: u32 = 250;
    const VANISH_AT: u32 = 50;
    const INTERVAL: Duration = Duration::from_millis(20);
    const ANSWER_BUDGET: Duration = Duration::from_secs(5);
    const PULL_EXPIRY: Duration = Duration::from_millis(200);
    const MARGIN: Duration = Duration::from_millis(100);

    let nats = NatsHarness::start().await;
    let link = VanishingLink::start(nats.port).await;
    let sock = ShortSocket::new("ipc.sock");
    let _python = PythonHarness::start(sock.path.clone()).await;
    let (pool, bundle, model_id) = ("vanish", "default", "BAAI/bge-m3");
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&link.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());
    let subject = pool_work_subject(pool, pool, bundle, model_id);
    let mut requests = tokio::task::JoinSet::new();
    let mut ticks = tokio::time::interval(INTERVAL);
    let mut vanished_at = None;
    for index in 0..REQUESTS {
        ticks.tick().await;
        if index == VANISH_AT {
            link.set(Link::Vanished);
            vanished_at = Some(Instant::now());
        }
        let (client, js, subject) = (client.clone(), js.clone(), subject.clone());
        requests.spawn(async move {
            let request_id = format!("vanish-{index}");
            let reply = format!("_INBOX.vanish.{request_id}");
            let mut answers = client.subscribe(reply.clone()).await.expect("subscribe");
            let sent = Instant::now();
            publish_work_item(&js, &subject, &request_id, model_id, "", pool, &reply).await;
            let answer = timeout(ANSWER_BUDGET, answers.next()).await;
            (sent, answer.is_ok())
        });
    }
    let vanished_at = vanished_at.expect("the server vanished");
    let outcomes = requests.join_all().await;

    let undelivered = vanished_at - MARGIN..vanished_at + PULL_EXPIRY + MARGIN;
    let unanswered: Vec<_> = outcomes
        .iter()
        .filter(|(_, answered)| !answered)
        .map(|(sent, _)| *sent)
        .collect();
    let too_late: Vec<_> = unanswered
        .iter()
        .filter(|sent| !undelivered.contains(*sent))
        .map(|sent| sent.saturating_duration_since(vanished_at))
        .collect();
    assert!(
        too_late.is_empty(),
        "{} requests outside the pull expiry took over {ANSWER_BUDGET:?}: {too_late:?}",
        too_late.len()
    );
}

/// A gateway that lost the same server may reconnect after the sidecar, and then
/// it misses the first copy of each result.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn results_reach_a_gateway_that_reconnects_after_the_sidecar() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;
    // Long enough to lose the sidecar's link while the model runs.
    const MODEL_DELAY_MS: u64 = 1000;

    let nats = NatsHarness::start().await;
    let mut link = VanishingLink::start(nats.port).await;
    let sock = ShortSocket::new("ipc.sock");
    let _python = PythonHarness::start_with_delay_ms(sock.path.clone(), MODEL_DELAY_MS).await;
    let (pool, bundle, model_id) = ("late", "default", "BAAI/bge-m3");
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&link.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());
    let subject = pool_work_subject(pool, pool, bundle, model_id);
    let publish = async |request_id: &str| {
        let reply = format!("_INBOX.late.{request_id}");
        publish_work_item(&js, &subject, request_id, model_id, "", pool, &reply).await;
    };
    publish("warm-up").await;
    let mut stream = js
        .get_stream(format!("WORK_POOL_{pool}"))
        .await
        .expect("stream");
    timeout(Duration::from_secs(10), async {
        while stream.info().await.expect("stream info").state.messages > 0 {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the warm-up is acknowledged");

    // The item must reach the sidecar over the connection that loses its ACK.
    // Once the sidecar is unheard its pull requests are lost too, so an item
    // published after that is delivered over the new connection and
    // acknowledged there. So the item is delivered first, and the sidecar is
    // unheard while the model runs.
    publish("lost-with-its-ack").await;
    timeout(Duration::from_secs(10), async {
        while unacknowledged_deliveries(&stream).await == 0 {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the item is delivered");
    link.set(Link::SidecarUnheard);
    link.replaced().await;
    publish("sent-after-the-reconnect").await;
    sleep(Duration::from_millis(1200)).await;

    let mut answers = client.subscribe("_INBOX.late.>").await.expect("subscribe");
    let mut missing = HashSet::from([
        "_INBOX.late.lost-with-its-ack".to_string(),
        "_INBOX.late.sent-after-the-reconnect".to_string(),
    ]);
    let all_answered = timeout(Duration::from_secs(3), async {
        while !missing.is_empty() {
            let answer = answers.next().await.expect("answer");
            missing.remove(answer.subject.as_str());
        }
    })
    .await;
    assert!(all_answered.is_ok(), "no answer for {missing:?}");

    assert_eq!(
        stream.info().await.expect("stream info").state.messages,
        1,
        "the lost ACK is not repeated, so that JetStream can still redeliver"
    );
}

/// The sidecar and a gateway lose the same server while a slow model runs, and
/// the gateway is back later. Every request must be answered, at the latest by a
/// redelivery.
async fn assert_no_answer_is_lost(
    pool: &'static str,
    gateway: async_nats::ConnectOptions,
    dead_attempts: u32,
) {
    const REQUESTS: usize = 120;
    const VANISH_AT: usize = 40;
    const INTERVAL: Duration = Duration::from_millis(50);
    const MODEL_DELAY_MS: u64 = 800;
    const REDELIVERED_BY: Duration = Duration::from_secs(45);

    let nats = NatsHarness::start().await;
    let worker_link = VanishingLink::start(nats.port).await;
    let gateway_link = VanishingLink::with_dead_attempts(nats.port, dead_attempts).await;
    let sock = ShortSocket::new("ipc.sock");
    let _python = PythonHarness::start_with_delay_ms(sock.path.clone(), MODEL_DELAY_MS).await;
    let (bundle, model_id) = ("default", "BAAI/bge-m3");
    let probe_port = find_free_tcp_port();
    let _worker =
        WorkerHarness::spawn(&worker_link.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let gateway = gateway.connect(&gateway_link.url).await.expect("gateway");
    let inbox = format!("_INBOX.{pool}");
    let mut answers = gateway
        .subscribe(format!("{inbox}.>"))
        .await
        .expect("subscribe");
    gateway.flush().await.expect("flush");
    let observer = async_nats::connect(&nats.url).await.expect("observer");
    let js = async_nats::jetstream::new(observer);
    let subject = pool_work_subject(pool, pool, bundle, model_id);

    let mut missing: HashSet<String> = (0..REQUESTS).map(|i| format!("{inbox}.r{i}")).collect();
    let publish = async {
        let mut ticks = tokio::time::interval(INTERVAL);
        for index in 0..REQUESTS {
            ticks.tick().await;
            if index == VANISH_AT {
                worker_link.set(Link::Vanished);
                gateway_link.set(Link::Vanished);
            }
            let request_id = format!("r{index}");
            let reply = format!("{inbox}.{request_id}");
            publish_work_item(&js, &subject, &request_id, model_id, "", pool, &reply).await;
        }
    };
    let collect = timeout(REDELIVERED_BY, async {
        while !missing.is_empty() {
            let answer = answers.next().await.expect("answer");
            missing.remove(answer.subject.as_str());
        }
    });
    let _ = tokio::join!(publish, collect);
    assert!(
        missing.is_empty(),
        "{pool}: {} answers were lost: {missing:?}",
        missing.len()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_answer_is_lost_when_a_gateway_reconnects_after_the_sidecar() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let current = async_nats::ConnectOptions::new()
        .ping_interval(Duration::from_secs(1))
        .connection_timeout(Duration::from_secs(1))
        .reconnect_delay_callback(|_| Duration::from_millis(100));
    // Before this limit was shortened: noticed after 6 s, then a wait of 2 s.
    let older = async_nats::ConnectOptions::new()
        .ping_interval(Duration::from_secs(2))
        .reconnect_delay_callback(|_| Duration::from_secs(2));
    tokio::join!(
        assert_no_answer_is_lost("gateway-two-dead-attempts", current, 2),
        assert_no_answer_is_lost("gateway-older", older, 0),
    );
}

/// A gateway that alone lost its server missed results whose work is already
/// acknowledged, so JetStream does not redeliver it. The gateway asks for them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_gateway_gets_the_results_it_missed_when_it_asks() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    let sock = ShortSocket::new("ipc.sock");
    let _python = PythonHarness::start(sock.path.clone()).await;
    let (pool, bundle, model_id) = ("missed", "default", "BAAI/bge-m3");
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());
    let subject = pool_work_subject(pool, pool, bundle, model_id);
    for reply in ["_INBOX.gw.r0", "_INBOX.gw.r1", "_INBOX.other.r1"] {
        let request_id = reply.rsplit('.').next().expect("request id");
        publish_work_item(&js, &subject, request_id, model_id, "", pool, reply).await;
    }
    let mut stream = js
        .get_stream(format!("WORK_POOL_{pool}"))
        .await
        .expect("stream");
    timeout(Duration::from_secs(10), async {
        while stream.info().await.expect("stream info").state.messages > 0 {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("all work is acknowledged");

    let mut answers = client.subscribe("_INBOX.*.*").await.expect("subscribe");
    let question = rmp_serde::to_vec_named(&serde_json::json!({
        "requests": [
            {"request_id": "r1", "items": [0]},
            {"request_id": "unknown", "items": [0, 1]},
        ]
    }))
    .expect("encode");
    // The NATS server delivers stored messages with a reply subject. Only the
    // gateway may ask.
    client
        .publish_with_reply(
            "results_wanted.gw",
            "_INBOX.forged.x",
            question.clone().into(),
        )
        .await
        .expect("publish");
    let mut answer = async || timeout(Duration::from_secs(1), answers.next()).await;
    assert!(answer().await.is_err(), "nobody asked");

    client
        .publish("results_wanted.gw", question.into())
        .await
        .expect("publish");
    let again = answer()
        .await
        .expect("the result is sent again")
        .expect("answer");
    assert_eq!(again.subject.as_str(), "_INBOX.gw.r1");
    let result: WorkResult = rmp_serde::from_slice(&again.payload).expect("WorkResult");
    assert!(result.success);
    assert_eq!((result.request_id.as_str(), result.item_index), ("r1", 0));
    assert!(answer().await.is_err(), "only what the gateway named");
}

/// Sustained-load variant: many publishes spread over a few seconds (so
/// the adaptive quantum controller actually warms up). Guards against a
/// regression where the quantum grows without bound and steady-state
/// throughput collapses.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stress_sustained_load_finishes_within_budget() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    const TOTAL: usize = 200;
    const INTER_PUBLISH_MS: u64 = 10; // 100 req/s offered load
    const BUDGET: Duration = Duration::from_secs(15);

    let nats = NatsHarness::start().await;
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start(sock.path.clone()).await;

    let pool = "stress-sustained";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());

    let model_id = "BAAI/bge-m3";
    let normalized = "BAAI__bge-m3";
    let subject = pool_work_subject(pool, pool, bundle, model_id);

    let mut join = tokio::task::JoinSet::new();
    let start = Instant::now();
    for i in 0..TOTAL {
        let reply_subject = format!("_INBOX.stress-sus.{}", uuid::Uuid::new_v4());
        let mut sub = client
            .subscribe(reply_subject.clone())
            .await
            .expect("subscribe reply");
        let subject = subject.clone();
        let model_id = model_id.to_string();
        let normalized = normalized.to_string();
        let pool = pool.to_string();
        let js = js.clone();
        join.spawn(async move {
            let request_id = format!("sustained-{i}");
            publish_work_item(
                &js,
                &subject,
                &request_id,
                &model_id,
                &normalized,
                &pool,
                &reply_subject,
            )
            .await;
            let msg = timeout(Duration::from_secs(10), sub.next())
                .await
                .unwrap_or_else(|_| panic!("sustained request {request_id} timed out"))
                .expect("reply stream closed");
            let result: WorkResult =
                rmp_serde::from_slice(&msg.payload).expect("decode WorkResult");
            assert!(
                result.success,
                "request {request_id} failed: {:?}",
                result.error
            );
        });
        sleep(Duration::from_millis(INTER_PUBLISH_MS)).await;
    }

    let mut seen = 0usize;
    while let Some(res) = join.join_next().await {
        res.expect("sustained task panicked");
        seen += 1;
    }
    assert_eq!(seen, TOTAL, "missing replies under sustained load");

    let elapsed = start.elapsed();
    assert!(
        elapsed < BUDGET,
        "sustained load of {TOTAL} req took {:?}, budget {:?}",
        elapsed,
        BUDGET,
    );

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

/// Pool integration test. Drives a burst of requests across **multiple
/// distinct model IDs** with Python artificially slowed to 150ms/RPC,
/// and asserts the IPC pool is what enables concurrency between model
/// groups.
///
/// Design notes:
/// - The Rust dispatcher intentionally **batches requests targeting
///   the same model into a single IPC call** (that's the whole point
///   of the adaptive batcher). A naive "fire 8 requests to the same
///   model" test would therefore observe `inflight=1` even with a
///   4-slot pool, because there's only one `RunBatch` RPC to issue for
///   that group. The test used to fail for exactly that reason.
/// - To actually exercise the pool we need ≥ 2 **distinct model
///   groups** running concurrently through the dispatcher. With N
///   models, the dispatcher's `EnsureModelReady` + `RunBatch`
///   for each group become independent RPCs that the pool should run
///   in parallel.
/// - Python-side delay (via `--per-request-delay-ms`) makes serial and
///   concurrent execution distinguishable by wall-clock time.
///
/// Assertions:
/// 1. All requests succeed.
/// 2. End-to-end latency is under a budget that only holds if the model
///    groups ran in parallel (vs. serialized).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pool_enables_concurrent_in_flight_ipc() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    const POOL_SIZE: usize = 4;
    // Four distinct models → four independent dispatcher model groups
    // → at least four parallel IPC calls if the pool works.
    const MODELS: &[(&str, &str)] = &[
        ("BAAI/bge-m3", "BAAI__bge-m3"),
        ("BAAI/bge-small-en", "BAAI__bge-small-en"),
        (
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers__all-MiniLM-L6-v2",
        ),
        ("intfloat/e5-base-v2", "intfloat__e5-base-v2"),
    ];
    const PYTHON_DELAY_MS: u64 = 150;
    // Serialized floor: MODELS.len() groups × (EnsureModelReady +
    // RunBatch) × PYTHON_DELAY_MS ≈ 4 × 2 × 150ms = 1.2s
    // minimum if everything ran on one socket.
    //  Parallel floor with 4-slot pool: ~2 × 150ms (ensure then process)
    // for each group running in parallel + dispatcher/NATS overhead,
    // comfortably under 1.5s in practice.
    const BUDGET: Duration = Duration::from_millis(1500);

    let nats = NatsHarness::start().await;
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start_with_delay_ms(sock.path.clone(), PYTHON_DELAY_MS).await;

    let pool = "pool-integ";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let pool_size_str = POOL_SIZE.to_string();
    let _worker = WorkerHarness::spawn_with_env(
        &nats.url,
        &sock.path,
        pool,
        bundle,
        probe_port,
        None,
        &[
            ("SIE_IPC_POOL_SIZE", pool_size_str.as_str()),
            ("SIE_MAX_CONCURRENT_BATCHES", pool_size_str.as_str()),
        ],
    );
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());

    // Fire 2 requests per model = 8 total requests across 4 groups.
    let mut join = tokio::task::JoinSet::new();
    let start = Instant::now();
    for (idx, (model_id, normalized)) in MODELS.iter().enumerate() {
        for rep in 0..2 {
            let reply_subject = format!("_INBOX.pool.{}", uuid::Uuid::new_v4());
            let mut sub = client
                .subscribe(reply_subject.clone())
                .await
                .expect("subscribe reply");
            let subject = pool_work_subject(pool, pool, bundle, model_id);
            let model_id = (*model_id).to_string();
            let normalized = (*normalized).to_string();
            let pool = pool.to_string();
            let js = js.clone();
            let request_id = format!("pool-req-{idx}-{rep}");
            join.spawn(async move {
                publish_work_item(
                    &js,
                    &subject,
                    &request_id,
                    &model_id,
                    &normalized,
                    &pool,
                    &reply_subject,
                )
                .await;
                let msg = timeout(Duration::from_secs(10), sub.next())
                    .await
                    .unwrap_or_else(|_| panic!("pool request {request_id} timed out"))
                    .expect("reply stream closed");
                let result: WorkResult =
                    rmp_serde::from_slice(&msg.payload).expect("decode WorkResult");
                assert!(
                    result.success,
                    "request {request_id} failed: {:?}",
                    result.error
                );
            });
        }
    }
    let total = MODELS.len() * 2;
    let mut seen = 0usize;
    while let Some(res) = join.join_next().await {
        res.expect("pool task panicked");
        seen += 1;
    }
    let elapsed = start.elapsed();
    assert_eq!(seen, total);

    // Latency budget — only meetable with parallel IPC.
    assert!(
        elapsed < BUDGET,
        "concurrent burst across {} model groups took {:?}; budget {:?}. \
         Serialized (pool=1) would take ≥ {} × 2 × {}ms = {:?} in Python \
         delay alone. A budget miss here means the IPC pool regressed.",
        MODELS.len(),
        elapsed,
        BUDGET,
        MODELS.len(),
        PYTHON_DELAY_MS,
        Duration::from_millis((MODELS.len() as u64) * 2 * PYTHON_DELAY_MS),
    );

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

// ---------------------------------------------------------------------------
// Rust-side prepared_tokens round-trip
// ---------------------------------------------------------------------------

/// End-to-end smoke test for the Rust-side `prepared_tokens` hand-off.
///
/// What this proves on top of the baseline encode test:
///   * The Python `EnsureModelReady` descriptor is honored by the worker:
///     the named model's `tokenizer.json` is loaded and registered.
///   * For a plain-text encode request with no instruction/template and
///     `is_query = false`, the dispatcher pre-tokenizes the text in Rust
///     and attaches a `PreparedTokens` payload to the outgoing
///     encode item inside the outgoing `RunBatch` IPC call.
///   * The Python IPC stub (`_ipc_test_harness`) receives
///     `prepared_tokens` on the `EncodeBatchItem`, and echoes back the
///     tokenizer id, the first `input_ids` sequence, and the configured
///     `max_seq_len` so we can assert on it here.
///
/// What it does **not** prove:
///   * That the Python fast-path actually accepts the hand-off and skips
///     its own tokenizer — that's covered in Python unit tests. The
///     harness runs no real adapter, so we just verify the Rust side
///     populated the wire field end-to-end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn smoke_prepared_tokens_round_trip_through_rust_worker() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    // 1. Materialise a tiny WordLevel tokenizer on disk. The vocab is
    //    chosen so "hello world" tokenizes deterministically to [1, 2].
    const TINY_TOKENIZER_JSON: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": { "type": "Whitespace" },
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": { "[UNK]": 0, "hello": 1, "world": 2 },
    "unk_token": "[UNK]"
  }
}"#;
    let tok_dir = tempfile::Builder::new()
        .prefix("siews-tok-")
        .tempdir_in("/tmp")
        .expect("tokenizer tempdir");
    let tok_path = tok_dir.path().join("tokenizer.json");
    std::fs::write(&tok_path, TINY_TOKENIZER_JSON).expect("write tokenizer.json");

    // 2. NATS + Python IPC harness.
    let nats = NatsHarness::start().await;
    eprintln!("nats: {} (port {})", nats.url, nats.port);

    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start_with_descriptor(sock.path.clone(), &tok_path, 64).await;
    eprintln!("python harness: socket={}", python.socket_path.display());

    // 3. Start the worker-sidecar. The Python harness returns a
    //    ModelDescriptor pointing at our tiny tokenizer. Pick a custom
    //    max_seq_len (64) so we can assert it round-trips through
    //    PreparedTokens.max_seq_len.
    let model_id = "tiny-prepared-tokens";
    let pool = "smoke-pt";
    let bundle = "default";
    let probe_port = find_free_tcp_port();

    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);

    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let reply_subject = format!("_INBOX.smoke-pt.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    // 4. Publish a plain-text encode WorkItem that satisfies the
    //    Rust-tokenisation safety rules (text-only, no instruction,
    //    is_query = false) so the dispatcher actually pre-tokenizes.
    let subject = pool_work_subject(pool, pool, bundle, model_id);
    let request_id = "smoke-pt-req-1";
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let work_item = WorkItem {
        work_item_id: format!("{request_id}.0"),
        request_id: request_id.into(),
        item_index: 0,
        total_items: 1,
        operation: "encode".into(),
        model_id: model_id.into(),
        profile_id: String::new(),
        engine: String::new(),
        pool_name: pool.into(),
        admission_pool: String::new(),
        machine_profile: pool.into(),
        item: Some(text_item("hello world")),
        payload_ref: None,
        output_types: Some(vec!["dense".into()]),
        instruction: None,
        is_query: false,
        options: None,
        query_item: None,
        query_payload_ref: None,
        score_items: None,
        labels: None,
        output_schema: None,
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: String::new(),
        router_id: "smoke-gw".into(),
        accepts_result_chunks: false,
        reply_subject: reply_subject.clone(),
        traceparent: None,
        tracestate: None,
        timestamp: now_s - 0.25,
        deadline: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    };
    let payload = rmp_serde::to_vec_named(&work_item).expect("encode WorkItem");
    let js = async_nats::jetstream::new(client.clone());
    let _ = publish_jetstream_with_retry(&js, &subject, payload).await;

    // 5. Collect the reply and decode the canned echo from the harness.
    let reply = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("timed out waiting for WorkResult")
        .expect("reply stream closed");
    let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
    assert!(
        result.success,
        "expected success, got error={:?}",
        result.error
    );
    assert_eq!(result.request_id, request_id);
    assert!(!result.result_msgpack.is_empty(), "result_msgpack is empty");

    let canned: serde_json::Value =
        rmp_serde::from_slice(&result.result_msgpack).expect("decode canned");
    eprintln!("canned echo: {canned}");

    // 6. Assertions on the echoed prepared_tokens block — this is the
    //    evidence that the Rust dispatcher actually populated
    //    `prepared_tokens` on the IPC request and that the Python stub
    //    deserialised it back into an `EncodeBatchItem`.
    let pt = canned
        .get("prepared_tokens")
        .expect("canned payload missing `prepared_tokens`");
    assert_eq!(
        pt.get("present").and_then(|v| v.as_bool()),
        Some(true),
        "Rust dispatcher did not attach prepared_tokens for a plain-text encode. \
         Check ModelDescriptor ingestion or the safety gates in \
         Dispatcher::maybe_prepare_encode_tokens. Full echo: {canned}",
    );

    let tokenizer_id = pt
        .get("tokenizer_id")
        .and_then(|v| v.as_str())
        .expect("tokenizer_id should be a string when prepared_tokens is present");
    assert_eq!(
        tokenizer_id.len(),
        32,
        "tokenizer_id should be a 32-char blake3 prefix, got {tokenizer_id:?}",
    );
    assert!(
        tokenizer_id.chars().all(|c| c.is_ascii_hexdigit()),
        "tokenizer_id should be hex-only, got {tokenizer_id:?}",
    );

    assert_eq!(
        pt.get("max_seq_len").and_then(|v| v.as_u64()),
        Some(64),
        "max_seq_len did not round-trip from ModelDescriptor. echo: {canned}",
    );

    // "hello world" against the tiny vocab = [1, 2]. The WordLevel model
    // has no special tokens / post-processor, so this is exact.
    let ids = pt
        .get("input_ids_first_seq")
        .and_then(|v| v.as_array())
        .expect("input_ids_first_seq should be a list");
    let ids: Vec<u64> = ids
        .iter()
        .map(|v| v.as_u64().expect("input id is a non-negative int"))
        .collect();
    assert_eq!(
        ids,
        vec![1u64, 2u64],
        "tokenized ids for `hello world` should be [1, 2] against the tiny \
         vocab (hello=1, world=2). Got {ids:?} — tokenizer loading or \
         tokenize_no_pad semantics regressed.",
    );

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    let _ = tok_dir;
    sleep(Duration::from_millis(200)).await;
}

// ---------------------------------------------------------------------------
// Rust scheduler smoke tests.
//
// Since the scheduler is always-on now (no `SIE_RUST_SCHEDULER_MODELS`
// gate), every request routes through batch formation → `RunBatch` IPC →
// the Python stub's `process_*_batch` handler. The tests below cover the
// surface the original encode smoke test doesn't exercise:
//
//   * the score path (which forces `LoraKey::base` regardless of
//     `options["lora"]`),
//   * the extract path (ExtractBatchItem shape is distinct),
//   * concurrent-item coalescing into a single RunBatch (the whole
//     reason the scheduler exists).
//
// Canonical queue and batch observations now leave through OTLP and are covered
// by focused in-memory exporter tests. These smokes retain only functional
// scheduler assertions and unrelated diagnostic checks.
// ---------------------------------------------------------------------------

/// Publish a score WorkItem that carries an inline query + one score
/// item (no payload_ref indirection). Mirrors `publish_work_item` but
/// for the score shape.
async fn publish_score_work_item(
    js: &async_nats::jetstream::Context,
    subject: &str,
    request_id: &str,
    model_id: &str,
    pool: &str,
    reply_subject: &str,
) {
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let work_item = WorkItem {
        work_item_id: format!("{request_id}.0"),
        request_id: request_id.into(),
        item_index: 0,
        total_items: 1,
        operation: "score".into(),
        model_id: model_id.into(),
        profile_id: String::new(),
        engine: String::new(),
        pool_name: pool.into(),
        admission_pool: String::new(),
        machine_profile: pool.into(),
        item: None,
        payload_ref: None,
        output_types: None,
        instruction: None,
        is_query: false,
        options: None,
        query_item: Some(text_item("what is the capital of France?")),
        query_payload_ref: None,
        score_items: Some(vec![text_item("Paris is the capital.")]),
        labels: None,
        output_schema: None,
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: String::new(),
        router_id: "scheduler-smoke-gw".into(),
        accepts_result_chunks: false,
        reply_subject: reply_subject.into(),
        traceparent: None,
        tracestate: None,
        timestamp: now_s,
        deadline: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    };
    let payload = rmp_serde::to_vec_named(&work_item).expect("encode score WorkItem");
    let _ = publish_jetstream_with_retry(js, subject, payload).await;
}

/// Publish an extract WorkItem. Uses `output_schema` + `labels` so the
/// ExtractBatchItem shape exercises more fields than the minimal path.
async fn publish_extract_work_item(
    js: &async_nats::jetstream::Context,
    subject: &str,
    request_id: &str,
    model_id: &str,
    pool: &str,
    reply_subject: &str,
) {
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let work_item = WorkItem {
        work_item_id: format!("{request_id}.0"),
        request_id: request_id.into(),
        item_index: 0,
        total_items: 1,
        operation: "extract".into(),
        model_id: model_id.into(),
        profile_id: String::new(),
        engine: String::new(),
        pool_name: pool.into(),
        admission_pool: String::new(),
        machine_profile: pool.into(),
        item: Some(text_item("Barack Obama was born in Hawaii.")),
        payload_ref: None,
        output_types: None,
        instruction: None,
        is_query: false,
        options: None,
        query_item: None,
        query_payload_ref: None,
        score_items: None,
        labels: Some(vec!["PERSON".into(), "LOCATION".into()]),
        output_schema: Some(serde_json::json!({"type": "entities"})),
        generate: None,
        routing_key: None,
        prompt_cache_key: None,
        bundle_config_hash: String::new(),
        router_id: "scheduler-smoke-gw".into(),
        accepts_result_chunks: false,
        reply_subject: reply_subject.into(),
        traceparent: None,
        tracestate: None,
        timestamp: now_s,
        deadline: None,
        fallback_reason: None,
        numerical_admission_sha256: None,
    };
    let payload = rmp_serde::to_vec_named(&work_item).expect("encode extract WorkItem");
    let _ = publish_jetstream_with_retry(js, subject, payload).await;
}

/// Score: publish a score WorkItem and expect a successful reply through the
/// scheduler's `RunBatch` path.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn smoke_scheduler_routes_score_request_end_to_end() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start(sock.path.clone()).await;

    let pool = "sched-score";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());

    let model_id = "BAAI/bge-m3";
    let subject = pool_work_subject(pool, pool, bundle, model_id);

    let reply_subject = format!("_INBOX.sched-score.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    let request_id = "sched-score-1";
    publish_score_work_item(&js, &subject, request_id, model_id, pool, &reply_subject).await;

    let reply = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("timed out waiting for score WorkResult")
        .expect("reply stream closed");
    let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
    assert!(
        result.success,
        "score via scheduler returned error: {:?}",
        result.error
    );
    assert_eq!(result.request_id, request_id);

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

/// Extract: same shape as the score test but for the extract path.
/// Covers the third SchedulerItem variant and its ExtractBatchItem
/// wire shape.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn smoke_scheduler_routes_extract_request_end_to_end() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start(sock.path.clone()).await;

    let pool = "sched-extract";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());

    let model_id = "BAAI/bge-m3";
    let subject = pool_work_subject(pool, pool, bundle, model_id);

    let reply_subject = format!("_INBOX.sched-extract.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    let request_id = "sched-extract-1";
    publish_extract_work_item(&js, &subject, request_id, model_id, pool, &reply_subject).await;

    let reply = timeout(Duration::from_secs(30), sub.next())
        .await
        .expect("timed out waiting for extract WorkResult")
        .expect("reply stream closed");
    let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
    assert!(
        result.success,
        "extract via scheduler returned error: {:?}",
        result.error
    );
    assert_eq!(result.request_id, request_id);

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

/// Concurrent encodes: publish N items fast enough that several land in
/// the scheduler's 15 ms coalesce window, then verify every reply comes back
/// successfully through the scheduler's `RunBatch` path.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn smoke_scheduler_coalesces_concurrent_encodes() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    const CONCURRENCY: usize = 8;
    const REPLY_BUDGET: Duration = Duration::from_secs(15);

    let nats = NatsHarness::start().await;
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start(sock.path.clone()).await;

    let pool = "sched-burst";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());

    let model_id = "BAAI/bge-m3";
    let normalized = "BAAI__bge-m3";
    let subject = pool_work_subject(pool, pool, bundle, model_id);

    let mut join = tokio::task::JoinSet::new();
    for i in 0..CONCURRENCY {
        let reply_subject = format!("_INBOX.sched-burst.{}", uuid::Uuid::new_v4());
        let mut sub = client
            .subscribe(reply_subject.clone())
            .await
            .expect("subscribe reply");
        let subject = subject.clone();
        let model_id = model_id.to_string();
        let normalized = normalized.to_string();
        let pool = pool.to_string();
        let js = js.clone();
        join.spawn(async move {
            let request_id = format!("sched-burst-{i}");
            publish_work_item(
                &js,
                &subject,
                &request_id,
                &model_id,
                &normalized,
                &pool,
                &reply_subject,
            )
            .await;
            let msg = timeout(REPLY_BUDGET, sub.next())
                .await
                .unwrap_or_else(|_| panic!("sched-burst {request_id} timed out"))
                .expect("reply stream closed");
            let result: WorkResult =
                rmp_serde::from_slice(&msg.payload).expect("decode WorkResult");
            assert!(
                result.success,
                "sched-burst {request_id} got success=false: {:?}",
                result.error
            );
        });
    }

    let mut seen = 0usize;
    while let Some(res) = join.join_next().await {
        res.expect("sched-burst task panicked");
        seen += 1;
    }
    assert_eq!(seen, CONCURRENCY, "missing replies");

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}

/// A worker config for tests that only exercise the JetStream ensure paths.
fn jetstream_worker_config(
    nats_url: &str,
    pool: &str,
    worker_id: &str,
) -> sie_server_sidecar::config::WorkerConfig {
    sie_server_sidecar::config::WorkerConfig {
        nats_url: Some(nats_url.to_string()),
        nats_credentials: None,
        local_socket_path: None,
        pool: pool.into(),
        bundle: "default".into(),
        ipc_socket_path: PathBuf::from("/tmp/discard-smoke.sock"),
        ipc_socket_paths: vec![PathBuf::from("/tmp/discard-smoke.sock")],
        ipc_pool_size: 1,
        ipc_request_timeout_s: 60,
        model_ready_timeout_s: 900,
        payload_store_url: None,
        gateway_url: None,
        gateway_api_key: None,
        pool_admission_enabled: false,
        pool_admission_check_interval_ms: 5_000,
        pool_admission_pause_ms: 1_000,
        pool_admission_stale_after_ms: 30_000,
        probe_port: 9095,
        worker_id: worker_id.into(),
        ping_interval_ms: 2000,
        ready_stale_mult: 3,
        machine_profile: "l4".into(),
        gpu_count: 1,
        bundle_config_hash: String::new(),
        config_service_url: None,
        config_service_token: None,
        config_poll_interval_ms: 30_000,
        config_full_export_interval_ms: 300_000,
        nats_config_trusted_producers: vec!["sie-config".into()],
        health_publish_interval_ms: 5_000,
    }
}

/// Stream discard-policy reconcile (architecture-review finding B3).
///
/// A `WORK_POOL_{pool}` / `WORK_WORKER_{worker_id}` stream created by a
/// pre-fix gateway carries the async-nats default `DiscardPolicy::Old`,
/// which silently discards the OLDEST queued work at the `max_messages`
/// cap. Both sidecar ensure paths must repair such streams to `New` so a
/// full work queue rejects the new publish loudly instead.
///
/// Only needs `nats-server` (no Python harness / worker binary), so the
/// skip gate is intentionally narrower than `skip_unless_tools_available`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ensure_paths_reconcile_stream_discard_policy_to_new() {
    if which("nats-server").is_none() {
        eprintln!("integration_smoke: skipping — missing tools on $PATH: nats-server");
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    eprintln!("nats: {} (port {})", nats.url, nats.port);

    let (_client, js) =
        sie_server_sidecar::nats_consumer::connect(&nats.url, None, Default::default())
            .await
            .expect("connect JetStream");

    let config = jetstream_worker_config(&nats.url, "discardsmoke", "discard-worker");

    // Pre-create both streams exactly as a pre-fix gateway did: no
    // `discard` field, so the async-nats default (`Old`) sticks.
    for (name, subject) in [
        (config.stream_name(), config.stream_subject_filter()),
        (config.worker_stream_name(), config.worker_subject_filter()),
    ] {
        let mut legacy = js
            .get_or_create_stream(async_nats::jetstream::stream::Config {
                name: name.clone(),
                subjects: vec![subject],
                retention: async_nats::jetstream::stream::RetentionPolicy::WorkQueue,
                storage: async_nats::jetstream::stream::StorageType::Memory,
                max_age: Duration::from_secs(1_800),
                max_messages: 100_000,
                num_replicas: 1,
                ..Default::default()
            })
            .await
            .expect("create legacy stream");
        assert_eq!(
            legacy.info().await.expect("legacy info").config.discard,
            async_nats::jetstream::stream::DiscardPolicy::Old,
            "precondition: {name} must carry the Old default"
        );
    }

    sie_server_sidecar::nats_consumer::ensure_stream_and_consumer(&js, &config)
        .await
        .expect("ensure pool stream and consumer");
    sie_server_sidecar::nats_consumer::ensure_worker_stream_and_consumer(&js, &config)
        .await
        .expect("ensure worker stream and consumer");

    for name in [config.stream_name(), config.worker_stream_name()] {
        let mut stream = js.get_stream(&name).await.expect("get reconciled stream");
        assert_eq!(
            stream.info().await.expect("stream info").config.discard,
            async_nats::jetstream::stream::DiscardPolicy::New,
            "{name} must be repaired to DiscardPolicy::New"
        );
    }

    // Verified work lives on a separately named, bounded stream. Replacing
    // this worker with an older binary can only reconcile its pool/direct
    // streams; it cannot make those old filters receive the verified work.
    let authority =
        sie_server_sidecar::nats_consumer::ensure_authority_stream_and_consumer(&js, &config)
            .await
            .expect("authority stream and consumer");
    let subject = config.authority_subject_filter().replace('*', "model");
    js.publish(subject.clone(), "verified-work".into())
        .await
        .unwrap()
        .await
        .unwrap();
    sie_server_sidecar::nats_consumer::ensure_stream_and_consumer(&js, &config)
        .await
        .unwrap();
    sie_server_sidecar::nats_consumer::ensure_worker_stream_and_consumer(&js, &config)
        .await
        .unwrap();
    for name in [config.stream_name(), config.worker_stream_name()] {
        assert_eq!(
            js.get_stream(name)
                .await
                .unwrap()
                .info()
                .await
                .unwrap()
                .state
                .messages,
            0
        );
    }
    let mut stream = js.get_stream(config.authority_stream_name()).await.unwrap();
    let info = stream.info().await.unwrap();
    assert_eq!(info.config.subjects, [config.authority_subject_filter()]);
    assert!(info.config.max_messages > 0);
    assert!(!info.config.max_age.is_zero());
    assert_eq!(info.state.messages, 1);
    let mut messages = authority
        .stream()
        .max_messages_per_batch(1)
        .expires(Duration::from_millis(100))
        .messages()
        .await
        .unwrap();
    let delivery = timeout(Duration::from_secs(3), messages.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(delivery.subject.as_str(), subject);
    delivery
        .ack_with(async_nats::jetstream::AckKind::Nak(None))
        .await
        .unwrap();
    drop(messages);

    // A newer worker may resume the same durable and recheck live authority.
    // Redelivery stays on the authority contract rather than the legacy pool.
    let resumed =
        sie_server_sidecar::nats_consumer::ensure_authority_stream_and_consumer(&js, &config)
            .await
            .unwrap();
    let mut messages = resumed
        .stream()
        .max_messages_per_batch(1)
        .expires(Duration::from_millis(100))
        .messages()
        .await
        .unwrap();
    let redelivery = timeout(Duration::from_secs(3), messages.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(redelivery.subject.as_str(), subject);
    assert!(redelivery.info().unwrap().delivered >= 2);
    redelivery.double_ack().await.unwrap();

    drop(nats);
}

/// Admitted numerical work has its own versioned stream and durable, which
/// only a sidecar with the admission fence creates. A sidecar without the
/// fence creates and reconciles only its pool, worker and authority streams:
/// before a fenced sidecar exists admitted work cannot be published at all,
/// and afterwards none of the older durables can fetch it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admitted_work_is_invisible_to_a_sidecar_without_the_admission_fence() {
    if which("nats-server").is_none() {
        eprintln!("integration_smoke: skipping — missing tools on $PATH: nats-server");
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    let (_client, js) =
        sie_server_sidecar::nats_consumer::connect(&nats.url, None, Default::default())
            .await
            .expect("connect JetStream");
    let config = jetstream_worker_config(&nats.url, "admissionsmoke", "admission-worker");

    let older = [
        sie_server_sidecar::nats_consumer::ensure_stream_and_consumer(&js, &config)
            .await
            .expect("pool stream and consumer"),
        sie_server_sidecar::nats_consumer::ensure_worker_stream_and_consumer(&js, &config)
            .await
            .expect("worker stream and consumer"),
        sie_server_sidecar::nats_consumer::ensure_authority_stream_and_consumer(&js, &config)
            .await
            .expect("authority stream and consumer"),
    ];
    let subject = config.admission_subject_filter().replace('*', "model");
    let unrouted = js
        .publish(subject.clone(), "admitted-work".into())
        .await
        .expect("publish")
        .await;
    assert!(
        unrouted.is_err(),
        "no stream of a sidecar without the fence may capture admitted work"
    );

    let admission =
        sie_server_sidecar::nats_consumer::ensure_admission_stream_and_consumer(&js, &config)
            .await
            .expect("admission stream and consumer");
    js.publish(subject.clone(), "admitted-work".into())
        .await
        .unwrap()
        .await
        .unwrap();

    // Rolling the worker back reconciles only the older streams and durables.
    sie_server_sidecar::nats_consumer::ensure_stream_and_consumer(&js, &config)
        .await
        .unwrap();
    sie_server_sidecar::nats_consumer::ensure_worker_stream_and_consumer(&js, &config)
        .await
        .unwrap();
    sie_server_sidecar::nats_consumer::ensure_authority_stream_and_consumer(&js, &config)
        .await
        .unwrap();
    for consumer in &older {
        let mut messages = consumer
            .batch()
            .max_messages(1)
            .expires(Duration::from_millis(300))
            .messages()
            .await
            .expect("fetch from an older durable");
        assert!(timeout(Duration::from_secs(3), messages.next())
            .await
            .expect("the fetch expires")
            .is_none());
    }
    for name in [
        config.stream_name(),
        config.worker_stream_name(),
        config.authority_stream_name(),
    ] {
        let mut stream = js.get_stream(&name).await.unwrap();
        assert_eq!(stream.info().await.unwrap().state.messages, 0, "{name}");
    }
    let mut stream = js.get_stream(config.admission_stream_name()).await.unwrap();
    let info = stream.info().await.unwrap();
    assert_eq!(info.config.subjects, [config.admission_subject_filter()]);
    assert_eq!(info.state.messages, 1);
    let mut messages = admission
        .batch()
        .max_messages(1)
        .expires(Duration::from_secs(1))
        .messages()
        .await
        .unwrap();
    let delivery = timeout(Duration::from_secs(3), messages.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(delivery.subject.as_str(), subject);
    delivery.double_ack().await.unwrap();

    drop(nats);
}

/// Work that breaks the numerical admission contract, or admitted work that
/// names a configuration this worker does not hold, never runs and is never
/// redelivered: the worker answers it once with `INFERENCE_ERROR` and ACKs it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn work_breaking_the_numerical_admission_contract_is_answered_and_acked() {
    if skip_unless_tools_available() {
        return;
    }
    let _guard = smoke_test_guard().await;

    let nats = NatsHarness::start().await;
    let sock = ShortSocket::new("ipc.sock");
    let python = PythonHarness::start(sock.path.clone()).await;
    let pool = "smoke-admission";
    let bundle = "default";
    let probe_port = find_free_tcp_port();
    let _worker = WorkerHarness::spawn(&nats.url, &sock.path, pool, bundle, probe_port, None);
    wait_for_tcp(probe_port, Duration::from_secs(30))
        .await
        .expect("worker probe port");
    sleep(Duration::from_millis(500)).await;

    let client = async_nats::connect(&nats.url)
        .await
        .expect("client connect");
    let js = async_nats::jetstream::new(client.clone());
    let reply_subject = format!("_INBOX.smoke-admission.{}", uuid::Uuid::new_v4());
    let mut sub = client
        .subscribe(reply_subject.clone())
        .await
        .expect("subscribe reply");

    let model = "BAAI/bge-m3";
    let pooled = pool_work_subject(pool, pool, bundle, model);
    let direct = worker_work_subject(pool, pool, bundle, model, "smoke-worker");
    let token = Some("a".repeat(64));
    let bridged = Some("provisioning".to_string());
    let admitted_subject = format!("{direct}.numerical-admission-v1");
    let unknown = "f".repeat(64);
    for (request_id, subject, admission, fallback_reason, hash) in [
        (
            "admitted-on-the-pool",
            pooled.clone(),
            token.clone(),
            None,
            "",
        ),
        (
            "admitted-on-the-worker",
            direct.clone(),
            token.clone(),
            None,
            "",
        ),
        (
            "admitted-on-the-authority-subject",
            format!("{direct}.execution-authority-v1"),
            token.clone(),
            None,
            "",
        ),
        (
            "unadmitted-on-the-admission-subject",
            admitted_subject.clone(),
            None,
            None,
            "",
        ),
        (
            "admitted-without-a-configuration",
            admitted_subject.clone(),
            token.clone(),
            None,
            "",
        ),
        (
            "admitted-with-a-configuration-this-worker-lacks",
            admitted_subject,
            token.clone(),
            None,
            unknown.as_str(),
        ),
        ("bridge-without-an-admission", pooled, None, bridged, ""),
    ] {
        let mut work = encode_work_item(request_id, model, pool, "", &reply_subject, None);
        work.numerical_admission_sha256 = admission;
        work.fallback_reason = fallback_reason;
        work.bundle_config_hash = hash.to_string();
        let payload = rmp_serde::to_vec_named(&work).expect("encode WorkItem");
        let (stream_name, sequence) = publish_jetstream_with_retry(&js, &subject, payload).await;

        let reply = timeout(Duration::from_secs(10), sub.next())
            .await
            .unwrap_or_else(|_| panic!("{request_id}: no answer"))
            .expect("reply stream closed");
        let result: WorkResult = rmp_serde::from_slice(&reply.payload).expect("decode WorkResult");
        assert_eq!(result.request_id, request_id);
        assert!(!result.success, "{request_id}");
        assert_eq!(
            result.error_code.as_deref(),
            Some("INFERENCE_ERROR"),
            "{request_id}"
        );
        assert_eq!(result.retry_after_s, Some(1), "{request_id}");
        let stream = js.get_stream(&stream_name).await.expect("get work stream");
        let ack_deadline = Instant::now() + Duration::from_secs(2);
        while stream.get_raw_message(sequence).await.is_ok() {
            assert!(Instant::now() < ack_deadline, "{request_id} was not ACKed");
            sleep(Duration::from_millis(25)).await;
        }
    }

    drop(_worker);
    drop(python);
    drop(nats);
    let _ = sock;
    sleep(Duration::from_millis(200)).await;
}
