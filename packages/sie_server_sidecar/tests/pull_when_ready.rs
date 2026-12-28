//! A sidecar takes work only when its worker can serve it.
//!
//! Runs the sidecar against a real `nats-server` and the fake worker of
//! `sie_server._ipc_test_harness`. Skipped when `nats-server` or `uv` is
//! missing.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use futures_util::StreamExt;
use serde_json::json;
use sie_server_sidecar::subject::normalize_model_id;
use sie_server_sidecar::work_types::WorkResult;
use tokio::process::{Child, Command};
use tokio::time::{sleep, timeout};

const MODEL: &str = "BAAI/bge-m3";
const WORKER_ID: &str = "waiting-worker";

fn on_path(program: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(program).is_file()))
}

fn tools_are_missing() -> bool {
    let missing = !on_path("nats-server") || !(on_path("mise") || on_path("uv"));
    if missing {
        eprintln!("pull_when_ready: skipping, nats-server or uv is missing");
    }
    missing
}

/// Unix socket paths are limited to about 100 bytes, so not in `$TMPDIR`.
fn short_dir() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("siepw-")
        .tempdir_in("/tmp")
        .expect("create a directory in /tmp")
}

async fn start_nats(dir: &Path) -> (Child, String) {
    let server = Command::new("nats-server")
        .args(["-a", "127.0.0.1", "-p", "-1", "-js", "-sd"])
        .arg(dir)
        .arg("--ports_file_dir")
        .arg(dir)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn nats-server");
    let url = timeout(Duration::from_secs(30), async {
        loop {
            if let Some(url) = nats_url(dir) {
                return url;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("nats-server listens");
    (server, url)
}

/// From the `*.ports` file that nats-server writes once it listens.
fn nats_url(dir: &Path) -> Option<String> {
    let file = std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.extension().is_some_and(|ext| ext == "ports"))?;
    let ports: serde_json::Value = serde_json::from_slice(&std::fs::read(file).ok()?).ok()?;
    Some(ports["nats"][0].as_str()?.to_owned())
}

fn start_sidecar(nats_url: &str, socket: &Path, pool: &str, env: &[(&str, &str)]) -> Child {
    Command::new(env!("CARGO_BIN_EXE_sie-server-sidecar"))
        .env("SIE_NATS_URL", nats_url)
        .env("SIE_POOL", pool)
        .env("SIE_MACHINE_PROFILE", pool)
        .env("SIE_BUNDLE", "default")
        .env("SIE_IPC_SOCKET_PATH", socket)
        .env("SIE_WORKER_PROBE_PORT", "0")
        .env("SIE_WORKER_ID", WORKER_ID)
        .env("SIE_WORKER_PING_INTERVAL_MS", "500")
        .env_remove("SIE_PULL_WAIT_FOR_READY")
        .envs(env.iter().copied())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn the sidecar")
}

fn start_worker(socket: &Path) -> Child {
    let mut command = if on_path("mise") {
        let mut mise = Command::new("mise");
        mise.args(["exec", "--", "uv"]);
        mise
    } else {
        Command::new("uv")
    };
    command
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(["run", "--no-sync", "python", "-m"])
        .args(["sie_server._ipc_test_harness", "--worker-id", "fake"])
        .arg("--socket")
        .arg(socket)
        .kill_on_drop(true)
        .spawn()
        .expect("spawn the fake worker")
}

/// Publish an encode item once the sidecar has created the stream for it.
async fn publish(client: &async_nats::Client, subject: &str, pool: &str, reply: &str) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let item = json!({
        "work_item_id": format!("{reply}.0"), "request_id": reply, "item_index": 0,
        "total_items": 1, "operation": "encode", "model_id": MODEL, "profile_id": "",
        "engine": "", "pool_name": pool, "machine_profile": pool,
        "item": {"text": "hello"}, "output_types": ["dense"], "is_query": false,
        "bundle_config_hash": "", "router_id": "gw", "reply_subject": reply, "timestamp": now,
    });
    let payload = rmp_serde::to_vec_named(&item).expect("encode the work item");
    let jetstream = async_nats::jetstream::new(client.clone());
    timeout(Duration::from_secs(30), async {
        loop {
            let sent = jetstream.publish(subject.to_owned(), payload.clone().into());
            if let Ok(ack) = sent.await.expect("publish").await {
                return ack.stream;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the sidecar creates the work stream")
}

/// How many deliveries the consumers of `stream` have made, repeats included.
async fn deliveries(client: &async_nats::Client, stream: &str) -> u64 {
    let stream = async_nats::jetstream::new(client.clone())
        .get_stream(stream)
        .await
        .expect("work stream");
    let mut consumers = stream.consumers();
    let mut total = 0;
    while let Some(info) = consumers.next().await {
        total += info.expect("consumer info").delivered.consumer_sequence;
    }
    total
}

/// The pool's only worker is still starting. Its queue and the worker's own
/// queue each hold one item.
async fn deliveries_before_and_after_the_worker_starts(env: &[(&str, &str)]) -> [Vec<u64>; 2] {
    let dir = short_dir();
    let socket = dir.path().join("ipc.sock");
    let (_nats, url) = start_nats(dir.path()).await;
    let pool = "starting";
    let _sidecar = start_sidecar(&url, &socket, pool, env);

    let client = async_nats::connect(&url).await.expect("connect");
    let of_the_pool = format!(
        "sie.work.{pool}.{pool}.default.{}",
        normalize_model_id(MODEL)
    );
    let of_the_worker = format!("{of_the_pool}.{WORKER_ID}");
    let mut streams = Vec::new();
    let mut answers = Vec::new();
    for (subject, reply) in [
        (of_the_pool, "_INBOX.pool"),
        (of_the_worker, "_INBOX.worker"),
    ] {
        answers.push(client.subscribe(reply).await.expect("subscribe"));
        streams.push(publish(&client, &subject, pool, reply).await);
    }
    // An idle pull loop gets an item within milliseconds. Without the wait, go
    // on once both loops did.
    let mut before = Vec::new();
    for _ in 0..15 {
        sleep(Duration::from_secs(2)).await;
        before.clear();
        for stream in &streams {
            before.push(deliveries(&client, stream).await);
        }
        if env.is_empty() || !before.contains(&0) {
            break;
        }
    }

    let _worker = start_worker(&socket);
    for answer in &mut answers {
        let answer = timeout(Duration::from_secs(60), answer.next())
            .await
            .expect("the worker answers")
            .expect("subscription is open");
        let result: WorkResult = rmp_serde::from_slice(&answer.payload).expect("WorkResult");
        assert!(result.success, "{:?}", result.error);
    }
    let mut after = Vec::new();
    for stream in &streams {
        after.push(deliveries(&client, stream).await);
    }
    [before, after]
}

#[tokio::test]
async fn work_waits_in_the_queue_until_the_only_worker_is_ready() {
    if tools_are_missing() {
        return;
    }
    let [before, after] = deliveries_before_and_after_the_worker_starts(&[]).await;
    assert_eq!(before, [0, 0], "no worker could serve them yet");
    assert_eq!(after, [1, 1], "each item was delivered once");
}

#[tokio::test]
async fn the_wait_can_be_switched_off() {
    if tools_are_missing() {
        return;
    }
    let env = [
        ("SIE_PULL_WAIT_FOR_READY", "false"),
        ("SIE_NAK_DELAY_S", "1"),
        ("SIE_MAX_DELIVER", "1000"),
    ];
    let [before, after] = deliveries_before_and_after_the_worker_starts(&env).await;
    assert!(before.iter().all(|n| *n > 0), "{before:?}");
    assert!(after.iter().all(|n| *n > 1), "{after:?}");
}

#[tokio::test]
async fn a_sidecar_stops_while_it_waits_for_its_worker() {
    if tools_are_missing() {
        return;
    }
    let dir = short_dir();
    let (_nats, url) = start_nats(dir.path()).await;
    let mut sidecar = start_sidecar(&url, &dir.path().join("ipc.sock"), "stopping", &[]);
    let client = async_nats::connect(&url).await.expect("connect");
    let subject = format!(
        "sie.work.stopping.stopping.default.{}",
        normalize_model_id(MODEL)
    );
    publish(&client, &subject, "stopping", "_INBOX.stopping").await;
    sleep(Duration::from_secs(1)).await;

    let pid = sidecar.id().expect("the sidecar runs").to_string();
    let sent = Command::new("kill").arg(pid).status().await.expect("kill");
    assert!(sent.success());
    let status = timeout(Duration::from_secs(10), sidecar.wait())
        .await
        .expect("the sidecar stops")
        .expect("wait for the sidecar");
    assert!(status.success(), "{status}");
}
