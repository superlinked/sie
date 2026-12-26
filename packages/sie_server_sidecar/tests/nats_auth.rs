//! Integration test: the sidecar on an authenticated NATS server.
//!
//! Runs `nats-server` with the configuration the Helm chart renders by
//! default (`tools/ci/fixtures/sie-cluster-nats.conf`, which
//! `tools/ci/tests/test_helm_render.py` keeps equal to the chart). Skips when
//! `nats-server` is not on `PATH`, unless `NATS_URL` is set as in CI, where a
//! missing binary fails the test.

use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use async_nats::jetstream;
use async_nats::jetstream::message::PublishMessage;
use async_nats::jetstream::stream::{
    Config as StreamConfig, Republish, Source, StorageType, SubjectTransform,
};
use futures_util::StreamExt;
use sie_server_sidecar::config::{NatsCredentials, WorkerConfig};
use sie_server_sidecar::config_subscriber::server_originated;
use sie_server_sidecar::dispatcher::unexpected_work_header;
use sie_server_sidecar::nats_consumer;

struct Passwords {
    config: String,
    gateway: String,
    worker: String,
}

fn random_password() -> String {
    format!("p{}", uuid::Uuid::new_v4().simple())
}

struct NatsServer {
    child: Child,
    url: String,
    passwords: Passwords,
    dir: tempfile::TempDir,
}

impl Drop for NatsServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn nats_server_binary() -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    std::env::split_paths(&paths)
        .map(|dir| dir.join("nats-server"))
        .find(|path| path.is_file())
}

async fn start_nats() -> Option<NatsServer> {
    let Some(binary) = nats_server_binary() else {
        assert!(
            std::env::var_os("NATS_URL").is_none(),
            "nats-server must be on PATH when NATS_URL is set"
        );
        eprintln!("skipping: nats-server not on PATH");
        return None;
    };
    let config =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/ci/fixtures/sie-cluster-nats.conf");
    let dir = tempfile::tempdir().expect("tempdir");
    let log = std::fs::File::create(dir.path().join("nats.log")).expect("log file");
    let passwords = Passwords {
        config: random_password(),
        gateway: random_password(),
        worker: random_password(),
    };
    let child = Command::new(binary)
        .arg("-c")
        .arg(&config)
        .args(["-a", "127.0.0.1", "-p", "-1", "-m", "-1"])
        .arg("--ports_file_dir")
        .arg(dir.path())
        .arg("-sd")
        .arg(dir.path().join("jetstream"))
        .arg("-P")
        .arg(dir.path().join("nats.pid"))
        .env("SERVER_NAME", "sie-sidecar-auth-test")
        .env("SIE_NATS_AUTH_CONFIG_PASSWORD", &passwords.config)
        .env("SIE_NATS_AUTH_GATEWAY_PASSWORD", &passwords.gateway)
        .env("SIE_NATS_AUTH_WORKER_PASSWORD", &passwords.worker)
        .stdout(Stdio::null())
        .stderr(log)
        .spawn()
        .expect("start nats-server");
    let mut server = NatsServer {
        child,
        url: String::new(),
        passwords,
        dir,
    };
    for _ in 0..600 {
        if let Some(url) = listening_url(server.dir.path()) {
            server.url = url;
            return Some(server);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let log = std::fs::read_to_string(server.dir.path().join("nats.log")).unwrap_or_default();
    panic!("nats-server did not start:\n{log}");
}

/// The client URL from the `*.ports` file nats-server writes once it listens.
fn listening_url(dir: &Path) -> Option<String> {
    let ports = std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .find(|entry| entry.path().extension().is_some_and(|ext| ext == "ports"))?;
    let ports: serde_json::Value =
        serde_json::from_slice(&std::fs::read(ports.path()).ok()?).ok()?;
    let url = ports["nats"][0].as_str()?.to_string();
    let address = url.trim_start_matches("nats://").to_string();
    TcpStream::connect(address).ok().map(|_| url)
}

async fn connect_as(url: &str, user: &str, password: &str) -> async_nats::Client {
    async_nats::ConnectOptions::new()
        .user_and_password(user.to_string(), password.to_string())
        .connect(url)
        .await
        .unwrap_or_else(|e| panic!("connect as {user}: {e}"))
}

fn worker_credentials(nats: &NatsServer) -> NatsCredentials {
    NatsCredentials {
        user: "sie-worker".to_string(),
        password: nats.passwords.worker.clone(),
    }
}

fn worker_config(nats: &NatsServer) -> WorkerConfig {
    WorkerConfig {
        nats_url: Some(nats.url.clone()),
        nats_credentials: Some(worker_credentials(nats)),
        local_socket_path: None,
        pool: "authpool".into(),
        bundle: "default".into(),
        ipc_socket_path: PathBuf::from("/tmp/auth-test.sock"),
        ipc_socket_paths: vec![PathBuf::from("/tmp/auth-test.sock")],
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
        worker_id: "auth-worker-0".into(),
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

async fn nothing_arrives(subscriber: &mut async_nats::Subscriber) -> bool {
    tokio::time::timeout(Duration::from_millis(500), subscriber.next())
        .await
        .is_err()
}

/// Stands in for the Service in front of the NATS servers. After `strand`, its
/// open connections stay open but carry nothing, as when the machine behind
/// them is lost, and new connections reach a live server.
struct ServiceProxy {
    url: String,
    stranded: tokio::sync::watch::Sender<()>,
}

impl ServiceProxy {
    async fn start(server_url: &str) -> Self {
        let server = server_url.trim_start_matches("nats://").to_string();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind proxy");
        let url = format!("nats://{}", listener.local_addr().expect("proxy address"));
        let (stranded, _) = tokio::sync::watch::channel(());
        let connections = stranded.clone();
        tokio::spawn(async move {
            while let Ok((mut downstream, _)) = listener.accept().await {
                let mut stranded = connections.subscribe();
                let server = server.clone();
                tokio::spawn(async move {
                    let mut upstream = tokio::net::TcpStream::connect(server)
                        .await
                        .expect("connect to nats-server");
                    tokio::select! {
                        _ = tokio::io::copy_bidirectional(&mut downstream, &mut upstream) => {}
                        _ = stranded.changed() => {
                            drop(stranded);
                            std::future::pending().await
                        }
                    }
                });
            }
        });
        Self { url, stranded }
    }

    /// Returns once no open connection forwards any more: each one drops its
    /// receiver when it stops.
    async fn strand(&self) {
        self.stranded.send_replace(());
        self.stranded.closed().await;
    }
}

/// Upper bound for replacing a connection whose server vanished.
const RECONNECT_BOUND: Duration = Duration::from_secs(15);

#[tokio::test]
async fn sidecar_replaces_a_connection_whose_server_vanished() {
    let Some(nats) = start_nats().await else {
        return;
    };
    let proxy = ServiceProxy::start(&nats.url).await;
    let (worker, _) = nats_consumer::connect(
        &proxy.url,
        Some(&worker_credentials(&nats)),
        Default::default(),
    )
    .await
    .expect("connect as sie-worker");
    let mut cancels = worker.subscribe("cancel.>").await.expect("subscribe");
    worker.flush().await.expect("worker flush");
    let gateway = connect_as(&nats.url, "sie-gateway", &nats.passwords.gateway).await;
    gateway
        .publish("cancel.gateway-auth-test.before", "".into())
        .await
        .expect("publish");
    tokio::time::timeout(Duration::from_secs(5), cancels.next())
        .await
        .expect("the sidecar receives cancels at first")
        .expect("subscription open");

    proxy.strand().await;
    let stranded_at = std::time::Instant::now();
    // Core NATS has no replay, so publish until the sidecar receives one.
    loop {
        assert!(
            stranded_at.elapsed() < RECONNECT_BOUND,
            "the sidecar still waits on the vanished server after {RECONNECT_BOUND:?}"
        );
        gateway
            .publish("cancel.gateway-auth-test.after", "".into())
            .await
            .expect("publish");
        if tokio::time::timeout(Duration::from_millis(50), cancels.next())
            .await
            .is_ok_and(|message| {
                message.expect("subscription open").subject.as_str()
                    == "cancel.gateway-auth-test.after"
            })
        {
            break;
        }
    }
    eprintln!("sidecar receives again after {:?}", stranded_at.elapsed());
}

#[tokio::test]
async fn worker_user_consumes_work_and_returns_results() {
    let Some(nats) = start_nats().await else {
        return;
    };
    let config = worker_config(&nats);
    let (worker, js) = nats_consumer::connect(
        &nats.url,
        config.nats_credentials.as_ref(),
        Default::default(),
    )
    .await
    .expect("connect as sie-worker");
    let consumer = nats_consumer::ensure_stream_and_consumer(&js, &config)
        .await
        .expect("the worker user provisions its pool stream and consumer");
    nats_consumer::ensure_worker_stream_and_consumer(&js, &config)
        .await
        .expect("the worker user provisions its direct-dispatch stream and consumer");

    let gateway = connect_as(&nats.url, "sie-gateway", &nats.passwords.gateway).await;
    let mut results = gateway
        .subscribe("_INBOX.gateway-auth-test.>")
        .await
        .expect("subscribe");
    gateway.flush().await.expect("gateway flush");
    jetstream::new(gateway.clone())
        .publish("sie.work.authpool.l4.default.model", "work".into())
        .await
        .expect("publish work")
        .await
        .expect("work stored");

    let mut messages = consumer.messages().await.expect("pull");
    let work = tokio::time::timeout(Duration::from_secs(5), messages.next())
        .await
        .expect("work delivered")
        .expect("pull stream open")
        .expect("work message");
    assert_eq!(work.payload.as_ref(), b"work");
    work.ack().await.expect("ack");

    worker
        .publish("_INBOX.gateway-auth-test.req-1", "result".into())
        .await
        .expect("publish result");
    worker.flush().await.expect("worker flush");
    let result = tokio::time::timeout(Duration::from_secs(5), results.next())
        .await
        .expect("result delivered")
        .expect("subscription open");
    assert_eq!(result.payload.as_ref(), b"result");
}

#[tokio::test]
async fn worker_user_is_refused_outside_its_subjects() {
    let Some(nats) = start_nats().await else {
        return;
    };
    let config = worker_config(&nats);
    let (worker, js) = nats_consumer::connect(
        &nats.url,
        config.nats_credentials.as_ref(),
        Default::default(),
    )
    .await
    .expect("connect as sie-worker");
    nats_consumer::ensure_stream_and_consumer(&js, &config)
        .await
        .expect("pool stream");

    let gateway = connect_as(&nats.url, "sie-gateway", &nats.passwords.gateway).await;
    let mut config_deltas = gateway
        .subscribe("sie.config.models._all")
        .await
        .expect("subscribe");
    let mut gateway_results = worker
        .subscribe("_INBOX.gateway-auth-test.>")
        .await
        .expect("subscribe request is sent");
    gateway.flush().await.expect("gateway flush");
    worker.flush().await.expect("worker flush");

    worker
        .publish("sie.config.models._all", "{}".into())
        .await
        .expect("publish is sent");
    worker
        .publish("sie.work.authpool.l4.default.model", "forged".into())
        .await
        .expect("publish is sent");
    worker
        .publish("cancel.gateway-auth-test.req-1", "".into())
        .await
        .expect("publish is sent");
    let other_worker = nats_consumer::connect(
        &nats.url,
        Some(&worker_credentials(&nats)),
        Default::default(),
    )
    .await
    .expect("second worker")
    .0;
    other_worker
        .publish("_INBOX.gateway-auth-test.req-2", "result".into())
        .await
        .expect("publish result");
    other_worker.flush().await.expect("flush");
    worker.flush().await.expect("worker flush");

    assert!(
        nothing_arrives(&mut config_deltas).await,
        "config subject is sie-config only"
    );
    assert!(
        nothing_arrives(&mut gateway_results).await,
        "workers cannot subscribe to gateway inboxes"
    );
    let stream = js
        .get_stream("WORK_POOL_authpool")
        .await
        .expect("stream info");
    assert_eq!(
        stream.cached_info().state.messages,
        0,
        "workers cannot publish work"
    );
    assert!(js.delete_stream("WORK_POOL_authpool").await.is_err());
    assert!(js
        .get_stream("WORK_POOL_authpool")
        .await
        .expect("stream still exists")
        .purge()
        .await
        .is_err());
}

async fn next_message(subscriber: &mut async_nats::Subscriber) -> async_nats::Message {
    tokio::time::timeout(Duration::from_secs(5), subscriber.next())
        .await
        .expect("message delivered")
        .expect("subscription open")
}

#[tokio::test]
async fn deliveries_the_server_makes_for_a_worker_are_recognised() {
    let Some(nats) = start_nats().await else {
        return;
    };
    let config = worker_config(&nats);
    let (worker, js) = nats_consumer::connect(
        &nats.url,
        config.nats_credentials.as_ref(),
        Default::default(),
    )
    .await
    .expect("connect as sie-worker");
    let consumer = nats_consumer::ensure_stream_and_consumer(&js, &config)
        .await
        .expect("pool stream");
    let gateway = connect_as(&nats.url, "sie-gateway", &nats.passwords.gateway).await;
    let work_subject = "sie.work.authpool.l4.default.model";

    jetstream::new(gateway.clone())
        .send_publish(
            work_subject,
            PublishMessage::build()
                .message_id("req-1")
                .payload("gateway".into()),
        )
        .await
        .expect("publish work")
        .await
        .expect("work stored");

    js.create_stream(StreamConfig {
        name: "COPY_REPUBLISH".into(),
        subjects: vec!["sie.health.copy".into()],
        storage: StorageType::Memory,
        republish: Some(Republish {
            source: "sie.health.copy".into(),
            destination: work_subject.into(),
            headers_only: false,
        }),
        ..Default::default()
    })
    .await
    .expect("the worker user may create streams");
    worker
        .publish("sie.health.copy", "republished".into())
        .await
        .expect("publish");

    js.create_stream(StreamConfig {
        name: "COPY_SOURCE".into(),
        subjects: vec!["sie.health.source".into()],
        storage: StorageType::Memory,
        ..Default::default()
    })
    .await
    .expect("the worker user may create streams");
    let mut pool_config = js
        .get_stream("WORK_POOL_authpool")
        .await
        .expect("pool stream")
        .cached_info()
        .config
        .clone();
    pool_config.sources = Some(vec![Source {
        name: "COPY_SOURCE".into(),
        subject_transforms: vec![SubjectTransform {
            source: "sie.health.source".into(),
            destination: work_subject.into(),
        }],
        ..Default::default()
    }]);
    js.update_stream(pool_config)
        .await
        .expect("the worker user may update streams");
    worker
        .publish("sie.health.source", "sourced".into())
        .await
        .expect("publish");
    worker.flush().await.expect("worker flush");

    let mut messages = consumer.messages().await.expect("pull");
    let mut rejected = std::collections::BTreeMap::new();
    for _ in 0..3 {
        let message = tokio::time::timeout(Duration::from_secs(5), messages.next())
            .await
            .expect("work delivered")
            .expect("pull stream open")
            .expect("work message");
        rejected.insert(
            String::from_utf8(message.payload.to_vec()).expect("utf-8"),
            unexpected_work_header(message.headers.as_ref()),
        );
        message.ack().await.expect("ack");
    }
    assert_eq!(
        rejected["gateway"], None,
        "gateway work carries Nats-Msg-Id only"
    );
    assert!(rejected["republished"]
        .as_deref()
        .is_some_and(|header| header.starts_with("Nats-")));
    assert_eq!(rejected["sourced"].as_deref(), Some("Nats-Stream-Source"));

    for (index, subject) in [
        "work_cancel.gateway-auth-test.req-9",
        "results_wanted.gateway-auth-test",
        "cancel.gateway-auth-test.req-9",
        "batch_cancel.gateway-auth-test.auth-worker-0.req-9",
    ]
    .into_iter()
    .enumerate()
    {
        let mut cancels = worker.subscribe(subject).await.expect("subscribe");
        worker.flush().await.expect("worker flush");
        let source = format!("sie.health.cancel{index}");
        js.create_stream(StreamConfig {
            name: format!("COPY_CANCEL_{index}"),
            subjects: vec![source.clone()],
            storage: StorageType::Memory,
            republish: Some(Republish {
                source: source.clone(),
                destination: subject.into(),
                headers_only: false,
            }),
            ..Default::default()
        })
        .await
        .expect("the worker user may create streams");
        worker.publish(source, "".into()).await.expect("publish");
        worker.flush().await.expect("worker flush");
        assert!(
            server_originated(&next_message(&mut cancels).await).is_some(),
            "{subject} republished for a worker"
        );
        gateway.publish(subject, "".into()).await.expect("publish");
        gateway.flush().await.expect("gateway flush");
        assert_eq!(
            server_originated(&next_message(&mut cancels).await),
            None,
            "{subject} from the gateway"
        );
    }
}

#[test]
fn help_does_not_print_nats_secrets() {
    let url_password = random_password();
    let password = random_password();
    let output = Command::new(env!("CARGO_BIN_EXE_sie-server-sidecar"))
        .arg("--help")
        .env(
            "SIE_NATS_URL",
            format!("nats://url-user:{url_password}@nats:4222"),
        )
        .env("SIE_NATS_USER", "sie-worker")
        .env("SIE_NATS_PASSWORD", &password)
        .output()
        .expect("run --help");
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(
        !help.contains(&url_password),
        "--help printed the URL password"
    );
    assert!(
        !help.contains(&password),
        "--help printed SIE_NATS_PASSWORD"
    );
}
