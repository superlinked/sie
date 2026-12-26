//! Integration test: work published while a NATS server of a three-server
//! cluster vanishes is stored, and stored once. The tests at the end replace the
//! streams by scripted ones and check when work must not be sent again.
//!
//! Skips when `nats-server` is not on `PATH`, unless `NATS_URL` is set as in
//! CI, where a missing binary fails the test.

use std::collections::HashSet;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use crate::nats::manager::NatsManager;
use crate::queue::dispatch::{WorkDispatcher, WorkDispatcherExt};
use crate::queue::payload_store::{DisabledPayloadStore, PayloadStore};
use crate::queue::publisher::{
    GenerateInput, GenerateParams, PublishTarget, WorkParams, WorkPublisher, WorkResult,
    WorkStreamConfig,
};
use crate::queue::streaming::StreamOutcome;
use crate::state::config_epoch::ConfigEpoch;
use crate::state::model_registry::ModelRegistry;
use async_nats::jetstream;
use async_nats::jetstream::stream::StorageType;
use futures_util::StreamExt;
use tokio::io::AsyncWriteExt;

const POOL: &str = "default";
const POOL_STREAM: &str = "WORK_POOL_default";
const WORKER_STREAM: &str = "WORK_WORKER_w1";
/// 50 requests per second, from before the loss until after the reconnect.
const REQUESTS: usize = 500;
const REQUEST_INTERVAL: Duration = Duration::from_millis(20);
const REQUESTS_BEFORE_LOSS: usize = 50;
/// Sent well after the loss and well before the gateway can notice it.
const LOST_REQUEST: usize = REQUESTS_BEFORE_LOSS + 10;

/// Work is resent only to a stream that is clearly older than the work.
const STREAM_AGE: Duration = Duration::from_secs(6);
/// After the gateway has replaced its connection (3 s) and resent the work, and
/// before the first acknowledgement times out (5 s).
const FALLBACK_DELAY: Duration = Duration::from_secs(4);
/// Noticing that a server vanished takes 3 s. The rest is for sending the work
/// that is waiting by then.
const VANISHED_SERVER_WAIT: Duration = Duration::from_secs(4);

/// A running `nats-server`, stopped on drop.
struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Cluster {
    servers: Vec<Server>,
    ports: Vec<u16>,
    _dir: tempfile::TempDir,
}

/// Ports below the range that the system assigns to other connections, so that
/// none is taken before its server starts. Binding one to test it could leak the
/// listener into a server that another test starts at the same time.
fn free_ports(count: usize) -> Vec<u16> {
    const BLOCK: u16 = 200;
    // Each test process takes its ports from blocks of its own, and each port
    // once. It listens on the first port of a block, so that no other process
    // takes the same ones.
    static PORTS: LazyLock<Mutex<Box<dyn Iterator<Item = u16> + Send>>> = LazyLock::new(|| {
        let mut claims = Vec::new();
        let blocks = (20_000..30_000).step_by(usize::from(BLOCK));
        Mutex::new(Box::new(blocks.flat_map(move |first| {
            let claim = std::net::TcpListener::bind(("127.0.0.1", first)).ok();
            let size = if claim.is_some() { BLOCK } else { 1 };
            claims.extend(claim);
            first + 1..first + size
        })))
    });
    let ports: Vec<u16> = PORTS
        .lock()
        .unwrap()
        .by_ref()
        .filter(|port| std::net::TcpStream::connect(("127.0.0.1", *port)).is_err())
        .take(count)
        .collect();
    assert_eq!(ports.len(), count, "too few free ports");
    ports
}

#[test]
fn a_port_is_given_out_once() {
    let ports = free_ports(500);
    assert_eq!(ports.iter().collect::<HashSet<_>>().len(), ports.len());
}

fn nats_server_binary() -> Option<PathBuf> {
    let binary = std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join("nats-server"))
        .find(|path| path.is_file());
    if binary.is_none() {
        assert!(
            std::env::var_os("NATS_URL").is_none(),
            "nats-server must be on PATH when NATS_URL is set"
        );
        eprintln!("skipping: nats-server not on PATH");
    }
    binary
}

async fn connect(port: u16) -> async_nats::Client {
    for _ in 0..100 {
        if let Ok(client) = async_nats::connect(format!("127.0.0.1:{port}")).await {
            return client;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("the nats-server on port {port} did not start");
}

/// Wait until the servers behind the `monitors` ports form a cluster. Servers
/// that accept clients may still lack a leader or some of the connections
/// between them. They drop a request that needs either, so nobody answers it.
async fn wait_until_formed(monitors: &[u16]) {
    let started = Instant::now();
    // The servers are local, so HTTP_PROXY must not apply.
    let http = reqwest::Client::builder().no_proxy().build();
    let http = http.expect("HTTP client");
    loop {
        let states = monitors.iter().map(|port| cluster_state(&http, *port));
        let states = futures_util::future::join_all(states).await;
        let is_formed = states.iter().all(|state| {
            state.as_ref().is_some_and(|(pool, routes, leader)| {
                // To each other server a pool, and one for the system account.
                *routes == (pool + 1) * (monitors.len() as u64 - 1) && !leader.is_empty()
            })
        });
        if is_formed {
            return;
        }
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the nats-servers did not form a cluster (pool size, routes, leader): {states:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn cluster_state(http: &reqwest::Client, monitor: u16) -> Option<(u64, u64, String)> {
    let url = format!("http://127.0.0.1:{monitor}/varz");
    let request = http.get(url).timeout(Duration::from_secs(1));
    let state: serde_json::Value = request.send().await.ok()?.json().await.ok()?;
    let leader = state["jetstream"]["meta"]["leader"].as_str();
    Some((
        state["cluster"]["pool_size"].as_u64()?,
        state["routes"].as_u64()?,
        leader.unwrap_or_default().to_string(),
    ))
}

impl Cluster {
    async fn start() -> Option<Self> {
        let binary = nats_server_binary()?;
        let dir = tempfile::tempdir().expect("tempdir");
        let ports = free_ports(9);
        let (clients, ports) = ports.split_at(3);
        let (routes, monitors) = ports.split_at(3);
        let route_urls = routes
            .iter()
            .map(|port| format!("nats://127.0.0.1:{port}"))
            .collect::<Vec<_>>()
            .join(",");
        let servers = (0..3)
            .map(|index| {
                let log = std::fs::File::create(dir.path().join(format!("n{index}.log")))
                    .expect("log file");
                let server = Command::new(&binary)
                    .args(["-js", "-a", "127.0.0.1"])
                    .args([
                        "-n",
                        &format!("n{index}"),
                        "-p",
                        &clients[index].to_string(),
                        "-m",
                        &monitors[index].to_string(),
                    ])
                    .args(["--cluster_name", "test", "--no_advertise"])
                    .args(["--cluster", &format!("nats://127.0.0.1:{}", routes[index])])
                    .args(["--routes", &route_urls])
                    .arg("-sd")
                    .arg(dir.path().join(format!("n{index}")))
                    .stdout(Stdio::null())
                    .stderr(log)
                    .spawn();
                Server(server.expect("start nats-server"))
            })
            .collect();
        let cluster = Self {
            servers,
            ports: clients.to_vec(),
            _dir: dir,
        };
        wait_until_formed(monitors).await;
        Some(cluster)
    }

    async fn connect(&self, server: usize) -> jetstream::Context {
        jetstream::new(connect(self.ports[server]).await)
    }

    /// Stop the server without closing its connections, as when its machine
    /// is lost.
    fn freeze(&self, server: usize) {
        self.signal(server, "-STOP");
    }

    fn resume(&self, server: usize) {
        self.signal(server, "-CONT");
    }

    fn signal(&self, server: usize, signal: &str) {
        let status = Command::new("kill")
            .args([signal, &self.servers[server].0.id().to_string()])
            .status()
            .expect("run kill");
        assert!(status.success());
    }
}

async fn create_stream(
    context: &jetstream::Context,
    name: &str,
    subject: &str,
    num_replicas: usize,
) {
    for _ in 0..100 {
        let created = context
            .create_stream(jetstream::stream::Config {
                name: name.to_string(),
                subjects: vec![subject.to_string()],
                retention: jetstream::stream::RetentionPolicy::WorkQueue,
                storage: StorageType::File,
                num_replicas,
                max_age: Duration::from_secs(300),
                max_messages: 100_000,
                discard: jetstream::stream::DiscardPolicy::New,
                ..Default::default()
            })
            .await;
        if let Ok(stream) = created {
            // The gateway refuses work for a stream without a consumer.
            let consumer = jetstream::consumer::pull::Config {
                durable_name: Some("worker".to_string()),
                ..Default::default()
            };
            stream.create_consumer(consumer).await.expect("consumer");
            return;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    panic!("the cluster did not create {name}");
}

async fn move_leader(context: &jetstream::Context, stream: &str, server: usize) {
    let wanted = format!("n{server}");
    for _ in 0..40 {
        let info = context.get_stream(stream).await.expect("stream info");
        let leader = info
            .cached_info()
            .cluster
            .as_ref()
            .and_then(|cluster| cluster.leader.clone());
        if leader.as_ref() == Some(&wanted) {
            return;
        }
        let _: Result<serde_json::Value, _> = context
            .request(
                format!("STREAM.LEADER.STEPDOWN.{stream}"),
                &serde_json::json!({"placement": {"preferred": wanted}}),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    panic!("{stream} did not move to {wanted}");
}

/// Stands in for the Service in front of the servers: the first connection
/// reaches server 0, later ones server 1.
struct ServiceProxy {
    url: String,
    muted: tokio::sync::watch::Sender<bool>,
}

impl ServiceProxy {
    async fn start(cluster: &Cluster) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind proxy");
        let url = format!("nats://{}", listener.local_addr().expect("proxy address"));
        let (muted, _) = tokio::sync::watch::channel(false);
        let mutes = muted.clone();
        let (first, later) = (cluster.ports[0], cluster.ports[1]);
        tokio::spawn(async move {
            let connections = AtomicUsize::new(0);
            while let Ok((downstream, _)) = listener.accept().await {
                let is_first = connections.fetch_add(1, Ordering::Relaxed) == 0;
                let server = if is_first { first } else { later };
                let mut mute = mutes.subscribe();
                tokio::spawn(async move {
                    let upstream = tokio::net::TcpStream::connect(("127.0.0.1", server))
                        .await
                        .expect("connect to nats-server");
                    let (mut from_client, mut to_client) = downstream.into_split();
                    let (mut from_server, mut to_server) = upstream.into_split();
                    let muted = async { mute.wait_for(|muted| *muted && is_first).await.is_ok() };
                    let answers = async {
                        let muted = tokio::select! {
                            _ = tokio::io::copy(&mut from_server, &mut to_client) => false,
                            muted = muted => muted,
                        };
                        if muted {
                            let _ = tokio::io::copy(&mut from_server, &mut tokio::io::sink()).await;
                        }
                        let _ = to_client.shutdown().await;
                    };
                    let requests = async {
                        let _ = tokio::io::copy(&mut from_client, &mut to_server).await;
                        let _ = to_server.shutdown().await;
                    };
                    tokio::join!(answers, requests);
                });
            }
        });
        Self { url, muted }
    }

    /// From now on the first connection still delivers what the gateway sends,
    /// but none of the answers.
    fn mute(&self) {
        self.muted.send_replace(true);
    }
}

async fn start_publisher(url: &str, num_replicas: usize) -> (Arc<NatsManager>, Arc<WorkPublisher>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let manager = Arc::new(NatsManager::new_with_trusted_producers(
        "gateway-cluster-test".to_string(),
        url.to_string(),
        Arc::new(ModelRegistry::new(dir.path(), dir.path(), false)),
        ConfigEpoch::new(),
        vec!["sie-config".to_string()],
    ));
    manager.connect().await.expect("gateway connect");
    let client = manager.get_client().await.expect("gateway client");
    // `connect` returns before the connection is established.
    let started = Instant::now();
    while client.connection_state() != async_nats::connection::State::Connected {
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the gateway did not connect to {url}: {}",
            client.connection_state()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let publisher = Arc::new(WorkPublisher::new(
        jetstream::new(client),
        "gateway-cluster-test".to_string(),
        Arc::new(DisabledPayloadStore),
        Duration::from_secs(60),
        100_000,
        WorkStreamConfig {
            max_age: Duration::from_secs(300),
            storage: StorageType::File,
            num_replicas,
        },
    ));
    let reconnect = manager.reconnect_notify();
    let reconnected = Arc::clone(&publisher);
    tokio::spawn(async move {
        loop {
            reconnect.notified().await;
            reconnected.clear_caches();
        }
    });
    (manager, publisher)
}

fn pool_target() -> PublishTarget {
    PublishTarget::Pool {
        pool: POOL.to_string(),
        machine_profile: "cpu".to_string(),
        bundle: "default".to_string(),
        model: "model".to_string(),
    }
}

fn worker_target() -> PublishTarget {
    PublishTarget::Worker {
        pool: POOL.to_string(),
        machine_profile: "cpu".to_string(),
        bundle: "default".to_string(),
        model: "model".to_string(),
        worker_id: "w1".to_string(),
    }
}

async fn publish(
    publisher: &Arc<WorkPublisher>,
    target: PublishTarget,
) -> (Result<(), String>, Option<String>) {
    publish_items(publisher, target, 1).await
}

fn generate_params(prompt: &str) -> WorkParams {
    WorkParams {
        generate: Some(GenerateParams {
            input: GenerateInput::Prompt {
                prompt: prompt.to_string(),
            },
            max_new_tokens: 4,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Publish one request and wait until it is confirmed or fails. Keeps the
/// result receiver, as a caller that still waits does.
async fn publish_items(
    publisher: &Arc<WorkPublisher>,
    target: PublishTarget,
    items: usize,
) -> (Result<(), String>, Option<String>) {
    let is_direct = matches!(target, PublishTarget::Worker { .. });
    let published = publisher
        .publish_work(
            target,
            POOL,
            "encode",
            "model",
            "model",
            "engine",
            "",
            vec![rmpv::Value::Map(vec![("text".into(), "hello".into())]); items],
            &WorkParams::default(),
        )
        .await;
    match published {
        Ok((request_id, _result, durability)) => {
            if is_direct {
                let dispatcher: Arc<dyn WorkDispatcher> = publisher.clone();
                dispatcher.spawn_batch_direct_fallback(request_id.clone(), FALLBACK_DELAY);
            }
            (durability.wait().await, Some(request_id))
        }
        Err(error) => (Err(error), None),
    }
}

/// The `Nats-Msg-Id` of every stored message, in order.
async fn stored_ids(context: &jetstream::Context, stream: &str) -> Vec<Option<String>> {
    let stream = context.get_stream(stream).await.expect("stream");
    let state = &stream.cached_info().state;
    let mut ids = Vec::new();
    for sequence in state.first_sequence..=state.last_sequence {
        let message = stream.get_raw_message(sequence).await.expect("message");
        ids.push(
            message
                .headers
                .get(async_nats::header::NATS_MESSAGE_ID)
                .map(ToString::to_string),
        );
    }
    ids
}

async fn stored_request_ids(context: &jetstream::Context, stream: &str) -> HashSet<String> {
    #[derive(serde::Deserialize)]
    struct Work {
        request_id: String,
    }
    let stream = context.get_stream(stream).await.expect("stream");
    let state = &stream.cached_info().state;
    let mut ids = HashSet::new();
    for sequence in state.first_sequence..=state.last_sequence {
        let message = stream.get_raw_message(sequence).await.expect("message");
        let work: Work = rmp_serde::from_slice(&message.payload).expect("work item");
        ids.insert(work.request_id);
    }
    ids
}

/// Publish at a steady rate and run `lose` after a second. Every request must
/// be confirmed. Returns the request ids, in order, and the longest wait.
async fn publish_through_a_loss(
    publisher: &Arc<WorkPublisher>,
    target: PublishTarget,
    lose: impl FnOnce(),
) -> (Vec<String>, Duration) {
    tokio::time::sleep(STREAM_AGE).await;
    let mut lose = Some(lose);
    let mut ticks = tokio::time::interval(REQUEST_INTERVAL);
    let mut requests = tokio::task::JoinSet::new();
    for sent in 0..REQUESTS {
        ticks.tick().await;
        if sent == REQUESTS_BEFORE_LOSS {
            lose.take().expect("one loss")();
        }
        let (publisher, target) = (Arc::clone(publisher), target.clone());
        requests.spawn(async move {
            let started = Instant::now();
            let (outcome, request_id) = publish(&publisher, target).await;
            (sent, outcome, request_id, started.elapsed())
        });
    }
    let mut requests = requests.join_all().await;
    requests.sort_by_key(|(sent, ..)| *sent);
    let failures: Vec<_> = requests
        .iter()
        .filter_map(|(sent, outcome, ..)| Some((sent, outcome.as_ref().err()?)))
        .collect();
    assert!(
        failures.is_empty(),
        "{} of {REQUESTS} failed: {failures:?}",
        failures.len()
    );
    let (.., waited) = &requests[LOST_REQUEST];
    assert!(
        *waited > Duration::from_secs(1),
        "nothing was lost: a request sent after the loss was confirmed in {waited:?}"
    );
    let longest = requests.iter().map(|(.., waited)| *waited).max();
    let request_ids = requests.into_iter().filter_map(|(_, _, id, _)| id);
    (request_ids.collect(), longest.expect("requests"))
}

async fn assert_stored_once(context: &jetstream::Context, stream: &str, request_ids: &[String]) {
    let stored = stored_ids(context, stream).await;
    let expected: HashSet<_> = request_ids
        .iter()
        .map(|id| Some(format!("{id}.0")))
        .collect();
    assert_eq!(stored.len(), expected.len(), "every item is stored once");
    assert_eq!(stored.into_iter().collect::<HashSet<_>>(), expected);
}

#[tokio::test(flavor = "multi_thread")]
async fn work_survives_the_loss_of_the_server_that_leads_its_stream() {
    let Some(cluster) = Cluster::start().await else {
        return;
    };
    let observer = cluster.connect(1).await;
    create_stream(&observer, POOL_STREAM, "sie.work.default.*.*.*", 3).await;
    move_leader(&observer, POOL_STREAM, 0).await;
    let proxy = ServiceProxy::start(&cluster).await;
    let (_manager, publisher) = start_publisher(&proxy.url, 3).await;

    let (request_ids, _) =
        publish_through_a_loss(&publisher, pool_target(), || cluster.freeze(0)).await;

    assert_stored_once(&observer, POOL_STREAM, &request_ids).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn work_waits_only_until_a_vanished_server_is_noticed() {
    let Some(cluster) = Cluster::start().await else {
        return;
    };
    let observer = cluster.connect(1).await;
    create_stream(&observer, POOL_STREAM, "sie.work.default.*.*.*", 3).await;
    // Without an election, whose length is up to the servers.
    move_leader(&observer, POOL_STREAM, 1).await;
    let proxy = ServiceProxy::start(&cluster).await;
    let (_manager, publisher) = start_publisher(&proxy.url, 3).await;

    let (request_ids, longest) =
        publish_through_a_loss(&publisher, pool_target(), || cluster.freeze(0)).await;

    assert!(longest < VANISHED_SERVER_WAIT, "a request took {longest:?}");
    assert_stored_once(&observer, POOL_STREAM, &request_ids).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn work_whose_acknowledgement_was_lost_is_not_stored_twice() {
    let Some(cluster) = Cluster::start().await else {
        return;
    };
    let observer = cluster.connect(1).await;
    create_stream(&observer, POOL_STREAM, "sie.work.default.*.*.*", 3).await;
    create_stream(&observer, WORKER_STREAM, "sie.work.*.*.*.*.w1", 3).await;
    let proxy = ServiceProxy::start(&cluster).await;
    let (_manager, publisher) = start_publisher(&proxy.url, 3).await;
    let (request_ids, longest) =
        publish_through_a_loss(&publisher, worker_target(), || proxy.mute()).await;
    assert!(longest < VANISHED_SERVER_WAIT, "a request took {longest:?}");

    assert_stored_once(&observer, WORKER_STREAM, &request_ids).await;
    // The pool stream cannot recognise an item of the worker's stream, so the
    // fallback must leave alone every item that is or will be resent.
    let fallbacks = stored_request_ids(&observer, POOL_STREAM).await;
    assert!(fallbacks.contains(&request_ids[0]), "the fallback ran");
    for request_id in &request_ids[LOST_REQUEST..LOST_REQUEST + 100] {
        assert!(!fallbacks.contains(request_id), "{request_id} went to both");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_resent_generation_is_not_republished_to_the_pool() {
    let Some(cluster) = Cluster::start().await else {
        return;
    };
    let observer = cluster.connect(1).await;
    create_stream(&observer, POOL_STREAM, "sie.work.default.*.*.*", 3).await;
    create_stream(&observer, WORKER_STREAM, "sie.work.*.*.*.*.w1", 3).await;
    tokio::time::sleep(STREAM_AGE).await;
    let proxy = ServiceProxy::start(&cluster).await;
    let (_manager, publisher) = start_publisher(&proxy.url, 3).await;
    let params = generate_params("hello");
    let dispatcher: Arc<dyn WorkDispatcher> = publisher.clone();

    for (muted, may_republish) in [(false, true), (true, false)] {
        if muted {
            proxy.mute();
        }
        let (request_id, _outcome, _activity, durability) = publisher
            .publish_generate_streaming(worker_target(), "model", "engine", "", &params, POOL)
            .await
            .expect("publish");
        durability.wait().await.expect("confirmed");
        assert_eq!(
            dispatcher.claim_first_chunk_pool_republish(&request_id),
            may_republish,
            "muted: {muted}"
        );
    }
    assert_eq!(stored_ids(&observer, WORKER_STREAM).await.len(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn work_on_a_single_replica_stream_is_not_resent() {
    let Some(cluster) = Cluster::start().await else {
        return;
    };
    let observer = cluster.connect(1).await;
    create_stream(&observer, POOL_STREAM, "sie.work.default.*.*.*", 1).await;
    let proxy = ServiceProxy::start(&cluster).await;
    let (_manager, publisher) = start_publisher(&proxy.url, 1).await;
    let (outcome, _) = publish(&publisher, pool_target()).await;
    outcome.expect("the healthy stream confirms");

    proxy.mute();
    let (outcome, _) = publish(&publisher, pool_target()).await;

    assert!(outcome.is_err());
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(stored_ids(&observer, POOL_STREAM).await, [None, None]);
}

// The NATS client allows 5,000 unacknowledged publishes at once. Two requests of
// the largest size need more, so they compete for them.
const LARGEST_REQUEST: usize = 4096;

fn publish_two_large_requests(
    publisher: &Arc<WorkPublisher>,
) -> tokio::task::JoinSet<Result<(), String>> {
    let mut requests = tokio::task::JoinSet::new();
    for _ in 0..2 {
        let publisher = Arc::clone(publisher);
        requests.spawn(async move {
            publish_items(&publisher, pool_target(), LARGEST_REQUEST)
                .await
                .0
        });
    }
    requests
}

async fn assert_two_large_requests_are_stored_once(
    requests: tokio::task::JoinSet<Result<(), String>>,
    observer: &jetstream::Context,
) {
    let outcomes = tokio::time::timeout(Duration::from_secs(30), requests.join_all())
        .await
        .expect("the requests do not block each other");
    for outcome in outcomes {
        outcome.expect("confirmed");
    }
    let stream = observer.get_stream(POOL_STREAM).await.expect("stream");
    let stored = stream.cached_info().state.messages;
    assert_eq!(stored, 1 + 2 * LARGEST_REQUEST as u64);
}

#[tokio::test(flavor = "multi_thread")]
async fn large_requests_do_not_block_each_other() {
    let Some(cluster) = Cluster::start().await else {
        return;
    };
    let observer = cluster.connect(1).await;
    create_stream(&observer, POOL_STREAM, "sie.work.default.*.*.*", 3).await;
    let proxy = ServiceProxy::start(&cluster).await;
    let (_manager, publisher) = start_publisher(&proxy.url, 3).await;
    publish(&publisher, pool_target()).await.0.expect("healthy");

    let requests = publish_two_large_requests(&publisher);

    assert_two_large_requests_are_stored_once(requests, &observer).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn large_requests_do_not_block_each_other_when_they_are_resent() {
    let Some(cluster) = Cluster::start().await else {
        return;
    };
    let observer = cluster.connect(2).await;
    create_stream(&observer, POOL_STREAM, "sie.work.default.*.*.*", 3).await;
    // So that it leads again when it resumes, without an election.
    move_leader(&observer, POOL_STREAM, 0).await;
    tokio::time::sleep(STREAM_AGE).await;
    let url = format!("nats://127.0.0.1:{}", cluster.ports[2]);
    let (_manager, publisher) = start_publisher(&url, 3).await;
    publish(&publisher, pool_target()).await.0.expect("healthy");

    // One server of three cannot store anything.
    cluster.freeze(0);
    cluster.freeze(1);
    let requests = publish_two_large_requests(&publisher);
    // Until every first publish has timed out: the items above the limit are
    // sent after 5 s.
    tokio::time::sleep(Duration::from_secs(11)).await;
    cluster.resume(0);

    assert_two_large_requests_are_stored_once(requests, &observer).await;
}

/// How long the gateway accepts an acknowledgement from a scripted stream.
const SCRIPTED_ACK_TIMEOUT: Duration = Duration::from_secs(3);
/// When the gateway asks whether it can send unacknowledged work again.
const FIRST_ACK_WAIT: Duration = Duration::from_secs(1);
const LATE_ACK: Duration = Duration::from_secs(2);

const LONG_AGO: &str = "2026-01-01T00:00:00Z";
const DEFAULT_WINDOW: Duration = Duration::from_secs(120);

#[derive(Clone, Copy)]
enum Answer {
    Stored,
    /// After [`LATE_ACK`].
    StoredLate,
    Lost,
    /// Only the first item of a request is stored.
    FirstStored,
    Full,
}

struct Script {
    to_worker_stream: Answer,
    to_pool_stream: Answer,
    has_leader: bool,
    /// Of the worker's stream. The pool's stream is always safe.
    created: String,
    duplicate_window: Duration,
    /// The message id of every copy sent to the worker's stream.
    copies: Vec<String>,
    last_payload: usize,
}

struct AcceptingPayloadStore;

#[async_trait::async_trait]
impl PayloadStore for AcceptingPayloadStore {
    async fn put(&self, key: &str, _data: &[u8]) -> Result<String, String> {
        Ok(key.to_string())
    }

    async fn delete(&self, _key: &str) -> Result<(), String> {
        Ok(())
    }
}

/// Plays the work streams on a NATS server without JetStream, so that a test
/// decides what they answer and sees every copy of an item.
struct ScriptedStreams {
    _server: Server,
    script: Arc<Mutex<Script>>,
    client: async_nats::Client,
    publisher: Arc<WorkPublisher>,
}

impl ScriptedStreams {
    /// Safe streams that lose the acknowledgements of the worker's stream.
    async fn start(request_timeout: Duration) -> Option<Self> {
        let binary = nats_server_binary()?;
        let port = free_ports(1)[0];
        let server = Command::new(binary)
            .args(["-a", "127.0.0.1", "-p", &port.to_string()])
            .stderr(Stdio::null())
            .spawn();
        let server = Server(server.expect("start nats-server"));
        let client = connect(port).await;
        let script = Arc::new(Mutex::new(Script {
            to_worker_stream: Answer::Lost,
            to_pool_stream: Answer::Stored,
            has_leader: true,
            created: LONG_AGO.to_string(),
            duplicate_window: DEFAULT_WINDOW,
            copies: Vec::new(),
            last_payload: 0,
        }));
        let mut infos = client.subscribe("scripted.STREAM.INFO.*").await.unwrap();
        let mut work = client.subscribe("sie.work.>").await.unwrap();
        client.flush().await.unwrap();
        let (answers, shared) = (client.clone(), Arc::clone(&script));
        tokio::spawn(async move {
            loop {
                let mut delay = Duration::ZERO;
                let (message, answer) = tokio::select! {
                    Some(message) = infos.next() => {
                        let is_worker_stream = message.subject.ends_with(WORKER_STREAM);
                        let answer = shared.lock().unwrap().info(is_worker_stream);
                        (message, Some(answer))
                    }
                    Some(message) = work.next() => {
                        let mut script = shared.lock().unwrap();
                        if matches!(script.to_worker_stream, Answer::StoredLate) {
                            delay = LATE_ACK;
                        }
                        let answer = script.receive(&message);
                        (message, answer)
                    }
                    else => return,
                };
                if let (Some(reply), Some(answer)) = (message.reply, answer) {
                    let answers = answers.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(delay).await;
                        let _ = answers.publish(reply, answer.to_string().into()).await;
                    });
                }
            }
        });
        let gateway = connect(port).await;
        let mut context = jetstream::with_prefix(gateway.clone(), "scripted");
        context.set_timeout(SCRIPTED_ACK_TIMEOUT);
        let publisher = Arc::new(WorkPublisher::new(
            context,
            "gateway".to_string(),
            Arc::new(AcceptingPayloadStore),
            request_timeout,
            100_000,
            WorkStreamConfig {
                max_age: Duration::from_secs(300),
                storage: StorageType::File,
                num_replicas: 3,
            },
        ));
        publisher.start_inbox_subscription(&gateway).await.unwrap();
        Some(Self {
            _server: server,
            script,
            client,
            publisher,
        })
    }

    fn script(&self, change: impl FnOnce(&mut Script)) {
        change(&mut self.script.lock().unwrap());
    }

    async fn generate(&self) -> Sent<StreamOutcome> {
        self.generate_from("hello").await
    }

    async fn generate_from(&self, prompt: &str) -> Sent<StreamOutcome> {
        let (request_id, outcome, _, durability) = self
            .publisher
            .publish_generate_streaming(
                worker_target(),
                "model",
                "engine",
                "",
                &generate_params(prompt),
                POOL,
            )
            .await
            .expect("publish");
        let sent = Sent {
            request_id,
            confirmed: tokio::spawn(durability.wait()),
            _outcome: outcome,
        };
        self.wait_for_copies(1).await;
        sent
    }

    /// Send a request with these texts to the "encode" or "score" endpoint.
    async fn publish(&self, endpoint: &str, texts: &[&str]) -> Sent<Vec<WorkResult>> {
        let item = |text: &str| rmpv::Value::Map(vec![("text".into(), text.into())]);
        let params = WorkParams {
            query_item: (endpoint == "score").then(|| item("query")),
            ..Default::default()
        };
        let publisher = &self.publisher;
        let (request_id, outcome, durability) = publisher
            .publish_work(
                worker_target(),
                POOL,
                endpoint,
                "model",
                "model",
                "engine",
                "",
                texts.iter().copied().map(item).collect(),
                &params,
            )
            .await
            .expect("publish");
        let sent = Sent {
            request_id,
            confirmed: tokio::spawn(durability.wait()),
            _outcome: outcome,
        };
        let items = if endpoint == "score" { 1 } else { texts.len() };
        self.wait_for_copies(items).await;
        sent
    }

    async fn wait_for_copies(&self, count: usize) {
        for _ in 0..1000 {
            if self.script.lock().unwrap().copies.len() >= count {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("{count} copies did not arrive");
    }

    /// What a worker sends to the gateway.
    async fn reply(&self, message: serde_json::Value) {
        let payload = rmp_serde::to_vec_named(&message).unwrap();
        self.client
            .publish("_INBOX.gateway.reply", payload.into())
            .await
            .unwrap();
        self.client.flush().await.unwrap();
    }

    async fn assert_only_second_item_resent(&self, request_id: &str) {
        let mut copies = self.copies().await;
        copies.sort();
        let [first, second] = [0, 1].map(|index| format!("{request_id}.{index}"));
        assert_eq!(copies, [first, second.clone(), second]);
    }

    /// Every copy sent until now, including one that is still on its way.
    async fn copies(&self) -> Vec<String> {
        tokio::time::sleep(Duration::from_millis(300)).await;
        self.script.lock().unwrap().copies.clone()
    }
}

impl Script {
    fn info(&self, is_worker_stream: bool) -> serde_json::Value {
        let (name, subject, created, window) = if is_worker_stream {
            let created = self.created.as_str();
            (
                WORKER_STREAM,
                "sie.work.*.*.*.*.w1",
                created,
                self.duplicate_window,
            )
        } else {
            (
                POOL_STREAM,
                "sie.work.default.*.*.*",
                LONG_AGO,
                DEFAULT_WINDOW,
            )
        };
        serde_json::json!({
            "config": {
                "name": name, "subjects": [subject],
                "retention": "workqueue", "max_consumers": -1, "max_msgs": 100_000,
                "max_bytes": -1, "discard": "new", "max_age": 300_000_000_000_u64,
                "storage": "file", "num_replicas": 3,
                "duplicate_window": window.as_nanos() as u64
            },
            "created": created,
            "state": {
                "messages": 0, "bytes": 0, "first_seq": 0, "last_seq": 0,
                "first_ts": "0001-01-01T00:00:00Z", "last_ts": "0001-01-01T00:00:00Z",
                "consumer_count": 1
            },
            "cluster": {"name": "test", "leader": self.has_leader.then_some("n0")}
        })
    }

    fn receive(&mut self, message: &async_nats::Message) -> Option<serde_json::Value> {
        let answer = if message.subject.ends_with(".w1") {
            let headers = message.headers.as_ref().expect("headers");
            let id = headers.get(async_nats::header::NATS_MESSAGE_ID);
            let id = id.expect("message id").to_string();
            self.last_payload = message.payload.len();
            let answer = match self.to_worker_stream {
                Answer::FirstStored if id.ends_with(".0") => Answer::Stored,
                answer => answer,
            };
            self.copies.push(id);
            answer
        } else {
            self.to_pool_stream
        };
        match answer {
            Answer::Stored | Answer::StoredLate => {
                Some(serde_json::json!({"stream": "test", "seq": 1}))
            }
            Answer::Lost | Answer::FirstStored => None,
            Answer::Full => Some(serde_json::json!({"error": {
                "code": 503, "err_code": 10077, "description": "maximum messages exceeded"
            }})),
        }
    }
}

struct Sent<T> {
    request_id: String,
    confirmed: tokio::task::JoinHandle<Result<(), String>>,
    _outcome: tokio::sync::oneshot::Receiver<T>,
}

impl<T> Sent<T> {
    async fn confirmed(self) -> Result<(), String> {
        self.confirmed.await.expect("monitor")
    }
}

const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

#[tokio::test(flavor = "multi_thread")]
async fn work_is_resent_only_to_a_stream_that_must_still_know_it() {
    let Some(streams) = ScriptedStreams::start(REQUEST_TIMEOUT).await else {
        return;
    };
    let sent = streams.generate().await;
    streams.script(|script| script.to_worker_stream = Answer::Stored);
    let id = sent.request_id.clone();
    sent.confirmed().await.expect("resent");
    assert_eq!(streams.copies().await, [id.clone(), id]);

    streams.script(|script| {
        script.copies.clear();
        script.to_worker_stream = Answer::Lost;
    });
    let sent = streams.publish("score", &["a", "b"]).await;
    streams.script(|script| script.to_worker_stream = Answer::Stored);
    let id = format!("{}.0", sent.request_id);
    sent.confirmed().await.expect("resent");
    assert_eq!(streams.copies().await, [id.clone(), id]);

    let short_window = |script: &mut Script| script.duplicate_window = Duration::from_secs(60);
    let replaced = |script: &mut Script| {
        script.duplicate_window = DEFAULT_WINDOW;
        script.created = "2999-01-01T00:00:00Z".to_string();
    };
    for make_unsafe in [short_window as fn(&mut Script), replaced] {
        streams.script(|script| {
            script.copies.clear();
            script.to_worker_stream = Answer::Lost;
            make_unsafe(script);
        });
        let sent = streams.generate().await;
        streams.script(|script| script.to_worker_stream = Answer::Stored);
        assert!(sent.confirmed().await.is_err());
        assert_eq!(streams.copies().await.len(), 1);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn refused_work_is_not_resent() {
    let Some(streams) = ScriptedStreams::start(REQUEST_TIMEOUT).await else {
        return;
    };
    let sent = streams.generate().await;
    streams.script(|script| script.to_worker_stream = Answer::Full);
    assert!(sent.confirmed().await.is_err());
    assert_eq!(streams.copies().await.len(), 2, "the second was refused");

    streams.script(|script| script.copies.clear());
    let sent = streams.generate().await;
    assert!(sent.confirmed().await.is_err());
    assert_eq!(streams.copies().await.len(), 1, "the first was refused");
}

#[tokio::test(flavor = "multi_thread")]
async fn declined_work_is_not_resent() {
    let Some(streams) = ScriptedStreams::start(REQUEST_TIMEOUT).await else {
        return;
    };
    // The lost answer comes last: an inbox worker waits for it, and the next
    // request may need the same one.
    for to_pool_stream in [Answer::Stored, Answer::Lost] {
        streams.script(|script| {
            script.copies.clear();
            script.to_pool_stream = to_pool_stream;
        });
        let sent = streams.generate().await;
        let request_id = sent.request_id.clone();
        // The first copy is overdue while the pool's answer is still awaited.
        tokio::time::sleep(FIRST_ACK_WAIT / 2).await;
        streams
            .reply(serde_json::json!({
                "kind": "nak", "request_id": request_id, "reason": "kv_budget"
            }))
            .await;
        sent.confirmed().await.expect("the worker had it");
        assert_eq!(streams.copies().await.len(), 1);
        let dispatcher: Arc<dyn WorkDispatcher> = streams.publisher.clone();
        assert!(dispatcher.claim_first_chunk_pool_republish(&request_id));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelled_work_is_not_resent() {
    let Some(streams) = ScriptedStreams::start(REQUEST_TIMEOUT).await else {
        return;
    };
    // Before the first copy is overdue, and while the stream has no leader.
    for cancel_after in [FIRST_ACK_WAIT / 2, FIRST_ACK_WAIT * 2] {
        streams.script(|script| script.copies.clear());
        let sent = streams.generate().await;
        streams.script(|script| script.has_leader = false);
        tokio::time::sleep(cancel_after).await;
        streams.publisher.publish_cancel(&sent.request_id).await;
        streams.script(|script| script.has_leader = true);
        let confirmed = tokio::time::timeout(SCRIPTED_ACK_TIMEOUT, sent.confirmed()).await;
        assert!(confirmed.expect("stops at once").is_err());
        assert_eq!(streams.copies().await.len(), 1);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn work_that_a_worker_answered_is_not_resent() {
    let Some(streams) = ScriptedStreams::start(REQUEST_TIMEOUT).await else {
        return;
    };
    let sent = streams.generate().await;
    streams
        .reply(serde_json::json!({
            "kind": "chunk", "request_id": sent.request_id, "seq": 0, "text_delta": "a"
        }))
        .await;
    sent.confirmed().await.expect("the worker has it");
    assert_eq!(streams.copies().await.len(), 1);

    streams.script(|script| script.copies.clear());
    let sent = streams.publish("encode", &["a", "b"]).await;
    let request_id = sent.request_id.clone();
    streams
        .reply(serde_json::json!({
            "work_item_id": format!("{request_id}.0"), "request_id": request_id,
            "item_index": 0, "success": true
        }))
        .await;
    streams.script(|script| script.to_worker_stream = Answer::Stored);
    sent.confirmed().await.expect("the other item is resent");
    streams.assert_only_second_item_resent(&request_id).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn confirmed_work_is_not_resent() {
    let Some(streams) = ScriptedStreams::start(REQUEST_TIMEOUT).await else {
        return;
    };
    streams.script(|script| script.to_worker_stream = Answer::FirstStored);
    let sent = streams.publish("encode", &["a", "b"]).await;
    let request_id = sent.request_id.clone();
    streams.script(|script| script.to_worker_stream = Answer::Stored);
    sent.confirmed().await.expect("the other item is resent");
    streams.assert_only_second_item_resent(&request_id).await;
}

/// A slow stream has not lost the work, so its first answer still counts and the
/// timed fallback stays possible.
#[tokio::test(flavor = "multi_thread")]
async fn a_late_acknowledgement_confirms_directly_dispatched_work() {
    // With the short timeout, no resend is possible at the time of the answer.
    for (request_timeout, duplicate_window) in [
        (REQUEST_TIMEOUT, DEFAULT_WINDOW),
        (REQUEST_TIMEOUT, Duration::from_secs(60)),
        (LATE_ACK + FIRST_ACK_WAIT / 2, DEFAULT_WINDOW),
    ] {
        let Some(streams) = ScriptedStreams::start(request_timeout).await else {
            return;
        };
        streams.script(|script| {
            script.to_worker_stream = Answer::StoredLate;
            script.duplicate_window = duplicate_window;
        });
        let sent = streams.generate().await;
        let request_id = sent.request_id.clone();
        sent.confirmed().await.expect("confirmed late");
        assert_eq!(streams.copies().await.len(), 1);
        let dispatcher: Arc<dyn WorkDispatcher> = streams.publisher.clone();
        assert!(dispatcher.claim_first_chunk_pool_republish(&request_id));
    }
}

/// Asking the stream whether a resend is safe must not block the timed fallback.
#[tokio::test(flavor = "multi_thread")]
async fn the_fallback_stays_possible_until_the_first_acknowledgement_is_given_up() {
    let Some(streams) = ScriptedStreams::start(REQUEST_TIMEOUT).await else {
        return;
    };
    streams.script(|script| script.has_leader = false);
    let dispatcher: Arc<dyn WorkDispatcher> = streams.publisher.clone();
    let early = streams.generate().await;
    let late = streams.generate().await;
    tokio::time::sleep(FIRST_ACK_WAIT * 2).await;
    assert!(dispatcher.claim_first_chunk_pool_republish(&early.request_id));
    tokio::time::sleep(SCRIPTED_ACK_TIMEOUT).await;
    assert!(!dispatcher.claim_first_chunk_pool_republish(&late.request_id));
    streams.script(|script| script.has_leader = true);
    assert!(early.confirmed().await.is_err(), "moved, so not resent");
}

/// NATS counts the message id towards its limit of 1 MiB per message.
#[tokio::test(flavor = "multi_thread")]
async fn work_of_any_size_up_to_the_nats_limit_is_accepted() {
    const NATS_LIMIT: usize = 1024 * 1024;
    const LARGEST_INLINE: usize = NATS_LIMIT - 1024;
    const PROBE: usize = 100_000;
    let Some(streams) = ScriptedStreams::start(REQUEST_TIMEOUT).await else {
        return;
    };
    streams.script(|script| script.to_worker_stream = Answer::Stored);
    for endpoint in ["encode", "score", "generate"] {
        let send = async |text_bytes: usize| {
            streams.script(|script| script.copies.clear());
            let text = "x".repeat(text_bytes);
            if endpoint == "generate" {
                let sent = streams.generate_from(&text).await;
                sent.confirmed().await.expect("accepted");
            } else {
                let sent = streams.publish(endpoint, &[&text]).await;
                sent.confirmed().await.expect("accepted");
            }
            streams.script.lock().unwrap().last_payload
        };
        let envelope = send(PROBE).await - PROBE;
        assert_eq!(send(LARGEST_INLINE - envelope).await, LARGEST_INLINE);
        for size in [LARGEST_INLINE + 1, NATS_LIMIT] {
            let sent = send(size - envelope).await;
            assert!(sent < PROBE, "{endpoint}: {size} bytes are offloaded");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn no_wait_for_a_leader_exceeds_the_request_timeout() {
    // Leaves a second to ask for a leader after the acknowledgement timed out.
    let request_timeout = SCRIPTED_ACK_TIMEOUT + Duration::from_secs(2);
    let Some(streams) = ScriptedStreams::start(request_timeout).await else {
        return;
    };
    let sent = streams.generate().await;
    streams.script(|script| script.has_leader = false);
    let confirmed = tokio::time::timeout(request_timeout, sent.confirmed()).await;
    assert!(confirmed.expect("gives up in time").is_err());

    // After a reconnect, nothing is sent before the stream has a leader.
    streams.script(|script| script.copies.clear());
    streams.publisher.clear_caches();
    let started = Instant::now();
    let (outcome, _) = publish(&streams.publisher, worker_target()).await;
    assert!(outcome.is_err());
    let waited = started.elapsed();
    // A second before the request times out, as a resend would give up.
    let budget = request_timeout - Duration::from_secs(1);
    assert!(
        waited >= budget && waited < request_timeout,
        "gave up after {waited:?}"
    );
    assert!(streams.copies().await.is_empty());
}

/// How long after it starts a request may still be confirmed, when its own
/// timeout is longer.
const RETRY_BUDGET: Duration = Duration::from_secs(20);

/// A request that starts just after a reconnect has the same budget as one that
/// started just before: waiting for a stream leader and sending again share it.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_after_a_reconnect_waits_for_a_leader_within_the_retry_budget() {
    // Longer than a stream check and a first acknowledgement take, shorter
    // than the budget.
    const ELECTION: Duration = Duration::from_secs(12);
    let Some(streams) = ScriptedStreams::start(REQUEST_TIMEOUT).await else {
        return;
    };
    streams.script(|script| {
        script.has_leader = false;
        script.to_worker_stream = Answer::Stored;
        script.to_pool_stream = Answer::Lost;
    });
    streams.publisher.clear_caches();
    let started = Instant::now();
    let request = |target: PublishTarget| {
        let publisher = Arc::clone(&streams.publisher);
        tokio::spawn(async move {
            let (outcome, _) = publish(&publisher, target).await;
            (outcome, started.elapsed())
        })
    };
    let (stored, lost) = (request(worker_target()), request(pool_target()));
    tokio::time::sleep(ELECTION).await;
    streams.script(|script| script.has_leader = true);

    let (outcome, _) = stored.await.expect("request");
    outcome.expect("published once the stream has a leader");
    assert_eq!(streams.copies().await.len(), 1);
    // What the wait used is not available to send again.
    let (outcome, waited) = lost.await.expect("request");
    assert!(outcome.is_err());
    assert!(
        waited >= RETRY_BUDGET - Duration::from_secs(1) && waited < RETRY_BUDGET + FIRST_ACK_WAIT,
        "gave up after {waited:?}"
    );
}
