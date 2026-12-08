//! Integration test: work published while a NATS server of a three-server
//! cluster vanishes is stored, and stored once.
//!
//! Skips when `nats-server` is not on `PATH`, unless `NATS_URL` is set as in
//! CI, where a missing binary fails the test.

use std::collections::HashSet;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_nats::jetstream;
use async_nats::jetstream::stream::StorageType;
use sie_gateway::nats::manager::NatsManager;
use sie_gateway::queue::dispatch::{WorkDispatcher, WorkDispatcherExt};
use sie_gateway::queue::payload_store::DisabledPayloadStore;
use sie_gateway::queue::publisher::{
    GenerateInput, GenerateParams, PublishTarget, WorkParams, WorkPublisher, WorkStreamConfig,
};
use sie_gateway::state::config_epoch::ConfigEpoch;
use sie_gateway::state::model_registry::ModelRegistry;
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
/// After the first acknowledgement times out (5 s) and before the gateway has
/// replaced its connection (8 s).
const FALLBACK_DELAY: Duration = Duration::from_millis(6500);

struct Cluster {
    servers: Vec<Child>,
    ports: Vec<u16>,
    _dir: tempfile::TempDir,
}

impl Drop for Cluster {
    fn drop(&mut self) {
        for server in &mut self.servers {
            let _ = server.kill();
            let _ = server.wait();
        }
    }
}

fn free_ports(count: usize) -> Vec<u16> {
    let listeners: Vec<_> = (0..count)
        .map(|_| std::net::TcpListener::bind("127.0.0.1:0").expect("bind"))
        .collect();
    listeners
        .iter()
        .map(|listener| listener.local_addr().expect("address").port())
        .collect()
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

impl Cluster {
    async fn start() -> Option<Self> {
        let binary = nats_server_binary()?;
        let dir = tempfile::tempdir().expect("tempdir");
        let ports = free_ports(6);
        let (clients, routes) = ports.split_at(3);
        let route_urls = routes
            .iter()
            .map(|port| format!("nats://127.0.0.1:{port}"))
            .collect::<Vec<_>>()
            .join(",");
        let servers = (0..3)
            .map(|index| {
                let log = std::fs::File::create(dir.path().join(format!("n{index}.log")))
                    .expect("log file");
                Command::new(&binary)
                    .args(["-js", "-a", "127.0.0.1"])
                    .args([
                        "-n",
                        &format!("n{index}"),
                        "-p",
                        &clients[index].to_string(),
                    ])
                    .args(["--cluster_name", "test", "--no_advertise"])
                    .args(["--cluster", &format!("nats://127.0.0.1:{}", routes[index])])
                    .args(["--routes", &route_urls])
                    .arg("-sd")
                    .arg(dir.path().join(format!("n{index}")))
                    .stdout(Stdio::null())
                    .stderr(log)
                    .spawn()
                    .expect("start nats-server")
            })
            .collect();
        let cluster = Self {
            servers,
            ports: clients.to_vec(),
            _dir: dir,
        };
        for server in 0..cluster.servers.len() {
            cluster.connect(server).await;
        }
        Some(cluster)
    }

    async fn connect(&self, server: usize) -> jetstream::Context {
        let url = format!("nats://127.0.0.1:{}", self.ports[server]);
        for _ in 0..100 {
            if let Ok(client) = async_nats::connect(&url).await {
                return jetstream::new(client);
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("nats-server {server} did not start");
    }

    /// Stop the server without closing its connections, as when its machine
    /// is lost.
    fn freeze(&self, server: usize) {
        let status = Command::new("kill")
            .args(["-STOP", &self.servers[server].id().to_string()])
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
    while client.connection_state() != async_nats::connection::State::Connected {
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

/// Publish one request of one item and wait until it is confirmed or fails.
/// Keeps the result receiver, as a caller that still waits does.
async fn publish(
    publisher: &Arc<WorkPublisher>,
    target: PublishTarget,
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
            vec![rmpv::Value::Map(vec![("text".into(), "hello".into())])],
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
/// be confirmed. Returns the request ids, in order.
async fn publish_through_a_loss(
    publisher: &Arc<WorkPublisher>,
    target: PublishTarget,
    lose: impl FnOnce(),
) -> Vec<String> {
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
        *waited > Duration::from_secs(4),
        "nothing was lost: a request sent after the loss was confirmed in {waited:?}"
    );
    requests
        .into_iter()
        .filter_map(|(_, _, id, _)| id)
        .collect()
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

    let request_ids = publish_through_a_loss(&publisher, pool_target(), || cluster.freeze(0)).await;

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
    let request_ids = publish_through_a_loss(&publisher, worker_target(), || proxy.mute()).await;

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
    let params = WorkParams {
        generate: Some(GenerateParams {
            input: GenerateInput::Prompt {
                prompt: "hello".to_string(),
            },
            max_new_tokens: 4,
            ..Default::default()
        }),
        ..Default::default()
    };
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
