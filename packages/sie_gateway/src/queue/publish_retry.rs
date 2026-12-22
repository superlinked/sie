//! Sends a work item again when JetStream did not acknowledge it.
//!
//! An acknowledgement goes missing when the NATS server behind the gateway's
//! connection is lost, or when the stream is electing a new leader. The item
//! may or may not have been stored, so sending it again is safe only while the
//! stream still remembers its `Nats-Msg-Id`:
//!
//! - The stream is file-backed with at least three replicas. Every replica
//!   keeps the ids of the items it stored, so a new leader still has them. A
//!   restarted memory-backed or single-replica stream may not.
//! - The item is younger than the stream's duplicate window.
//! - The stream is older than the item, so it is not a replacement.
//!
//! In every other case the item fails as it would without a retry.
//!
//! A server that restarts reloads the ids of the items still in the stream, not
//! of those already consumed, and the stream's configuration does not show that.
//! An item could therefore run twice if it was consumed while its
//! acknowledgement was lost, and any replica then restarts and leads the stream
//! before the item is sent again.

use std::collections::HashSet;
use std::future::ready;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_nats::jetstream;
use async_nats::jetstream::context::{GetStreamErrorKind, PublishError, PublishErrorKind};
use async_nats::jetstream::stream::StorageType;
use async_nats::jetstream::ErrorCode;
use bytes::Bytes;
use dashmap::DashMap;
use futures_util::{stream, StreamExt};
use tokio::sync::{watch, Mutex, OwnedSemaphorePermit, Semaphore};
use tracing::{debug, info};

use super::publisher::{PendingAcks, PublishAcks, WorkStreamConfig};

/// How long an item may stay unacknowledged before the stream is asked whether
/// it can be sent again. The first acknowledgement still counts if it is late.
/// Directly dispatched work waits until that one times out, unless the
/// connection is replaced: a resend on a slow stream would rule out its timed
/// fallback to the pool.
pub(super) const FIRST_ACK_WAIT: Duration = Duration::from_secs(1);
/// How long after it starts a request's items may still be confirmed, if the
/// request's own timeout is not shorter. It covers noticing a vanished server
/// (3 s), several reconnect attempts that time out (1 s each), and a leader
/// election, which can take 10 s. A request that starts after a reconnect first
/// waits for its stream to have a leader, and sends again only within what is
/// left, so it is not confirmed later than one that started just before.
pub(super) const RETRY_BUDGET: Duration = Duration::from_secs(20);
const MIN_REPLICAS: usize = 3;
/// Part of the duplicate window kept free for a message that is slow to arrive.
/// A paused server can still deliver the first copy when it resumes.
const DUPLICATE_WINDOW_MARGIN: Duration = Duration::from_secs(90);
/// Accepted difference between the gateway and NATS server clocks.
const CLOCK_SKEW_TOLERANCE: Duration = Duration::from_secs(5);
const STREAM_CHECK_TIMEOUT: Duration = Duration::from_secs(1);
const RESEND_ACK_TIMEOUT: Duration = Duration::from_secs(2);
const INITIAL_BACKOFF: Duration = Duration::from_millis(100);
const MAX_BACKOFF: Duration = Duration::from_millis(250);
/// Bound on the unacknowledged payloads one gateway keeps. A request above it
/// is published without a retry.
const MAX_RETAINED_BYTES: usize = 128 * 1024 * 1024;

/// What the request's collector knows about its items, shared with the task
/// that waits for their acknowledgements.
#[derive(Debug)]
pub(super) struct Delivery {
    delivered: Box<[AtomicBool]>,
    route: AtomicU8,
    closed: AtomicBool,
}

/// Bits of [`Delivery::route`]. Streams cannot recognise each other's items, so
/// a timeout may send a request's items either again or to another stream,
/// never both.
const RESENT: u8 = 1;
const SUPERSEDED: u8 = 2;

impl Delivery {
    /// The broker has the item, or a replacement for it.
    pub(super) fn mark_delivered(&self, index: usize) {
        if let Some(delivered) = self.delivered.get(index) {
            delivered.store(true, Ordering::Release);
        }
    }

    /// The caller gave up, or the worker declined the item. Nothing is sent
    /// again after this.
    pub(super) fn supersede(&self) {
        self.route.fetch_or(SUPERSEDED, Ordering::AcqRel);
    }

    /// Claim the items for another stream. Permanent, because that publish may
    /// be stored even when it is not acknowledged. False when they are already
    /// being sent again.
    #[must_use]
    pub(super) fn try_supersede(&self) -> bool {
        self.claim(SUPERSEDED, RESENT)
    }

    /// Claim the items for a resend. Until then, a timed fallback may take them.
    #[must_use]
    pub(super) fn try_resend(&self) -> bool {
        self.claim(RESENT, SUPERSEDED)
    }

    fn claim(&self, wanted: u8, excluded: u8) -> bool {
        self.route
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |route| {
                (route & excluded == 0).then_some(route | wanted)
            })
            .is_ok()
    }

    fn is_delivered(&self, index: usize) -> bool {
        self.delivered
            .get(index)
            .is_some_and(|delivered| delivered.load(Ordering::Acquire))
    }

    fn is_stopped(&self) -> bool {
        self.closed.load(Ordering::Acquire) || self.route.load(Ordering::Acquire) & SUPERSEDED != 0
    }
}

/// The collector's end of [`Delivery`]. Dropping the collector closes it, after
/// which nothing is sent again.
#[derive(Debug)]
pub(super) struct DeliveryOwner(Arc<Delivery>);

impl DeliveryOwner {
    pub(super) fn new(items: usize) -> Self {
        Self(Arc::new(Delivery {
            delivered: (0..items).map(|_| AtomicBool::new(false)).collect(),
            route: AtomicU8::new(0),
            closed: AtomicBool::new(false),
        }))
    }

    pub(super) fn share(&self) -> Arc<Delivery> {
        Arc::clone(&self.0)
    }
}

impl std::ops::Deref for DeliveryOwner {
    type Target = Delivery;

    fn deref(&self) -> &Delivery {
        &self.0
    }
}

impl Drop for DeliveryOwner {
    fn drop(&mut self) {
        self.0.closed.store(true, Ordering::Release);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamCheck {
    /// No leader answered, or the connection is down.
    NoAnswer,
    /// The stream does not exist, or does not keep message ids across the loss
    /// of a server.
    Unsafe,
    Replicated {
        created_unix_ns: i128,
        duplicate_window: Duration,
    },
}

impl StreamCheck {
    fn from_info(info: &jetstream::stream::Info) -> Self {
        if info.config.storage != StorageType::File || info.config.num_replicas < MIN_REPLICAS {
            return Self::Unsafe;
        }
        // During an election, replicas answer with their own configuration.
        if info.cluster.as_ref().is_none_or(|c| c.leader.is_none()) {
            return Self::NoAnswer;
        }
        Self::Replicated {
            created_unix_ns: info.created.unix_timestamp_nanos(),
            duplicate_window: info.config.duplicate_window,
        }
    }

    fn remembers(self, first_publish: Instant) -> bool {
        let Self::Replicated {
            created_unix_ns,
            duplicate_window,
        } = self
        else {
            return false;
        };
        let item_age = first_publish.elapsed();
        let now_unix_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as i128;
        let newest_accepted = now_unix_ns - (item_age + CLOCK_SKEW_TOLERANCE).as_nanos() as i128;
        created_unix_ns <= newest_accepted && item_age + DUPLICATE_WINDOW_MARGIN <= duplicate_window
    }
}

type CheckSlot = Arc<Mutex<Option<(Instant, StreamCheck)>>>;

/// Removes a stream's slot after its last waiter, also when a wait is cancelled.
/// Declare it before the slot, so that the slot is released first.
struct RemoveUnusedSlot<'a> {
    checks: &'a DashMap<String, CheckSlot>,
    stream: &'a str,
}

impl Drop for RemoveUnusedSlot<'_> {
    fn drop(&mut self) {
        self.checks
            .remove_if(self.stream, |_, slot| Arc::strong_count(slot) == 1);
    }
}

/// Shared by every request of one gateway.
pub(super) struct PublishRetrier {
    jetstream: jetstream::Context,
    retained: Arc<Semaphore>,
    checks: DashMap<String, CheckSlot>,
    reconnects: watch::Sender<u64>,
    budget: Duration,
}

impl PublishRetrier {
    /// `None` when the configured streams do not allow a retry.
    pub(super) fn for_streams(
        jetstream: &jetstream::Context,
        stream: &WorkStreamConfig,
        request_timeout: Duration,
    ) -> Option<Arc<Self>> {
        (stream.storage == StorageType::File && stream.num_replicas >= MIN_REPLICAS).then(|| {
            Arc::new(Self {
                jetstream: jetstream.clone(),
                retained: Arc::new(Semaphore::new(MAX_RETAINED_BYTES)),
                checks: DashMap::new(),
                reconnects: watch::Sender::new(0),
                // A failure is reported before the request itself times out.
                budget: request_timeout
                    .saturating_sub(Duration::from_secs(1))
                    .min(RETRY_BUDGET),
            })
        })
    }

    /// Keep `bytes` of payload until the request is confirmed or fails.
    pub(super) fn retain(&self, bytes: usize) -> Option<OwnedSemaphorePermit> {
        let bytes = u32::try_from(bytes).ok()?;
        Arc::clone(&self.retained)
            .try_acquire_many_owned(bytes)
            .ok()
    }

    /// Reports every reconnect from now on.
    pub(super) fn reconnects(&self) -> watch::Receiver<u64> {
        self.reconnects.subscribe()
    }

    pub(super) fn mark_reconnected(&self) {
        self.reconnects.send_modify(|count| *count += 1);
    }

    /// After a reconnect, wait until the stream has a leader that can answer,
    /// within the budget of the request that `started` then. Nothing has been
    /// published yet, so this needs no duplicate protection.
    pub(super) async fn wait_for_stream(
        &self,
        stream: &str,
        started: Instant,
    ) -> Result<(), String> {
        if *self.reconnects.borrow() == 0 {
            return Ok(());
        }
        let mut backoff = INITIAL_BACKOFF;
        let deadline = tokio::time::Instant::from_std(started + self.budget);
        tokio::time::timeout_at(deadline, async {
            while self.check_stream(stream).await == StreamCheck::NoAnswer {
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_BACKOFF);
            }
        })
        .await
        .map_err(|_| format!("create/get stream {stream}: no answer from its leader"))
    }

    /// Ask the stream's leader for its configuration. Requests that wait at the
    /// same time share one answer, so an outage costs one small request per
    /// stream and round, however many items wait.
    async fn check_stream(&self, stream: &str) -> StreamCheck {
        let asked = Instant::now();
        let _cleanup = RemoveUnusedSlot {
            checks: &self.checks,
            stream,
        };
        let slot = CheckSlot::clone(&self.checks.entry(stream.to_string()).or_default());
        let mut last = slot.lock().await;
        match *last {
            Some((started, check)) if started >= asked => check,
            _ => {
                let started = Instant::now();
                let check = self.query_stream(stream).await;
                *last = Some((started, check));
                check
            }
        }
    }

    async fn query_stream(&self, stream: &str) -> StreamCheck {
        let answer =
            tokio::time::timeout(STREAM_CHECK_TIMEOUT, self.jetstream.get_stream(stream)).await;
        let stream = match answer {
            Ok(Ok(stream)) => stream,
            Ok(Err(error)) => {
                return match error.kind() {
                    GetStreamErrorKind::Request => StreamCheck::NoAnswer,
                    GetStreamErrorKind::JetStream(error) if is_transient(&error) => {
                        StreamCheck::NoAnswer
                    }
                    _ => StreamCheck::Unsafe,
                }
            }
            Err(_) => return StreamCheck::NoAnswer,
        };
        StreamCheck::from_info(stream.cached_info())
    }
}

/// One published item whose acknowledgement is missing.
pub(super) struct UnconfirmedItem {
    pub(super) index: usize,
    pub(super) message_id: String,
    pub(super) payload: Bytes,
}

/// Everything needed to send a request's items again.
pub(super) struct Resend {
    pub(super) retrier: Arc<PublishRetrier>,
    pub(super) stream: String,
    pub(super) subject: String,
    pub(super) delivery: Arc<Delivery>,
    /// When the request started. Its budget counts from here, so the wait for
    /// a stream leader before `first_publish` comes out of it.
    pub(super) started: Instant,
    /// The age of the items, for the stream's duplicate window.
    pub(super) first_publish: Instant,
    pub(super) has_fallback: bool,
    pub(super) reconnects: watch::Receiver<u64>,
    pub(super) _retained: OwnedSemaphorePermit,
}

impl Resend {
    /// Send `items` again until the broker has them all. `late` holds the
    /// acknowledgements of the first publish that may still arrive. Returns
    /// `error`, the failure of the first publish, when neither confirms them.
    pub(super) async fn run(
        self,
        request_id: &str,
        context: &'static str,
        mut items: Vec<UnconfirmedItem>,
        mut late: PendingAcks,
        error: String,
    ) -> Result<(), String> {
        let unconfirmed = items.len();
        let deadline = tokio::time::Instant::from_std(self.started + self.retrier.budget);
        late.report_to(Arc::clone(&self.delivery));
        tokio::select! {
            _ = tokio::time::timeout_at(
                deadline,
                self.resend_until_confirmed(request_id, context, &mut items),
            ) => {}
            () = self.first_publish_confirmed(&mut late, unconfirmed) => {}
        }
        items.retain(|item| !self.delivery.is_delivered(item.index));
        if !items.is_empty() {
            late.drain().await;
            items.retain(|item| !self.delivery.is_delivered(item.index));
        }
        let confirmed = items.is_empty();
        info!(
            request_id = %request_id,
            context,
            stream = %self.stream,
            unconfirmed,
            confirmed,
            elapsed_ms = self.first_publish.elapsed().as_millis(),
            "retried work that JetStream had not acknowledged"
        );
        if confirmed {
            Ok(())
        } else {
            Err(error)
        }
    }

    /// Returns only if the first publish of all `unconfirmed` items is
    /// acknowledged after all.
    async fn first_publish_confirmed(&self, late: &mut PendingAcks, unconfirmed: usize) {
        if late.drain().await < unconfirmed {
            // Claimed before the stream answers, so that no fallback starts
            // while the gateway is still disconnected.
            let _ = self.delivery.try_resend();
            std::future::pending::<()>().await;
        }
    }

    /// Returns when `items` is empty or nothing more may be sent.
    async fn resend_until_confirmed(
        &self,
        request_id: &str,
        context: &'static str,
        items: &mut Vec<UnconfirmedItem>,
    ) {
        let mut reconnects = self.retrier.reconnects();
        let mut backoff = INITIAL_BACKOFF;
        loop {
            let round = async {
                let next = self.resend_round(request_id, context, items).await;
                if next.is_continue() {
                    tokio::time::sleep(backoff).await;
                }
                next
            };
            tokio::select! {
                next = round => {
                    if next.is_break() {
                        return;
                    }
                    backoff = (backoff * 2).min(MAX_BACKOFF);
                }
                // Whatever the round is waiting for went to the old connection.
                _ = reconnects.changed() => backoff = INITIAL_BACKOFF,
            }
        }
    }

    async fn resend_round(
        &self,
        request_id: &str,
        context: &'static str,
        items: &mut Vec<UnconfirmedItem>,
    ) -> ControlFlow<()> {
        let check = self.retrier.check_stream(&self.stream).await;
        items.retain(|item| !self.delivery.is_delivered(item.index));
        if items.is_empty() || self.delivery.is_stopped() {
            return ControlFlow::Break(());
        }
        if check == StreamCheck::NoAnswer {
            return ControlFlow::Continue(());
        }
        if !check.remembers(self.first_publish) {
            debug!(
                request_id = %request_id,
                stream = %self.stream,
                ?check,
                "not resending: the stream may not recognise a duplicate"
            );
            return ControlFlow::Break(());
        }
        if !self.delivery.try_resend() {
            return ControlFlow::Break(());
        }
        let acks = self.resend_once(request_id, context, items).await;
        let confirmed: HashSet<usize> = acks.confirmed.into_iter().collect();
        items.retain(|item| !confirmed.contains(&item.index));
        if acks.refused || items.is_empty() {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }

    async fn resend_once(
        &self,
        request_id: &str,
        context: &'static str,
        items: &[UnconfirmedItem],
    ) -> PublishAcks {
        let mut acks = PendingAcks::new(request_id, context);
        // A reconnect can cancel this round after some items were confirmed.
        acks.report_to(Arc::clone(&self.delivery));
        let sends = stream::iter(items)
            .take_while(|_| ready(!self.delivery.is_stopped()))
            .then(|item| async move {
                let message = jetstream::message::PublishMessage::build()
                    .message_id(&item.message_id)
                    .payload(item.payload.clone());
                let jetstream = &self.retrier.jetstream;
                let ack = jetstream.send_publish(self.subject.clone(), message).await;
                ack.map(|ack| (item.index, ack))
            });
        let sent = acks.send_all(sends).await;
        let mut acks = acks.finish(RESEND_ACK_TIMEOUT).await;
        if let Err(error) = sent {
            acks.record_error(&error);
        }
        acks
    }
}

/// Whether a failed acknowledgement leaves room for a retry. A rejection such
/// as a full stream does not.
pub(super) fn may_resend(error: &PublishError) -> bool {
    match error.kind() {
        PublishErrorKind::TimedOut
        | PublishErrorKind::BrokenPipe
        | PublishErrorKind::StreamNotFound => true,
        PublishErrorKind::Other => std::error::Error::source(error)
            .and_then(|source| source.downcast_ref::<jetstream::Error>())
            .is_some_and(is_transient),
        _ => false,
    }
}

fn is_transient(error: &jetstream::Error) -> bool {
    matches!(
        error.error_code(),
        ErrorCode::CLUSTER_NOT_AVAILABLE
            | ErrorCode::CLUSTER_NOT_LEADER
            // The first copy is stored but not yet committed.
            | ErrorCode::STREAM_DUPLICATE_MESSAGE_CONFLICT
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: Duration = Duration::from_secs(120);

    fn replicated(created_ago: Duration, duplicate_window: Duration) -> StreamCheck {
        let created = SystemTime::now() - created_ago;
        StreamCheck::Replicated {
            created_unix_ns: created.duration_since(UNIX_EPOCH).unwrap().as_nanos() as i128,
            duplicate_window,
        }
    }

    fn published_ago(age: Duration) -> Instant {
        Instant::now().checked_sub(age).expect("monotonic clock")
    }

    #[test]
    fn a_stream_is_trusted_only_while_it_must_still_know_the_item() {
        let hour = Duration::from_secs(3600);
        let item = published_ago(Duration::from_secs(10));
        assert!(replicated(hour, WINDOW).remembers(item));
        assert!(!StreamCheck::NoAnswer.remembers(item));
        assert!(!StreamCheck::Unsafe.remembers(item));
        // Within the margin of the duplicate window, and past it.
        assert!(replicated(hour, Duration::from_secs(101)).remembers(item));
        assert!(!replicated(hour, Duration::from_secs(99)).remembers(item));
        assert!(!replicated(hour, WINDOW).remembers(published_ago(WINDOW)));
        // Created after the item, or too close to it to tell.
        assert!(!replicated(Duration::from_secs(1), WINDOW).remembers(item));
        assert!(!replicated(Duration::from_secs(12), WINDOW).remembers(item));
        assert!(replicated(Duration::from_secs(16), WINDOW).remembers(item));
    }

    #[test]
    fn only_a_replicated_stream_with_a_leader_is_ready() {
        let check = |storage: &str, replicas: usize, cluster: serde_json::Value| {
            let info = serde_json::json!({
                "config": {
                    "name": "WORK_POOL_default", "subjects": ["sie.work.default.*.*.*"],
                    "retention": "workqueue", "max_consumers": -1, "max_msgs": -1,
                    "max_bytes": -1, "discard": "new", "max_age": 0, "storage": storage,
                    "num_replicas": replicas, "duplicate_window": 120_000_000_000_u64
                },
                "created": "2026-01-01T00:00:00Z",
                "state": {
                    "messages": 0, "bytes": 0, "first_seq": 0, "last_seq": 0,
                    "first_ts": "0001-01-01T00:00:00Z", "last_ts": "0001-01-01T00:00:00Z",
                    "consumer_count": 1
                },
                "cluster": cluster
            });
            StreamCheck::from_info(&serde_json::from_value(info).expect("stream info"))
        };
        let led = serde_json::json!({"name": "c", "leader": "n0"});
        let leaderless = serde_json::json!({"name": "c"});
        assert!(check("file", 3, led.clone()).remembers(Instant::now()));
        assert_eq!(check("file", 3, leaderless), StreamCheck::NoAnswer);
        assert_eq!(check("file", 1, led.clone()), StreamCheck::Unsafe);
        assert_eq!(check("memory", 3, led), StreamCheck::Unsafe);
    }

    #[test]
    fn the_default_duplicate_window_covers_the_whole_budget() {
        assert!(RETRY_BUDGET + DUPLICATE_WINDOW_MARGIN < WINDOW);
    }

    /// A retrier whose connection is never established.
    async fn disconnected_retrier() -> Arc<PublishRetrier> {
        let client = async_nats::ConnectOptions::new()
            .retry_on_initial_connect()
            .connect("nats://127.0.0.1:1")
            .await
            .unwrap();
        let streams = WorkStreamConfig {
            max_age: Duration::from_secs(300),
            storage: StorageType::File,
            num_replicas: 3,
        };
        let timeout = Duration::from_secs(60);
        PublishRetrier::for_streams(&jetstream::new(client), &streams, timeout).unwrap()
    }

    #[tokio::test]
    async fn a_cancelled_stream_check_leaves_nothing_behind() {
        let retrier = disconnected_retrier().await;
        let checks = async { tokio::join!(retrier.check_stream("s"), retrier.check_stream("s")) };
        let cancelled = tokio::time::timeout(Duration::from_millis(50), checks).await;
        assert!(cancelled.is_err());
        assert!(retrier.checks.is_empty());
    }

    #[tokio::test]
    async fn retained_payloads_are_bounded() {
        let retrier = disconnected_retrier().await;
        let retained = retrier.retain(128 * 1024 * 1024).expect("the limit");
        assert!(retrier.retain(1).is_none());
        drop(retained);
        assert!(retrier.retain(1).is_some());
    }

    #[test]
    fn items_are_resent_or_sent_elsewhere_but_not_both() {
        let resent = DeliveryOwner::new(1);
        assert!(resent.try_resend());
        assert!(!resent.try_supersede());
        assert!(resent.try_resend(), "a later round may resend again");

        let moved = DeliveryOwner::new(1);
        assert!(moved.try_supersede());
        assert!(!moved.try_resend());
        assert!(moved.try_supersede(), "a failed move may be repeated");

        // A cancel stops the resend without opening the way to another stream.
        resent.supersede();
        assert!(!resent.try_resend());
        assert!(!resent.try_supersede());
    }

    #[test]
    fn dropping_the_collector_closes_its_delivery() {
        let owner = DeliveryOwner::new(2);
        let delivery = owner.share();
        owner.mark_delivered(1);
        owner.mark_delivered(2);
        assert!(!delivery.is_delivered(0) && delivery.is_delivered(1));
        assert!(!delivery.is_stopped());
        drop(owner);
        assert!(delivery.is_stopped());
    }

    #[test]
    fn only_a_missing_answer_is_retried() {
        for kind in [
            PublishErrorKind::TimedOut,
            PublishErrorKind::BrokenPipe,
            PublishErrorKind::StreamNotFound,
        ] {
            assert!(may_resend(&PublishError::new(kind)), "{kind:?}");
        }
        assert!(!may_resend(&PublishError::new(PublishErrorKind::Other)));

        let refusal = |code: u64| {
            let error: jetstream::Error = serde_json::from_value(serde_json::json!({
                "code": 503, "err_code": code, "description": "refused"
            }))
            .unwrap();
            may_resend(&PublishError::with_source(PublishErrorKind::Other, error))
        };
        assert!(refusal(10008), "no leader");
        assert!(refusal(10158), "the first copy is not committed yet");
        assert!(!refusal(10077), "the stream is full");
    }
}
