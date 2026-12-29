//! Sends recent results again after the sidecar's NATS connection was replaced.
//!
//! Core NATS does not confirm a publish. When a server vanishes without closing
//! the connection, everything written before the client notices is lost. A
//! gateway that used the same server may reconnect later than the sidecar, and
//! nothing tells the sidecar when: for over a minute the other servers accept
//! messages for the subscription that the vanished server held. So the results
//! are repeated. The gateway keeps the first result of an item and ignores
//! copies.
//!
//! The lost ACKs are never sent again. Without a confirmation that the gateway
//! has the result, the redelivery after `ack_wait` must stay possible.

use std::collections::VecDeque;
use std::future::Future;
use std::hash::{BuildHasher, RandomState};
use std::sync::Mutex;
use std::time::Duration;

use async_nats::{Event, Subject};
use bytes::Bytes;
use tokio::sync::Notify;
use tokio::time::Instant;
use tracing::{info, warn};

use crate::kept_results::{KeptResults, ResultsWanted, MAX_QUESTION_BYTES};
use crate::nats_consumer::PING_INTERVAL;

/// A message can be lost if it was sent this long before the disconnect: the
/// client notices after three PING intervals, and the server may have stopped
/// reading shortly before its last answer.
const LOSS_WINDOW: Duration = Duration::from_secs(PING_INTERVAL.as_secs() * 3 + 1);
/// When the results are sent again, counted from the reconnect. Each sidecar
/// adds its own jitter. The last round is not earlier than a redelivery would be.
const ROUNDS: [Duration; 8] = [
    Duration::ZERO,
    Duration::from_millis(500),
    Duration::from_secs(1),
    Duration::from_secs(2),
    Duration::from_secs(4),
    Duration::from_secs(8),
    Duration::from_secs(16),
    Duration::from_secs(30),
];
/// Further reconnects start the rounds again, but not for older results.
const MAX_AGE: Duration = Duration::from_secs(45);

// Many sidecars reconnect together when a NATS server restarts. If their copies
// overload a gateway's connection, the server closes it, and results that were
// never sent before are lost. These bounds keep the copies of 100 sidecars small.
/// Larger results are sent again only once, unless a gateway asks for them.
const MAX_RESULT_BYTES: usize = 64 * 1024;
/// Bound on the results in the log, and on those being repeated. The oldest go
/// first.
const MAX_BYTES: usize = 4 * 1024 * 1024;
/// Shared by all copies: the repeated results and those a gateway asks for.
/// While one kind is sent, the other gets half, so that large copies do not hold
/// up the small ones. A copy that has its time already keeps it, so both together
/// can reach 1.5 times this rate until that ends. That is 8 s at most for one
/// gateway, and longer if several have large results, because the next copy to
/// each of them gets its time at once.
const BYTES_PER_SECOND: usize = 1024 * 1024;
/// Many small results can get too old at the same time.
const WARNING_INTERVAL: Duration = Duration::from_secs(1);
/// How far a late timer may be made up for.
const MAX_CATCH_UP: Duration = Duration::from_millis(10);
/// A smaller result counts as this much, which also bounds the message rate.
const MIN_COUNTED_BYTES: usize = 1024;

struct Sent {
    at: Instant,
    subject: Subject,
    payload: Bytes,
    counted: usize,
}

#[derive(Default)]
struct Results {
    sent: VecDeque<Sent>,
    bytes: usize,
}

impl Results {
    fn push(&mut self, sent: Sent) {
        self.bytes += sent.counted;
        self.sent.push_back(sent);
        self.drop_oldest_while(|bytes, _| bytes > MAX_BYTES);
    }

    fn drop_oldest_while(&mut self, unwanted: impl Fn(usize, &Sent) -> bool) {
        while let Some(oldest) = self.sent.pop_front_if(|sent| unwanted(self.bytes, sent)) {
            self.bytes -= oldest.counted;
        }
    }

    fn drop_older_than(&mut self, age: Duration, now: Instant) {
        self.drop_oldest_while(|_, sent| now.saturating_duration_since(sent.at) > age);
    }
}

#[derive(Default)]
struct State {
    recent: Results,
    repeated: Results,
    kept: KeptResults,
    disconnected_at: Option<Instant>,
    reconnected_at: Option<Instant>,
    /// When the next result may be repeated.
    next_repeat_at: Option<Instant>,
}

impl State {
    fn prune(&mut self) {
        let now = Instant::now();
        self.recent
            .drop_older_than(LOSS_WINDOW, self.disconnected_at.unwrap_or(now));
        self.repeated.drop_older_than(MAX_AGE, now);
        self.kept.prune();
    }
}

/// Results that were dropped before they were sent again, until a warning tells it.
#[derive(Default)]
struct Unsent {
    results: usize,
    next_warning_at: Option<Instant>,
}

impl Unsent {
    /// Add `dropped` results. Returns the number for a warning, if one is due.
    fn add(&mut self, dropped: usize) -> Option<usize> {
        self.results += dropped;
        let now = Instant::now();
        if self.results == 0 || self.next_warning_at.is_some_and(|at| at > now) {
            return None;
        }
        self.next_warning_at = Some(now + WARNING_INTERVAL);
        Some(std::mem::take(&mut self.results))
    }

    /// When the warning about the rest is due.
    fn due_at(&self) -> Option<Instant> {
        self.next_warning_at.filter(|_| self.results > 0)
    }
}

#[derive(Default)]
pub struct SentLog {
    state: Mutex<State>,
    reconnected: Notify,
    wanted: Notify,
}

impl SentLog {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Call before the publish, so that no result is missing from the log.
    /// `allocated` is the memory that `payload` keeps in use.
    pub(crate) fn record(&self, subject: Subject, payload: Bytes, allocated: usize) {
        if payload.len() > MAX_RESULT_BYTES {
            return;
        }
        let mut state = self.state();
        let sent = Sent {
            at: Instant::now(),
            subject,
            payload,
            counted: allocated.max(MIN_COUNTED_BYTES),
        };
        // A gateway that is still disconnected misses these too, and their ACKs
        // are not lost.
        if state
            .reconnected_at
            .is_some_and(|at| at.elapsed() <= LOSS_WINDOW)
        {
            state.repeated.push(sent);
        } else {
            state.recent.push(sent);
        }
        state.prune();
    }

    /// Keep a published result for a gateway that asks for it. `messages` are
    /// all its chunks, or one message.
    pub(crate) fn keep(
        &self,
        subject: Subject,
        item_index: u32,
        messages: Vec<Bytes>,
        allocated: usize,
    ) {
        self.state()
            .kept
            .push(subject, item_index, messages, allocated);
    }

    /// The gateway `router_id` asks for results. Returns how many are here and
    /// not already on their way. The error is a fixed label: the decoder's message
    /// can repeat what the sender wrote.
    pub(crate) fn want(&self, router_id: &str, question: &[u8]) -> Result<usize, &'static str> {
        if question.len() > MAX_QUESTION_BYTES {
            return Err("too_large");
        }
        let question: ResultsWanted<'_> =
            rmp_serde::from_slice(question).map_err(|_| "undecodable")?;
        let items = question.items();
        let mut state = self.state();
        let found = state.kept.want(router_id, &items, question.total);
        drop(state);
        if found > 0 {
            self.wanted.notify_one();
        }
        Ok(found)
    }

    pub(crate) fn observe(&self, event: &Event) {
        let mut state = self.state();
        match event {
            Event::Disconnected => {
                state.disconnected_at.get_or_insert_with(Instant::now);
            }
            Event::Connected if state.disconnected_at.is_some() => {
                state.prune();
                if let Some(at) = state.disconnected_at.take() {
                    let kept = &mut state.kept;
                    kept.want_larger_than(MAX_RESULT_BYTES, at, LOSS_WINDOW);
                    self.wanted.notify_one();
                }
                state.reconnected_at = Some(Instant::now());
                for sent in std::mem::take(&mut state.recent).sent {
                    state.repeated.push(sent);
                }
                self.reconnected.notify_one();
            }
            _ => {}
        }
    }

    /// Wait until the connection has been replaced.
    async fn replaced(&self) {
        while tokio::time::timeout(LOSS_WINDOW, self.reconnected.notified())
            .await
            .is_err()
        {
            self.state().prune();
        }
    }

    /// After each reconnect, pass the results that a gateway may have missed to
    /// `send`, once per round.
    pub(crate) async fn repeat<F: Future<Output = ()>>(
        &self,
        mut send: impl FnMut(Subject, Bytes) -> F,
    ) {
        self.replaced().await;
        loop {
            tokio::select! {
                biased;
                () = self.replaced() => {}
                () = self.send_rounds(&mut send) => self.replaced().await,
            }
        }
    }

    async fn send_rounds<F: Future<Output = ()>>(
        &self,
        send: &mut impl FnMut(Subject, Bytes) -> F,
    ) {
        let reconnected_at = Instant::now();
        for round in ROUNDS {
            let jitter = round
                .max(Duration::from_secs(1))
                .mul_f64(random_fraction() / 4.0);
            tokio::time::sleep_until(reconnected_at + round + jitter).await;
            let copies: Vec<_> = {
                let mut state = self.state();
                state.prune();
                let repeated = state.repeated.sent.iter();
                repeated
                    .map(|sent| {
                        (
                            sent.at,
                            sent.subject.clone(),
                            sent.payload.clone(),
                            sent.counted,
                        )
                    })
                    .collect()
            };
            if !copies.is_empty() {
                info!(
                    messages = copies.len(),
                    "repeating results after a NATS reconnect"
                );
            }
            for (at, subject, payload, counted) in copies {
                // The client would queue the copies and send them all at once
                // after the reconnect, which starts the rounds again.
                if self.state().disconnected_at.is_some() {
                    std::future::pending::<()>().await;
                }
                if at.elapsed() > MAX_AGE {
                    continue;
                }
                send(subject, payload).await;
                let next = self.next_repeat_after(counted);
                tokio::time::sleep_until(next).await;
            }
        }
    }

    /// Pass the results that gateways ask for to `send`, and after a reconnect
    /// the large results that were probably lost.
    pub(crate) async fn send_wanted<F: Future<Output = ()>>(
        &self,
        mut send: impl FnMut(Subject, Bytes) -> F,
    ) {
        let mut unsent = Unsent::default();
        loop {
            let (wake_at, dropped) = self.plan_wanted();
            // Only here, where the lock is free again: writing can block, and every
            // result needs the lock.
            if let Some(results) = unsent.add(dropped) {
                warn!(results, "dropped results that were still to be sent again");
            }
            let wake_at = [wake_at, unsent.due_at()].into_iter().flatten().min();
            let Some(wake_at) = wake_at else {
                self.wanted.notified().await;
                continue;
            };
            tokio::select! {
                biased;
                () = tokio::time::sleep_until(wake_at) => {}
                // A new answer may start earlier.
                () = self.wanted.notified() => continue,
            }
            // Without a pause between the chunks: the gateway reserves memory from
            // the first to the last, and fails requests when it has none. If the
            // connection is lost meanwhile, the client sends the rest of this one
            // result right after the reconnect.
            if let Some((subject, messages)) = self.take_wanted() {
                for payload in messages {
                    send(subject.clone(), payload).await;
                }
            }
        }
    }

    /// While disconnected, the client would queue the copies. They are then the
    /// first ones after the reconnect.
    fn plan_wanted(&self) -> (Option<Instant>, usize) {
        let mut state = self.state();
        if state.disconnected_at.is_some() {
            state.kept.put_back();
            return (None, 0);
        }
        let earliest = Instant::now() - MAX_CATCH_UP;
        let is_shared = state.next_repeat_at.is_some_and(|at| at >= earliest);
        state.kept.plan(rate(is_shared), earliest)
    }

    fn take_wanted(&self) -> Option<(Subject, Vec<Bytes>)> {
        let mut state = self.state();
        let is_connected = state.disconnected_at.is_none();
        is_connected.then(|| state.kept.take()).flatten()
    }

    /// When the next result may be repeated after one of `counted` bytes.
    fn next_repeat_after(&self, counted: usize) -> Instant {
        let earliest = Instant::now() - MAX_CATCH_UP;
        let mut state = self.state();
        let bytes_per_second = rate(state.kept.is_sending(earliest));
        let start = state.next_repeat_at.map_or(earliest, |at| at.max(earliest));
        let next = start + Duration::from_secs_f64(counted as f64 / bytes_per_second as f64);
        state.next_repeat_at = Some(next);
        next
    }
}

/// Bytes per second for one kind of copies.
fn rate(is_shared: bool) -> usize {
    BYTES_PER_SECOND / if is_shared { 2 } else { 1 }
}

/// From 0 to 1, different for each call and process.
pub(crate) fn random_fraction() -> f64 {
    RandomState::new().hash_one(()) as f64 / u64::MAX as f64
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    const MIB: usize = 1024 * 1024;

    type Copies = Arc<Mutex<Vec<(Instant, Bytes)>>>;

    fn start() -> (Arc<SentLog>, Copies) {
        let (log, copies) = (Arc::new(SentLog::default()), Copies::default());
        let (repeating, seen) = (Arc::clone(&log), Arc::clone(&copies));
        tokio::spawn(async move {
            let send = |_, payload| {
                seen.lock().unwrap().push((Instant::now(), payload));
                async {}
            };
            tokio::join!(repeating.repeat(send), repeating.send_wanted(send));
        });
        (log, copies)
    }

    fn keep(log: &SentLog, request: &str, item: u32, messages: &[&'static str]) {
        let messages: Vec<_> = messages.iter().map(|&chunk| Bytes::from(chunk)).collect();
        let size = messages.iter().map(Bytes::len).sum();
        log.keep(format!("_INBOX.{request}").into(), item, messages, size);
    }

    /// A gateway asks for the items `0..here` of its request `r`, and for more that
    /// are not here.
    fn ask_as(log: &SentLog, gateway: &str, here: u32, total: usize) -> usize {
        let items: Vec<u32> = (0..here).collect();
        let requests = [serde_json::json!({"request_id": "r", "items": items})];
        let question = serde_json::json!({"total": total, "requests": requests});
        let question = rmp_serde::to_vec_named(&question).unwrap();
        log.want(gateway, &question).unwrap()
    }

    /// The gateway `gw` asks for these items.
    fn ask(log: &SentLog, items: &[(&str, &[u32])]) -> usize {
        let total = items.iter().map(|(_, items)| items.len()).sum();
        ask_for_part(log, items, total)
    }

    /// A message with these items, of a question for `total` items.
    fn ask_for_part(log: &SentLog, items: &[(&str, &[u32])], total: usize) -> usize {
        let requests: Vec<_> = items
            .iter()
            .map(|(request, items)| serde_json::json!({"request_id": request, "items": items}))
            .collect();
        let question = serde_json::json!({"total": total, "requests": requests});
        let question = rmp_serde::to_vec_named(&question).unwrap();
        log.want("gw", &question).unwrap()
    }

    fn payloads(copies: &Copies) -> Vec<Bytes> {
        let mut copies = copies.lock().unwrap();
        copies.drain(..).map(|(_, copy)| copy).collect()
    }

    fn record(log: &SentLog, payload: &'static str) {
        log.record("r".into(), payload.into(), payload.len());
    }

    fn count(copies: &Copies, payload: &str) -> usize {
        let copies = copies.lock().unwrap();
        copies.iter().filter(|(_, copy)| copy == payload).count()
    }

    async fn pass(duration: Duration) {
        tokio::time::sleep(duration + Duration::from_millis(1)).await;
    }

    fn reconnect(log: &SentLog) {
        log.observe(&Event::Disconnected);
        log.observe(&Event::Connected);
    }

    #[tokio::test(start_paused = true)]
    async fn results_around_a_reconnect_are_repeated_until_a_redelivery_is_due() {
        let (log, copies) = start();
        record(&log, "old");
        pass(LOSS_WINDOW).await;
        record(&log, "lost");
        let reconnected_at = Instant::now();
        reconnect(&log);
        pass(Duration::from_millis(300)).await;
        assert_eq!(count(&copies, "lost"), 1);

        record(&log, "sent since");
        pass(LOSS_WINDOW).await;
        record(&log, "later");
        pass(Duration::from_secs(60)).await;
        assert_eq!(count(&copies, "old"), 0);
        assert_eq!(count(&copies, "lost"), ROUNDS.len());
        assert_eq!(count(&copies, "sent since"), ROUNDS.len() - 1);
        assert_eq!(count(&copies, "later"), 0);
        let (last, _) = copies.lock().unwrap().last().cloned().unwrap();
        assert!(last - reconnected_at >= Duration::from_secs(30));
    }

    #[tokio::test(start_paused = true)]
    async fn further_reconnects_do_not_repeat_a_result_forever() {
        let (log, copies) = start();
        let sent_at = Instant::now();
        record(&log, "first");
        for _ in 0..10 {
            reconnect(&log);
            pass(Duration::from_secs(10)).await;
        }
        let (last, _) = copies.lock().unwrap().last().cloned().unwrap();
        assert!(last - sent_at > Duration::from_secs(30) && last - sent_at <= MAX_AGE);

        record(&log, "second");
        reconnect(&log);
        pass(Duration::from_secs(60)).await;
        assert_eq!(count(&copies, "second"), ROUNDS.len());
    }

    #[tokio::test(start_paused = true)]
    async fn the_first_connection_repeats_nothing() {
        let (log, copies) = start();
        log.observe(&Event::Connected);
        record(&log, "result");
        pass(Duration::from_secs(60)).await;
        assert!(copies.lock().unwrap().is_empty());
        assert_eq!(log.state().recent.bytes, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn copies_are_small_and_paced() {
        for size in [10, MAX_RESULT_BYTES] {
            let (log, copies) = start();
            log.record("r".into(), vec![0; MAX_RESULT_BYTES + 1].into(), 0);
            for _ in 0..2 * MAX_BYTES / size.max(MIN_COUNTED_BYTES) {
                log.record("r".into(), vec![0; size].into(), size);
            }
            let reconnected_at = Instant::now();
            reconnect(&log);
            pass(Duration::from_secs(120)).await;

            let counted = size.max(MIN_COUNTED_BYTES);
            let copies = copies.lock().unwrap();
            assert!(copies.iter().all(|(_, copy)| copy.len() == size));
            assert!(copies.len() * counted <= MAX_BYTES * ROUNDS.len());
            for second in 0..120 {
                let start = reconnected_at + Duration::from_secs(second);
                let sent = copies
                    .iter()
                    .filter(|(at, _)| (start..start + Duration::from_secs(1)).contains(at))
                    .count();
                assert!(sent * counted <= BYTES_PER_SECOND + 2 * MAX_RESULT_BYTES);
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn nothing_is_queued_while_disconnected() {
        let (log, copies) = start();
        record(&log, "first");
        reconnect(&log);
        log.observe(&Event::Disconnected);
        record(&log, "second");
        pass(Duration::from_secs(20)).await;
        assert!(copies.lock().unwrap().is_empty());

        log.observe(&Event::Connected);
        pass(Duration::from_secs(60)).await;
        assert!(count(&copies, "first") > 0);
        assert!(count(&copies, "second") > 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_second_disconnect_before_the_repeats_start_is_not_missed() {
        let (log, copies) = start();
        reconnect(&log);
        log.observe(&Event::Disconnected);
        pass(LOSS_WINDOW * 2).await;
        record(&log, "lost");
        log.observe(&Event::Connected);
        pass(Duration::from_secs(60)).await;
        assert_eq!(count(&copies, "lost"), ROUNDS.len());
    }

    #[tokio::test(start_paused = true)]
    async fn a_reconnect_at_the_end_of_the_last_round_is_not_missed() {
        let log = Arc::new(SentLog::default());
        let copies = Arc::new(Mutex::new(Vec::new()));
        let (repeating, seen) = (Arc::clone(&log), Arc::clone(&copies));
        tokio::spawn(async move {
            repeating
                .repeat(|_, payload| {
                    let (log, seen) = (Arc::clone(&repeating), Arc::clone(&seen));
                    async move {
                        let sent = {
                            let mut seen = seen.lock().unwrap();
                            seen.push(payload);
                            seen.len()
                        };
                        if sent == ROUNDS.len() {
                            // The round then ends without waiting again.
                            tokio::time::sleep(MAX_CATCH_UP / 2).await;
                            record(&log, "new");
                            reconnect(&log);
                        }
                    }
                })
                .await;
        });
        record(&log, "old");
        reconnect(&log);
        pass(Duration::from_secs(120)).await;
        let copies = copies.lock().unwrap();
        assert_eq!(
            copies.iter().filter(|copy| *copy == "new").count(),
            ROUNDS.len()
        );
        // Emptied by age, without further traffic.
        assert_eq!(log.state().repeated.bytes, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn the_age_limit_also_holds_within_a_round() {
        let (log, copies) = start();
        log.observe(&Event::Disconnected);
        let sent_at = Instant::now();
        for _ in 0..MAX_BYTES / MAX_RESULT_BYTES {
            log.record(
                "r".into(),
                vec![0; MAX_RESULT_BYTES].into(),
                MAX_RESULT_BYTES,
            );
        }
        pass(MAX_AGE - Duration::from_secs(2)).await;
        log.observe(&Event::Connected);
        pass(Duration::from_secs(60)).await;
        let copies = copies.lock().unwrap();
        assert!(!copies.is_empty());
        assert!(copies.iter().all(|(at, _)| *at - sent_at <= MAX_AGE));
    }

    #[tokio::test(start_paused = true)]
    async fn a_pause_is_not_followed_by_a_burst() {
        const COPIES: usize = 32;
        let log = Arc::new(SentLog::default());
        let sent = Arc::new(Mutex::new(Vec::new()));
        let (repeating, seen) = (Arc::clone(&log), Arc::clone(&sent));
        tokio::spawn(async move {
            repeating
                .repeat(|_, _| {
                    let seen = Arc::clone(&seen);
                    async move {
                        let first = seen.lock().unwrap().is_empty();
                        if first {
                            tokio::time::sleep(Duration::from_secs(2)).await;
                        }
                        seen.lock().unwrap().push(Instant::now());
                    }
                })
                .await;
        });
        for _ in 0..COPIES {
            log.record(
                "r".into(),
                vec![0; MAX_RESULT_BYTES].into(),
                MAX_RESULT_BYTES,
            );
        }
        reconnect(&log);
        pass(Duration::from_secs(10)).await;
        let sent = sent.lock().unwrap();
        let expected = (COPIES - 1) as f64 * MAX_RESULT_BYTES as f64 / BYTES_PER_SECOND as f64;
        let taken = sent[COPIES - 1] - sent[0];
        assert!(taken + MAX_CATCH_UP >= Duration::from_secs_f64(expected));
    }

    #[tokio::test(start_paused = true)]
    async fn a_gateway_gets_the_results_it_asks_for() {
        let (log, copies) = start();
        keep(&log, "gw.r1", 0, &["r1/0, first run"]);
        keep(&log, "gw.r1", 0, &["r1/0"]);
        keep(&log, "gw.r1", 1, &["r1/1"]);
        keep(&log, "gw.r2", 0, &["r2/0"]);
        keep(&log, "gw.r3", 0, &["r3/0"]);
        keep(&log, "other.r1", 0, &["another gateway's"]);
        pass(Duration::from_secs(20)).await;
        assert!(payloads(&copies).is_empty(), "nobody asked");

        let question: &[(&str, &[u32])] = &[("r3", &[0]), ("r1", &[0, 1, 2]), ("r4", &[0])];
        assert_eq!(ask(&log, question), 4);
        assert_eq!(ask(&log, question), 0, "they are already on their way");
        pass(Duration::from_secs(1)).await;
        // The gateway may refuse either result of an item that ran twice.
        assert_eq!(
            payloads(&copies),
            ["r1/0, first run", "r1/0", "r1/1", "r3/0"]
        );

        // The copies were lost as well.
        assert_eq!(ask(&log, &[("r1", &[1])]), 1);
        pass(Duration::from_secs(1)).await;
        assert_eq!(payloads(&copies), ["r1/1"]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_large_result_is_sent_again_with_all_its_chunks() {
        let (log, copies) = start();
        keep(&log, "gw.r1", 0, &["chunk 0", "chunk 1", "chunk 2"]);
        ask(&log, &[("r1", &[0])]);
        pass(Duration::from_secs(1)).await;
        assert_eq!(payloads(&copies), ["chunk 0", "chunk 1", "chunk 2"]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_chunks_of_a_result_are_sent_together() {
        let (log, copies) = start();
        let chunk = Bytes::from(vec![0; BYTES_PER_SECOND]);
        log.keep("_INBOX.gw.r1".into(), 0, vec![chunk; 8], 0);
        ask(&log, &[("r1", &[0])]);
        pass(Duration::from_secs(8)).await;
        let copies = copies.lock().unwrap();
        assert_eq!(copies.len(), 8);
        assert!(copies.iter().all(|(at, _)| *at == copies[0].0));
    }

    /// The gateway names a result until it has all of it.
    #[tokio::test(start_paused = true)]
    async fn a_result_on_its_way_is_not_sent_twice() {
        let (log, copies) = start();
        let chunk = Bytes::from(vec![0; BYTES_PER_SECOND]);
        log.keep("_INBOX.gw.r1".into(), 0, vec![chunk; 8], 0);
        assert_eq!(ask(&log, &[("r1", &[0])]), 1);
        for _ in 0..7 {
            pass(Duration::from_secs(1)).await;
            assert_eq!(ask(&log, &[("r1", &[0])]), 0);
        }
        pass(Duration::from_secs(20)).await;
        assert_eq!(payloads(&copies).len(), 8);
    }

    #[tokio::test(start_paused = true)]
    async fn results_are_kept_for_a_gateway_that_returns_late() {
        let (log, copies) = start();
        keep(&log, "gw.r1", 0, &["result"]);
        pass(Duration::from_secs(29)).await;
        ask(&log, &[("r1", &[0])]);
        pass(Duration::from_millis(500)).await;
        assert_eq!(payloads(&copies), ["result"]);
        // Given up without further traffic.
        pass(Duration::from_secs(1) + LOSS_WINDOW).await;
        assert_eq!(log.state().kept.bytes(), 0);
        assert_eq!(ask(&log, &[("r1", &[0])]), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn the_results_for_gateways_are_bounded() {
        let (log, copies) = start();
        for item in 0..100 {
            log.keep("_INBOX.gw.r".into(), item, vec![Bytes::new()], MIB);
        }
        assert_eq!(log.state().kept.bytes(), 64 * MIB);
        let all: Vec<u32> = (0..100).collect();
        assert_eq!(ask(&log, &[("r", &all)]), 64);
        // The marks of dropped results lead to no other result.
        for item in 100..116 {
            log.keep("_INBOX.gw.r".into(), item, vec![Bytes::new()], MIB);
        }
        assert_eq!(log.state().kept.unsent(), 16);
        pass(Duration::from_secs(1)).await;
        assert_eq!(payloads(&copies).len(), 48);
        assert_eq!(log.state().kept.unsent(), 0);

        log.keep("_INBOX.gw.large".into(), 0, vec![Bytes::new()], 8 * MIB + 1);
        assert_eq!(ask(&log, &[("large", &[0])]), 0);
        // A small result counts too, so that their number is bounded.
        for item in 0..100_000 {
            log.keep("_INBOX.gw.small".into(), item, vec![Bytes::new()], 0);
        }
        assert_eq!(log.state().kept.bytes(), 64 * MIB);
    }

    /// The gateway did not lose its connection, so it does not ask.
    #[tokio::test(start_paused = true)]
    async fn large_results_around_a_reconnect_are_sent_again_once() {
        let (log, copies) = start();
        let keep = |request: &str, payload: &'static str, size| {
            log.keep(request.into(), 0, vec![payload.into()], size);
        };
        keep("_INBOX.gw.r0", "old", MAX_RESULT_BYTES + 1);
        pass(LOSS_WINDOW).await;
        keep("_INBOX.gw.r1", "lost", MAX_RESULT_BYTES + 1);
        keep("_INBOX.gw.r2", "small", MAX_RESULT_BYTES);
        keep("_INBOX.other.r3", "also lost", 8 * MAX_RESULT_BYTES);
        pass(Duration::from_secs(3)).await;
        reconnect(&log);
        pass(Duration::from_secs(60)).await;
        let mut copies = payloads(&copies);
        copies.sort();
        assert_eq!(copies, ["also lost", "lost"]);
    }

    #[tokio::test(start_paused = true)]
    async fn what_a_gateway_asks_for_goes_first() {
        let (log, copies) = start();
        for (request, payload) in [("a", "1"), ("b", "2"), ("c", "3")] {
            let subject = format!("_INBOX.gw.{request}");
            log.keep(
                subject.into(),
                0,
                vec![payload.into()],
                MAX_RESULT_BYTES + 1,
            );
        }
        for (request, payload) in [("d", "4"), ("e", "5")] {
            keep(&log, &format!("gw.{request}"), 0, &[payload]);
        }
        reconnect(&log);
        assert_eq!(ask(&log, &[("e", &[0]), ("d", &[0]), ("b", &[0])]), 3);
        pass(Duration::from_secs(1)).await;
        assert_eq!(payloads(&copies), ["2", "4", "5", "1", "3"]);
    }

    #[tokio::test(start_paused = true)]
    async fn large_copies_leave_room_for_the_small_ones() {
        const RESULTS: usize = 200;
        let (log, copies) = start();
        let large = Bytes::from(vec![0; BYTES_PER_SECOND]);
        for item in 0..20 {
            log.keep("_INBOX.gw.r".into(), item, vec![large.clone()], large.len());
        }
        for _ in 0..RESULTS {
            record(&log, "small");
        }
        reconnect(&log);
        pass(Duration::from_millis(6500)).await;
        let rounds = ROUNDS.iter().filter(|round| round.as_secs() <= 4).count();
        assert_eq!(count(&copies, "small"), rounds * RESULTS);
    }

    #[tokio::test(start_paused = true)]
    async fn repeats_beside_a_large_copy_that_started_alone_get_half() {
        const SECONDS: usize = 8;
        let (log, copies) = start();
        let large = Bytes::from(vec![0; SECONDS * BYTES_PER_SECOND]);
        log.keep("_INBOX.gw.r".into(), 0, vec![large.clone()], large.len());
        ask(&log, &[("r", &[0])]);
        tokio::task::yield_now().await;
        let small = Bytes::from(vec![0; MAX_RESULT_BYTES]);
        for _ in 0..MAX_BYTES / MAX_RESULT_BYTES {
            log.record("r".into(), small.clone(), small.len());
        }
        reconnect(&log);
        pass(Duration::from_secs(SECONDS as u64)).await;
        let copies = copies.lock().unwrap();
        let repeated = copies.iter().filter(|(_, copy)| *copy == small).count();
        let half = SECONDS * BYTES_PER_SECOND / 2;
        assert!(repeated * MAX_RESULT_BYTES <= half + MAX_RESULT_BYTES);
    }

    #[tokio::test(start_paused = true)]
    async fn all_copies_share_one_pace() {
        const RESULTS: u32 = 64;
        let (log, copies) = start();
        let payload = Bytes::from(vec![0; MAX_RESULT_BYTES]);
        for item in 0..RESULTS {
            log.record("_INBOX.gw.r".into(), payload.clone(), payload.len());
            log.keep(
                "_INBOX.gw.r".into(),
                item,
                vec![payload.clone()],
                payload.len(),
            );
        }
        let started = Instant::now();
        reconnect(&log);
        ask(&log, &[("r", &(0..RESULTS).collect::<Vec<_>>())]);
        pass(Duration::from_secs(120)).await;
        let copies = copies.lock().unwrap();
        assert_eq!(copies.len(), RESULTS as usize * (1 + ROUNDS.len()));
        for second in 0..120 {
            let start = started + Duration::from_secs(second);
            let sent = copies
                .iter()
                .filter(|(at, _)| (start..start + Duration::from_secs(1)).contains(at))
                .count();
            assert!(sent * MAX_RESULT_BYTES <= BYTES_PER_SECOND + 3 * MAX_RESULT_BYTES);
        }
    }

    /// The question reaches every sidecar at the same time. Large first copies
    /// from all of them at once could overload the gateway's connection.
    #[tokio::test(start_paused = true)]
    async fn many_sidecars_do_not_answer_at_the_same_moment() {
        const SIDECARS: usize = 100;
        let payload = Bytes::from(vec![0; BYTES_PER_SECOND]);
        let sidecars: Vec<_> = (0..SIDECARS).map(|_| start()).collect();
        let asked_at = Instant::now();
        for (log, _) in &sidecars {
            log.keep(
                "_INBOX.gw.r".into(),
                0,
                vec![payload.clone()],
                payload.len(),
            );
            ask(log, &[("r", &[0])]);
        }
        pass(Duration::from_secs(1)).await;
        let sent: Vec<_> = sidecars
            .iter()
            .flat_map(|(_, copies)| copies.lock().unwrap().clone())
            .map(|(at, _)| at - asked_at)
            .collect();
        assert_eq!(sent.len(), SIDECARS);
        for tenth in 0..10 {
            let start = Duration::from_millis(100) * tenth;
            let window = start..start + Duration::from_millis(100);
            let together = sent.iter().filter(|&at| window.contains(at)).count();
            assert!(together < SIDECARS / 3, "{together} in {window:?}");
        }
    }

    /// How long the answer takes if this sidecar has results of `size` bytes for
    /// these items, and the gateway names the items `0..named` in messages of at
    /// most `per_message`.
    async fn time_to_answer(items: &[u32], size: usize, named: u32, per_message: usize) -> f64 {
        let (log, copies) = start();
        for item in items {
            let payload = Bytes::from(vec![0; size]);
            log.keep("_INBOX.gw.r".into(), *item, vec![payload], size);
        }
        let asked_at = Instant::now();
        let mut sending_until = None;
        // The later questions do not slow it down.
        for after in [0, 1, 3, 7, 15] {
            tokio::time::sleep_until(asked_at + Duration::from_secs(after)).await;
            sending_until = sending_until.max(log.state().kept.sending_until());
            let arrived = &items[..copies.lock().unwrap().len()];
            let missing: Vec<u32> = (0..named).filter(|item| !arrived.contains(item)).collect();
            for part in missing.chunks(per_message) {
                ask_for_part(&log, &[("r", part)], missing.len());
            }
        }
        pass(Duration::from_secs(60)).await;
        // Each copy goes out within its own part of the time.
        assert_eq!(copies.lock().unwrap().len(), items.len());
        let sending_until = sending_until.max(log.state().kept.sending_until());
        (sending_until.unwrap() - asked_at).as_secs_f64()
    }

    /// Together they would close the connection of a busy gateway again.
    #[tokio::test(start_paused = true)]
    async fn all_sidecars_together_answer_at_one_rate() {
        // With 32 sidecars or fewer, each may use its full rate.
        let taken = time_to_answer(&[0, 1, 2, 3], MIB, 4 * 32, 2048).await;
        assert!((3.9..=4.0).contains(&taken), "{taken}");
        // 128 sidecars have 4 results each.
        let taken = time_to_answer(&[0, 1, 2, 3], MIB, 4 * 128, 2048).await;
        assert!((15.9..=16.1).contains(&taken), "{taken}");
        // Both results of an item that ran twice are sent, at the rate of one item.
        let ran_twice = [0, 0, 1, 1, 2, 2, 3, 3];
        let taken = time_to_answer(&ran_twice, MIB / 2, 4 * 128, 2048).await;
        assert!((15.9..=16.1).contains(&taken), "{taken}");
    }

    /// It does not matter in which messages the items of this sidecar are.
    #[tokio::test(start_paused = true)]
    async fn a_question_in_several_messages_gets_one_answer() {
        for items in [[0, 1, 2, 3], [0, 128, 256, 384]] {
            let taken = time_to_answer(&items, MIB, 4 * 128, 128).await;
            assert!((15.9..=16.1).contains(&taken), "{items:?}: {taken}");
        }
        let taken = time_to_answer(&[0, 2048, 4096, 6144], MIB, 100_000, 2048).await;
        assert!((19.9..=20.1).contains(&taken), "{taken}");
    }

    /// Results are kept for 30 s only. If the gateways were answered one after the
    /// other, the results of the later ones would be too old.
    #[tokio::test(start_paused = true)]
    async fn a_slow_answer_does_not_hold_up_another_gateway() {
        const RESULTS: u32 = 20;
        const SIZE: usize = 100 * 1024;
        let (log, copies) = start();
        for (gateway, payload) in [("a", 1), ("b", 2)] {
            for item in 0..RESULTS {
                let subject = format!("_INBOX.{gateway}.r");
                let payload = Bytes::from(vec![payload; SIZE]);
                log.keep(subject.into(), item, vec![payload], SIZE);
            }
        }
        pass(Duration::from_secs(5)).await;
        // Most of what the gateways miss is not here, so both answers take 20 s.
        assert_eq!(ask_as(&log, "a", RESULTS, 100_000), 20);
        assert_eq!(ask_as(&log, "b", RESULTS, 100_000), 20);
        // The connection of the third one was not lost, but this sidecar's was.
        let large = Bytes::from(vec![3; BYTES_PER_SECOND]);
        log.keep("_INBOX.c.r".into(), 0, vec![large.clone()], large.len());
        reconnect(&log);
        let count = |payload| {
            let copies = copies.lock().unwrap();
            copies.iter().filter(|(_, copy)| copy[0] == payload).count()
        };
        pass(Duration::from_secs(3)).await;
        assert_eq!(count(3), 1);
        pass(Duration::from_secs(7)).await;
        assert!((8..=12).contains(&count(1)), "{}", count(1));
        assert!((8..=12).contains(&count(2)), "{}", count(2));
        pass(Duration::from_secs(12)).await;
        assert_eq!([count(1), count(2), count(3)], [20, 20, 1]);
        assert_eq!(log.state().kept.unsent(), 0);
    }

    /// The first copy has 8 s, but its result is dropped before the moment comes.
    #[tokio::test(start_paused = true)]
    async fn a_dropped_result_does_not_hold_up_the_next_one() {
        const SIDECARS: usize = 100;
        let large = Bytes::from(vec![0; 8 * MIB]);
        let sidecars: Vec<_> = (0..SIDECARS).map(|_| start()).collect();
        for (log, _) in &sidecars {
            log.keep("_INBOX.gw.r".into(), 0, vec![large.clone()], large.len());
            keep(log, "gw.r", 1, &["next"]);
            assert_eq!(ask_as(log, "gw", 2, 2), 2);
        }
        tokio::task::yield_now().await;
        for (log, _) in &sidecars {
            for item in 2..9 {
                log.keep("_INBOX.gw.r".into(), item, vec!["new".into()], 8 * MIB);
            }
        }
        // The moments are spread over the 8 s.
        pass(Duration::from_secs(6)).await;
        let sent = sidecars
            .iter()
            .filter(|(_, copies)| count(copies, "next") == 1);
        let sent = sent.count();
        assert!(sent >= SIDECARS / 2, "{sent}");
    }

    #[tokio::test(start_paused = true)]
    async fn dropped_results_are_told_once_a_second_at_most() {
        let mut unsent = Unsent::default();
        assert_eq!((unsent.add(0), unsent.due_at()), (None, None));
        assert_eq!((unsent.add(3), unsent.due_at()), (Some(3), None));
        let due_at = Instant::now() + WARNING_INTERVAL;
        assert_eq!((unsent.add(2), unsent.due_at()), (None, Some(due_at)));
        assert_eq!((unsent.add(4), unsent.due_at()), (None, Some(due_at)));
        tokio::time::advance(WARNING_INTERVAL).await;
        assert_eq!((unsent.add(0), unsent.due_at()), (Some(6), None));
    }

    #[tokio::test(start_paused = true)]
    async fn what_nobody_asked_for_has_no_share() {
        let (log, copies) = start();
        keep(&log, "gw.r", 0, &["small"]);
        let large = Bytes::from(vec![0; MIB]);
        for item in 1..=4 {
            log.keep("_INBOX.gw.r".into(), item, vec![large.clone()], MIB);
        }
        reconnect(&log);
        // 335 bytes per second, so about 3 s for the small one.
        assert_eq!(ask_as(&log, "gw", 1, 100_000), 1);
        pass(Duration::from_secs(9)).await;
        assert_eq!(copies.lock().unwrap().len(), 5);
    }

    #[tokio::test(start_paused = true)]
    async fn all_gateways_together_get_one_rate() {
        let (log, copies) = start();
        let payload = Bytes::from(vec![0; MIB]);
        for gateway in ["a", "b"] {
            for item in 0..8 {
                let subject = format!("_INBOX.{gateway}.r");
                log.keep(subject.into(), item, vec![payload.clone()], MIB);
            }
            ask_as(&log, gateway, 8, 8);
        }
        for second in 1..=16 {
            pass(Duration::from_secs(1)).await;
            let sent = copies.lock().unwrap().len();
            assert!(
                (second - 1..=second + 1).contains(&sent),
                "{second}: {sent}"
            );
        }
        assert_eq!(copies.lock().unwrap().len(), 16);
    }

    /// The gateway cannot know which items nobody has finished.
    #[tokio::test(start_paused = true)]
    async fn unfinished_items_do_not_hold_up_an_answer() {
        let taken = time_to_answer(&[0, 1, 2, 3], MIB, 100_000, 2048).await;
        assert!((19.9..=20.1).contains(&taken), "{taken}");
        let taken = time_to_answer(&[0], 8 * MIB, 100_000, 2048).await;
        assert!((7.9..=8.1).contains(&taken), "{taken}");
    }

    #[tokio::test(start_paused = true)]
    async fn an_answer_waits_while_disconnected() {
        let (log, copies) = start();
        let large = Bytes::from(vec![0; BYTES_PER_SECOND]);
        for item in 0..4 {
            log.keep("_INBOX.gw.r".into(), item, vec![large.clone()], large.len());
        }
        // The reconnect alone does not send them again.
        pass(LOSS_WINDOW).await;
        ask(&log, &[("r", &[0, 1, 2, 3])]);
        pass(Duration::from_secs(1)).await;
        log.observe(&Event::Disconnected);
        let sent = copies.lock().unwrap().len();
        assert!((1..=2).contains(&sent));
        pass(Duration::from_secs(10)).await;
        assert_eq!(copies.lock().unwrap().len(), sent);
        // The gateway kept its connection, so it does not ask again.
        log.observe(&Event::Connected);
        pass(Duration::from_secs(10)).await;
        assert_eq!(copies.lock().unwrap().len(), 4);
    }

    /// Keeps a large result and returns while its copy is being paced.
    async fn send_one_large_copy(log: &SentLog, copies: &Copies, age: Duration) {
        let large = Bytes::from(vec![0; 2 * BYTES_PER_SECOND]);
        log.keep("_INBOX.gw.r".into(), 0, vec![large.clone()], large.len());
        pass(age).await;
        assert_eq!(ask(log, &[("r", &[0])]), 1);
        while copies.lock().unwrap().is_empty() {
            pass(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_large_copy_is_repeated_when_the_connection_is_lost_right_after_it() {
        let (log, copies) = start();
        send_one_large_copy(&log, &copies, Duration::ZERO).await;
        reconnect(&log);
        pass(Duration::from_secs(20)).await;
        assert_eq!(copies.lock().unwrap().len(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn a_gateway_can_ask_again_when_the_connection_was_lost_right_after_a_copy() {
        let (log, copies) = start();
        // The reconnect alone does not send it again.
        send_one_large_copy(&log, &copies, LOSS_WINDOW).await;
        reconnect(&log);
        assert_eq!(ask(&log, &[("r", &[0])]), 1);
        pass(Duration::from_secs(20)).await;
        assert_eq!(copies.lock().unwrap().len(), 2);
    }

    /// The three copies take 15 s, and the results are too old at 30 s.
    #[tokio::test(start_paused = true)]
    async fn copies_that_could_not_be_sent_do_not_delay_the_next_ones() {
        const SIZE: usize = 5 * MIB;
        let (log, copies) = start();
        let gateways = ["a", "b", "c"];
        for gateway in gateways {
            let subject = format!("_INBOX.{gateway}.r");
            log.keep(subject.into(), 0, vec![vec![0; SIZE].into()], SIZE);
        }
        pass(Duration::from_secs(6)).await;
        for gateway in gateways {
            assert_eq!(ask_as(&log, gateway, 1, 1), 1);
        }
        tokio::task::yield_now().await;
        log.observe(&Event::Disconnected);
        pass(Duration::from_secs(6)).await;
        log.observe(&Event::Connected);
        pass(Duration::from_secs(16)).await;
        assert_eq!(copies.lock().unwrap().len(), gateways.len());
    }

    #[tokio::test(start_paused = true)]
    async fn a_copy_that_waits_for_its_turn_is_not_doubled_by_a_reconnect() {
        let (log, copies) = start();
        let large = Bytes::from(vec![0; BYTES_PER_SECOND]);
        for item in 0..2 {
            log.keep("_INBOX.gw.r".into(), item, vec![large.clone()], large.len());
        }
        reconnect(&log);
        tokio::task::yield_now().await;
        // Rarely, the first one has gone out at once.
        let lost = copies.lock().unwrap().len();
        reconnect(&log);
        pass(Duration::from_secs(20)).await;
        assert_eq!(copies.lock().unwrap().len(), 2 + lost);
    }

    #[test]
    fn a_bad_question_is_refused_with_a_fixed_label() {
        let log = SentLog::default();
        assert_eq!(log.want("gw", b"\xc1"), Err("undecodable"));
        let question = serde_json::json!({"total": "sender's text", "requests": []});
        let question = rmp_serde::to_vec_named(&question).unwrap();
        assert_eq!(log.want("gw", &question), Err("undecodable"));
        let question = vec![0; MAX_QUESTION_BYTES + 1];
        assert_eq!(log.want("gw", &question), Err("too_large"));
    }

    #[tokio::test]
    async fn the_log_is_bounded() {
        let log = SentLog::default();
        for _ in 0..10 {
            log.record("r".into(), Bytes::new(), MAX_BYTES / 4);
        }
        assert_eq!(log.state().recent.sent.len(), 4);
        log.record("r".into(), Bytes::new(), MAX_BYTES + 1);
        assert_eq!(log.state().recent.bytes, 0);
    }
}
