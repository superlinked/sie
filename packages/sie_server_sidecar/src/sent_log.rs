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
use tracing::info;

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
/// Larger results are not repeated.
const MAX_RESULT_BYTES: usize = 64 * 1024;
/// Bound on the results in the log, and on those being repeated. The oldest go
/// first.
const MAX_BYTES: usize = 4 * 1024 * 1024;
const BYTES_PER_SECOND: usize = 1024 * 1024;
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
    disconnected_at: Option<Instant>,
    reconnected_at: Option<Instant>,
}

impl State {
    fn prune(&mut self) {
        let now = Instant::now();
        self.recent
            .drop_older_than(LOSS_WINDOW, self.disconnected_at.unwrap_or(now));
        self.repeated.drop_older_than(MAX_AGE, now);
    }
}

#[derive(Default)]
pub struct SentLog {
    state: Mutex<State>,
    reconnected: Notify,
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

    pub(crate) fn observe(&self, event: &Event) {
        let mut state = self.state();
        match event {
            Event::Disconnected => {
                state.disconnected_at.get_or_insert_with(Instant::now);
            }
            Event::Connected if state.disconnected_at.is_some() => {
                state.prune();
                state.disconnected_at = None;
                state.reconnected_at = Some(Instant::now());
                // Keep the recent results: send_rounds() reads state.repeated and clears it when it finishes.
                // Moving them out here lets a reconnect at the end of the last round erase the results the
                // connected event just added, so that round's copies are lost (#1194 follow-up).
                for sent in state.recent.sent.drain(..) {
                    state.repeated.push(sent);
                }
                state.recent.bytes = 0;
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
            let mut due = Instant::now();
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
                due = due.max(Instant::now() - MAX_CATCH_UP)
                    + Duration::from_secs_f64(counted as f64 / BYTES_PER_SECOND as f64);
                tokio::time::sleep_until(due).await;
            }
        }
    }
}

/// From 0 to 1, different for each call and process.
fn random_fraction() -> f64 {
    RandomState::new().hash_one(()) as f64 / u64::MAX as f64
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    type Copies = Arc<Mutex<Vec<(Instant, Bytes)>>>;

    fn start() -> (Arc<SentLog>, Copies) {
        let (log, copies) = (Arc::new(SentLog::default()), Copies::default());
        let (repeating, seen) = (Arc::clone(&log), Arc::clone(&copies));
        tokio::spawn(async move {
            repeating
                .repeat(|_, payload| {
                    seen.lock().unwrap().push((Instant::now(), payload));
                    async {}
                })
                .await;
        });
        (log, copies)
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
