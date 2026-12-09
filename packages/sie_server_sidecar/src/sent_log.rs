//! Sends recent results again after the sidecar's NATS connection was replaced.
//!
//! Core NATS does not confirm a publish. When a server vanishes without closing
//! the connection, everything written before the client notices is lost. A
//! gateway that used the same server may reconnect later than the sidecar, and
//! nothing tells the sidecar when: for over a minute the other servers accept
//! messages for the subscription that the vanished server held. So the results
//! are repeated. A copy is harmless: the gateway keeps the first result of an
//! item.
//!
//! The lost ACKs are never sent again. Without a confirmation that the gateway
//! has the result, the redelivery after `ack_wait` must stay possible.

use std::collections::VecDeque;
use std::future::Future;
use std::sync::Mutex;
use std::time::Duration;

use async_nats::{Event, Subject};
use bytes::Bytes;
use tokio::sync::Notify;
use tokio::time::Instant;

use crate::nats_consumer::PING_INTERVAL;

/// A message can be lost if it was sent this long before the disconnect: the
/// client notices after three PING intervals, and the server may have stopped
/// reading shortly before its last answer.
const LOSS_WINDOW: Duration = Duration::from_secs(PING_INTERVAL.as_secs() * 3 + 1);
/// When the results are sent again, counted from the reconnect. The rounds up
/// to [`LOSS_WINDOW`] include the results sent since the reconnect, whose ACKs
/// were sent too. The last round is not earlier than a redelivery would be.
const ROUNDS: [Duration; 8] = [
    Duration::ZERO,
    Duration::from_millis(500),
    Duration::from_secs(1),
    Duration::from_secs(2),
    LOSS_WINDOW,
    Duration::from_secs(8),
    Duration::from_secs(16),
    Duration::from_secs(30),
];
/// Bound on the memory of the results in the log, and of those being repeated.
/// The oldest go first.
const MAX_BYTES: usize = 32 * 1024 * 1024;

struct Sent {
    at: Instant,
    subject: Subject,
    payload: Bytes,
    allocated: usize,
}

#[derive(Default)]
struct Results {
    sent: VecDeque<Sent>,
    bytes: usize,
}

impl Results {
    fn push(&mut self, sent: Sent) {
        self.bytes += sent.allocated;
        self.sent.push_back(sent);
        self.drop_oldest_while(|bytes, _| bytes > MAX_BYTES);
    }

    fn drop_oldest_while(&mut self, unwanted: impl Fn(usize, &Sent) -> bool) {
        while let Some(oldest) = self.sent.pop_front_if(|sent| unwanted(self.bytes, sent)) {
            self.bytes -= oldest.allocated;
        }
    }
}

#[derive(Default)]
struct State {
    results: Results,
    disconnected_at: Option<Instant>,
}

impl State {
    fn prune(&mut self) {
        let end = self.disconnected_at.unwrap_or_else(Instant::now);
        self.results
            .drop_oldest_while(|_, sent| end.saturating_duration_since(sent.at) > LOSS_WINDOW);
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
        let mut state = self.state();
        state.results.push(Sent {
            at: Instant::now(),
            subject,
            payload,
            allocated,
        });
        state.prune();
    }

    pub(crate) fn observe(&self, event: &Event) {
        match event {
            Event::Disconnected => {
                self.state()
                    .disconnected_at
                    .get_or_insert_with(Instant::now);
            }
            Event::Connected => self.reconnected.notify_one(),
            _ => {}
        }
    }

    /// Wait until the connection has been replaced.
    async fn replaced(&self) {
        loop {
            let reconnected = tokio::time::timeout(LOSS_WINDOW, self.reconnected.notified()).await;
            let mut state = self.state();
            state.prune();
            if reconnected.is_ok() && state.disconnected_at.take().is_some() {
                return;
            }
        }
    }

    fn take_into(&self, repeated: &mut Results) {
        let taken = std::mem::take(&mut self.state().results);
        for sent in taken.sent {
            repeated.push(sent);
        }
    }

    /// After each reconnect, pass the results that a gateway may have missed to
    /// `send`, once per round.
    pub(crate) async fn repeat<F: Future<Output = ()>>(
        &self,
        mut send: impl FnMut(Vec<(Subject, Bytes)>) -> F,
    ) {
        loop {
            self.replaced().await;
            let mut repeated = Results::default();
            let mut reconnected_at = Instant::now();
            let mut rounds = ROUNDS.iter();
            while let Some(round) = rounds.next() {
                tokio::select! {
                    biased;
                    () = self.replaced() => {
                        reconnected_at = Instant::now();
                        rounds = ROUNDS.iter();
                        continue;
                    }
                    () = tokio::time::sleep_until(reconnected_at + *round) => {}
                }
                if *round <= LOSS_WINDOW {
                    self.take_into(&mut repeated);
                }
                let copies = repeated
                    .sent
                    .iter()
                    .map(|sent| (sent.subject.clone(), sent.payload.clone()))
                    .collect();
                send(copies).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    type Rounds = Arc<Mutex<Vec<Vec<Bytes>>>>;

    fn start() -> (Arc<SentLog>, Rounds) {
        let (log, rounds) = (Arc::new(SentLog::default()), Rounds::default());
        let (repeating, seen) = (Arc::clone(&log), Arc::clone(&rounds));
        tokio::spawn(async move {
            repeating
                .repeat(|copies| {
                    let payloads = copies.into_iter().map(|(_, payload)| payload).collect();
                    seen.lock().unwrap().push(payloads);
                    async {}
                })
                .await;
        });
        (log, rounds)
    }

    fn record(log: &SentLog, payload: &'static str) {
        log.record("r".into(), payload.into(), payload.len());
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
        let (log, rounds) = start();
        record(&log, "old");
        pass(LOSS_WINDOW).await;
        record(&log, "lost");
        reconnect(&log);
        pass(Duration::ZERO).await;
        assert_eq!(*rounds.lock().unwrap(), [["lost"]]);

        record(&log, "sent since");
        pass(LOSS_WINDOW).await;
        record(&log, "later");
        pass(Duration::from_secs(60)).await;
        let rounds = rounds.lock().unwrap();
        assert_eq!(rounds.len(), ROUNDS.len());
        assert!(rounds[1..]
            .iter()
            .all(|round| round == &["lost", "sent since"]));
    }

    #[tokio::test(start_paused = true)]
    async fn a_second_reconnect_starts_the_rounds_again() {
        let (log, rounds) = start();
        record(&log, "first");
        reconnect(&log);
        pass(Duration::from_secs(10)).await;
        record(&log, "second");
        reconnect(&log);
        rounds.lock().unwrap().clear();
        pass(Duration::from_secs(60)).await;
        let rounds = rounds.lock().unwrap();
        assert_eq!(rounds.len(), ROUNDS.len());
        assert!(rounds.iter().all(|round| round == &["first", "second"]));
    }

    #[tokio::test(start_paused = true)]
    async fn the_first_connection_repeats_nothing() {
        let (log, rounds) = start();
        log.observe(&Event::Connected);
        record(&log, "result");
        pass(Duration::from_secs(60)).await;
        assert!(rounds.lock().unwrap().is_empty());
        assert_eq!(log.state().results.bytes, 0);
    }

    #[tokio::test]
    async fn the_log_is_bounded() {
        let log = SentLog::default();
        for _ in 0..10 {
            log.record("r".into(), Bytes::new(), MAX_BYTES / 4);
        }
        assert_eq!(log.state().results.sent.len(), 4);
        log.record("r".into(), Bytes::new(), MAX_BYTES + 1);
        assert_eq!(log.state().results.bytes, 0);
    }
}
