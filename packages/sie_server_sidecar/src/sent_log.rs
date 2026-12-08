//! Keeps recently sent results and their ACKs until a lost NATS server would
//! have been noticed.
//!
//! Core NATS does not confirm a publish. When a server vanishes without closing
//! the connection, everything written before the client notices is lost. After
//! a reconnect the sidecar sends those messages again. A copy is harmless: the
//! gateway keeps the first result of an item, and JetStream ignores an ACK for
//! a settled message.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use async_nats::{Event, Subject};
use bytes::Bytes;
use tokio::sync::Notify;

use crate::nats_consumer::PING_INTERVAL;

/// A message can be lost if it was sent this long before the disconnect: the
/// client notices after three PING intervals, and the server may have stopped
/// reading shortly before its last answer.
const LOSS_WINDOW: Duration = Duration::from_secs(PING_INTERVAL.as_secs() * 3 + 1);
/// Bound on the payloads kept. The oldest go first.
const MAX_BYTES: usize = 64 * 1024 * 1024;

struct Sent {
    at: Instant,
    subject: Subject,
    payload: Bytes,
}

#[derive(Default)]
struct State {
    sent: VecDeque<Sent>,
    bytes: usize,
    disconnected_at: Option<Instant>,
}

impl State {
    fn prune(&mut self, now: Instant) {
        let end = self.disconnected_at.unwrap_or(now);
        while self.sent.front().is_some_and(|oldest| {
            self.bytes > MAX_BYTES || end.saturating_duration_since(oldest.at) > LOSS_WINDOW
        }) {
            if let Some(oldest) = self.sent.pop_front() {
                self.bytes -= oldest.payload.len();
            }
        }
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

    /// Call before the publish, so that no message is missing from the log.
    pub(crate) fn record(&self, subject: Subject, payload: Bytes) {
        let now = Instant::now();
        let mut state = self.state();
        state.bytes += payload.len();
        state.sent.push_back(Sent {
            at: now,
            subject,
            payload,
        });
        state.prune(now);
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

    /// Wait for a reconnect and take the messages that the old connection may
    /// have lost. Those sent after the disconnect are still queued in the client.
    pub(crate) async fn lost(&self) -> Vec<(Subject, Bytes)> {
        loop {
            let reconnected = tokio::time::timeout(LOSS_WINDOW, self.reconnected.notified()).await;
            let mut state = self.state();
            state.prune(Instant::now());
            if reconnected.is_err() {
                continue;
            }
            let Some(disconnected_at) = state.disconnected_at.take() else {
                continue;
            };
            let end = state
                .sent
                .partition_point(|sent| sent.at <= disconnected_at);
            let lost: Vec<_> = state.sent.drain(..end).collect();
            state.bytes -= lost.iter().map(|sent| sent.payload.len()).sum::<usize>();
            return lost
                .into_iter()
                .map(|sent| (sent.subject, sent.payload))
                .collect();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn payloads(lost: Vec<(Subject, Bytes)>) -> Vec<Bytes> {
        lost.into_iter().map(|(_, payload)| payload).collect()
    }

    #[tokio::test]
    async fn only_what_the_old_connection_may_have_lost_is_sent_again() {
        let log = SentLog::default();
        log.record("r".into(), "old".into());
        log.state().sent[0].at -= LOSS_WINDOW + Duration::from_secs(1);
        log.record("r".into(), "lost".into());
        log.observe(&Event::Disconnected);
        tokio::time::sleep(Duration::from_millis(2)).await;
        log.record("r".into(), "queued in the client".into());
        log.observe(&Event::Connected);
        assert_eq!(payloads(log.lost().await), ["lost"]);

        log.observe(&Event::Disconnected);
        log.observe(&Event::Connected);
        assert_eq!(payloads(log.lost().await), ["queued in the client"]);
        assert_eq!(log.state().bytes, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn the_first_connection_sends_nothing_again() {
        let log = SentLog::default();
        log.observe(&Event::Connected);
        log.record("r".into(), "result".into());
        assert!(tokio::time::timeout(LOSS_WINDOW / 2, log.lost())
            .await
            .is_err());
    }

    #[test]
    fn the_log_is_bounded() {
        let log = SentLog::default();
        let payload = Bytes::from(vec![0; MAX_BYTES / 4]);
        for _ in 0..10 {
            log.record("r".into(), payload.clone());
        }
        assert_eq!(log.state().sent.len(), 4);
        log.record("r".into(), vec![0; MAX_BYTES + 1].into());
        assert_eq!(log.state().bytes, 0);
    }
}
