//! The results published lately, for gateways that missed them.
//!
//! Results sent to a gateway while its NATS connection is down are gone, and
//! this sidecar cannot see it. After its reconnect the gateway names the items
//! it still waits for on `results_wanted.{router_id}`.

use std::collections::{HashSet, VecDeque};
use std::time::Duration;

use async_nats::Subject;
use bytes::Bytes;
use serde::Deserialize;
use tokio::time::Instant;

/// The gateway asks for the last time 15 s after its reconnect.
const MAX_AGE: Duration = Duration::from_secs(30);
/// Bound on the memory that the results keep in use. The oldest go first. At
/// 5 MB of results per second this covers 13 s: until a gateway has replaced its
/// connection, and until what it asks for is sent.
const MAX_BYTES: usize = 64 * 1024 * 1024;
/// A larger result would push out most of the others and take longer to send
/// again than a request can usually wait.
pub(crate) const MAX_RESULT_BYTES: usize = 8 * 1024 * 1024;
/// Smaller results count as this much, which also bounds their number.
const MIN_COUNTED_BYTES: usize = 1024;

/// The payload of `results_wanted.{router_id}`.
#[derive(Deserialize)]
pub(crate) struct ResultsWanted<'a> {
    #[serde(borrow)]
    requests: Vec<RequestItems<'a>>,
}

#[derive(Deserialize)]
struct RequestItems<'a> {
    request_id: &'a str,
    items: Vec<u32>,
}

/// One result as it was published: a single message, or all chunks of a large
/// result.
struct Kept {
    at: Instant,
    subject: Subject,
    item_index: u32,
    messages: Vec<Bytes>,
    counted: usize,
    wanted: bool,
}

#[derive(Default)]
pub(crate) struct KeptResults {
    kept: VecDeque<Kept>,
    bytes: usize,
    /// The number of results dropped so far, which is the position of the first
    /// one in `kept`.
    dropped: usize,
    /// Positions of the results to send again.
    wanted: VecDeque<usize>,
}

impl KeptResults {
    /// `allocated` is the memory that `messages` keep in use.
    pub(crate) fn push(
        &mut self,
        subject: Subject,
        item_index: u32,
        messages: Vec<Bytes>,
        allocated: usize,
    ) {
        if allocated > MAX_RESULT_BYTES {
            return;
        }
        let counted = allocated.max(MIN_COUNTED_BYTES);
        self.bytes += counted;
        self.kept.push_back(Kept {
            at: Instant::now(),
            subject,
            item_index,
            messages,
            counted,
            wanted: false,
        });
        self.prune();
    }

    pub(crate) fn prune(&mut self) {
        while let Some(oldest) = self
            .kept
            .pop_front_if(|kept| self.bytes > MAX_BYTES || kept.at.elapsed() > MAX_AGE)
        {
            self.bytes -= oldest.counted;
            self.dropped += 1;
        }
    }

    /// Mark the results that the gateway `router_id` names. Returns how many
    /// more are to be sent now.
    pub(crate) fn want(&mut self, router_id: &str, question: &ResultsWanted<'_>) -> usize {
        self.prune();
        let inbox = format!("_INBOX.{router_id}.");
        let mut missing: HashSet<(&str, u32)> = question
            .requests
            .iter()
            .flat_map(|request| request.items.iter().map(|&item| (request.request_id, item)))
            .collect();
        let already_wanted = self.wanted.len();
        // An item that ran twice has two results. One is enough. In front of the
        // copies that nobody asked for, and the oldest first, which is the
        // closest to its timeout.
        for (index, kept) in self.kept.iter_mut().enumerate().rev() {
            if missing.is_empty() {
                break;
            }
            let Some(request_id) = kept.subject.strip_prefix(inbox.as_str()) else {
                continue;
            };
            if missing.remove(&(request_id, kept.item_index)) && !kept.wanted {
                kept.wanted = true;
                self.wanted.push_front(self.dropped + index);
            }
        }
        self.wanted.len() - already_wanted
    }

    /// Mark the results over `size` bytes published after `since`, or up to
    /// `margin` before it.
    pub(crate) fn want_larger_than(&mut self, size: usize, since: Instant, margin: Duration) {
        for (index, kept) in self.kept.iter_mut().enumerate() {
            let is_recent = since.saturating_duration_since(kept.at) <= margin;
            if is_recent && kept.counted > size && !kept.wanted {
                kept.wanted = true;
                self.wanted.push_back(self.dropped + index);
            }
        }
    }

    /// The next result to send again.
    pub(crate) fn next_wanted(&mut self) -> Option<(Subject, Vec<Bytes>)> {
        self.prune();
        while let Some(position) = self.wanted.pop_front() {
            let index = position.checked_sub(self.dropped);
            if let Some(kept) = index.and_then(|index| self.kept.get_mut(index)) {
                kept.wanted = false;
                return Some((kept.subject.clone(), kept.messages.clone()));
            }
        }
        None
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}
