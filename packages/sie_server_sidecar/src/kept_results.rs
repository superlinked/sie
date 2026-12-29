//! The results published lately, for gateways that missed them.
//!
//! Results sent to a gateway while its NATS connection is down are gone, and
//! this sidecar cannot see it. After its reconnect the gateway names the items
//! it still waits for on `results_wanted.{router_id}`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Duration;

use async_nats::Subject;
use bytes::Bytes;
use serde::Deserialize;
use tokio::time::Instant;

/// The gateway asks for the last time 15 s after its reconnect.
const MAX_AGE: Duration = Duration::from_secs(30);
/// Bound on the memory that the results keep in use. The oldest go first, also
/// when they are still to be sent again. At 5 MB of results per second this
/// covers 13 s.
const MAX_BYTES: usize = 64 * 1024 * 1024;
/// A larger result would push out most of the others and take longer to send
/// again than a request can usually wait.
pub(crate) const MAX_RESULT_BYTES: usize = 8 * 1024 * 1024;
/// Shared by the sidecars that answer a gateway, by the number of missing items
/// that each has. If the answers and the gateway's other results are more than
/// its connection can take, the server closes it again.
const ANSWERS_PER_SECOND: usize = 32 * 1024 * 1024;
/// A sidecar's answer goes faster than its share if it would take longer. The
/// gateway also names items that nobody has finished, so a share can be too small.
const MAX_ANSWER_SECS: usize = 20;
/// The share does not slow down a single copy to more than this.
const MAX_COPY_SECS: usize = 8;
/// Smaller results count as this much, which also bounds their number.
const MIN_COUNTED_BYTES: usize = 1024;

/// The payload of `results_wanted.{router_id}`.
#[derive(Deserialize)]
pub(crate) struct ResultsWanted<'a> {
    /// The number of missing items. A question can come in several messages.
    #[serde(default)]
    pub(crate) total: usize,
    #[serde(borrow)]
    requests: Vec<RequestItems<'a>>,
}

#[derive(Deserialize)]
struct RequestItems<'a> {
    request_id: &'a str,
    items: Vec<u32>,
}

impl<'a> ResultsWanted<'a> {
    /// The items by request id.
    pub(crate) fn items(&self) -> HashMap<&'a str, HashSet<u32>> {
        let mut items: HashMap<_, HashSet<_>> = HashMap::new();
        for request in &self.requests {
            let of_request = items.entry(request.request_id).or_default();
            of_request.extend(&request.items);
        }
        items
    }
}

/// Whether a result is to be sent again.
#[derive(Clone, Copy, PartialEq)]
enum Resend {
    No,
    /// It was probably lost with this sidecar's connection.
    Unasked,
    /// A gateway asks for it, or it is the next one to be sent.
    Asked,
}

/// One result as it was published: a single message, or all chunks of a large
/// result.
struct Kept {
    at: Instant,
    subject: Subject,
    item_index: u32,
    messages: Vec<Bytes>,
    counted: usize,
    resend: Resend,
    /// Bytes per second for its copies, set when a gateway asks for it.
    limit: Option<usize>,
}

#[derive(Default)]
pub(crate) struct KeptResults {
    kept: VecDeque<Kept>,
    bytes: usize,
    /// The number of results dropped so far, which is the position of the first
    /// one in `kept`.
    dropped: usize,
    /// Positions of the results that gateways ask for.
    asked: VecDeque<usize>,
    /// Positions of the other results to send again, which come after those.
    unasked: VecDeque<usize>,
    /// Position of the result that is being sent.
    on_its_way: Option<usize>,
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
            resend: Resend::No,
            limit: None,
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

    /// Mark the results that the gateway `router_id` names by request id and
    /// item. It misses `total` items. Returns how many of the results were not on
    /// their way before.
    pub(crate) fn want(
        &mut self,
        router_id: &str,
        missing: &HashMap<&str, HashSet<u32>>,
        total: usize,
    ) -> usize {
        self.prune();
        let inbox = format!("_INBOX.{router_id}.");
        let already_asked = self.asked.len();
        // The oldest goes first, which is the closest to its timeout. An item
        // that ran twice has two results, and the gateway may refuse one: it
        // takes only the pool's after it gave up on a single worker.
        for (index, kept) in self.kept.iter_mut().enumerate() {
            let position = self.dropped + index;
            let request_id = kept.subject.strip_prefix(inbox.as_str());
            let is_missing = request_id
                .and_then(|id| missing.get(id))
                .is_some_and(|items| items.contains(&kept.item_index));
            let is_coming = kept.resend == Resend::Asked || self.on_its_way == Some(position);
            if is_missing && !is_coming {
                kept.resend = Resend::Asked;
                self.asked.push_back(position);
            }
        }
        self.limit_answer(&inbox, total);
        self.asked.len() - already_asked
    }

    /// Limit the rate of all results that are still to be sent to `inbox`, also of
    /// those that earlier messages of the same question asked for.
    fn limit_answer(&mut self, inbox: &str, total: usize) {
        let mut answer: Vec<&mut Kept> = self
            .kept
            .iter_mut()
            .filter(|kept| kept.resend == Resend::Asked && kept.subject.starts_with(inbox))
            .collect();
        // Both results of an item that ran twice are one missing item.
        let items = answer
            .iter()
            .map(|kept| (kept.subject.as_str(), kept.item_index))
            .collect::<HashSet<_>>()
            .len();
        let share = ANSWERS_PER_SECOND * items / total.max(1);
        let bytes: usize = answer.iter().map(|kept| kept.counted).sum();
        let limit = share.max(bytes / MAX_ANSWER_SECS);
        for kept in &mut answer {
            // A later question does not slow down the rest of the answer.
            let limit = limit.max(kept.counted / MAX_COPY_SECS);
            kept.limit = kept.limit.max(Some(limit));
        }
    }

    /// The connection was lost at `since` and is back. Mark the results over
    /// `size` bytes published after that, or up to `margin` before it.
    pub(crate) fn want_larger_than(&mut self, size: usize, since: Instant, margin: Duration) {
        self.on_its_way = None;
        for (index, kept) in self.kept.iter_mut().enumerate() {
            let is_recent = since.saturating_duration_since(kept.at) <= margin;
            if is_recent && kept.counted > size && kept.resend == Resend::No {
                kept.resend = Resend::Unasked;
                self.unasked.push_back(self.dropped + index);
            }
        }
    }

    /// The next result to send again, with its position for `sending` or
    /// `put_back`, and the limit on its rate.
    pub(crate) fn next_wanted(&mut self) -> Option<(usize, Option<usize>, Subject, Vec<Bytes>)> {
        self.prune();
        loop {
            let (position, marked) = match self.asked.pop_front() {
                Some(position) => (position, Resend::Asked),
                None => (self.unasked.pop_front()?, Resend::Unasked),
            };
            // It may have been dropped, or asked for since it was marked.
            if let Some(kept) = self.get_mut(position).filter(|kept| kept.resend == marked) {
                kept.resend = Resend::Asked;
                let (subject, messages) = (kept.subject.clone(), kept.messages.clone());
                return Some((position, kept.limit, subject, messages));
            }
        }
    }

    /// The result is on its way until `sent`, and nobody has to ask for it. If
    /// the connection is lost before that, it can be marked again.
    pub(crate) fn sending(&mut self, position: usize) {
        if let Some(kept) = self.get_mut(position) {
            kept.resend = Resend::No;
        }
        self.on_its_way = Some(position);
    }

    /// A gateway that still misses the result may ask for it again.
    pub(crate) fn sent(&mut self) {
        self.on_its_way = None;
    }

    /// The result cannot be sent now. It is the next one again.
    pub(crate) fn put_back(&mut self, position: usize) {
        self.asked.push_front(position);
    }

    fn get_mut(&mut self, position: usize) -> Option<&mut Kept> {
        self.kept.get_mut(position.checked_sub(self.dropped)?)
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}
