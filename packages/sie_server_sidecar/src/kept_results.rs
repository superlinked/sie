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

use crate::sent_log::random_fraction;

/// The gateway asks for the last time 15 s after its reconnect.
const MAX_AGE: Duration = Duration::from_secs(30);
/// Bound on the memory that the results keep in use. The oldest go first, also
/// when they are still to be sent again. At 5 MB of results per second this
/// covers 13 s.
const MAX_BYTES: usize = 64 * 1024 * 1024;
/// A larger result would push out most of the others and take longer to send
/// again than a request can usually wait.
pub(crate) const MAX_RESULT_BYTES: usize = 8 * 1024 * 1024;
/// The gateway splits a longer question.
pub(crate) const MAX_QUESTION_BYTES: usize = 256 * 1024;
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
}

/// A copy that has its time: it goes out at a random moment before `until`.
struct Planned {
    position: usize,
    send_at: Instant,
    until: Instant,
    /// How much of the time that all gateways share it takes.
    shared: Duration,
}

/// What is to be sent again to one gateway. Each gateway has its own pace, so
/// that a slow answer to one does not hold up the others. They take turns by
/// copies, not by bytes: one with several large results still holds the others up,
/// and their results can get too old.
#[derive(Default)]
struct Answer {
    /// Positions of the results that the gateway asks for.
    asked: VecDeque<usize>,
    /// Positions of the other results to send again, which come after those.
    unasked: VecDeque<usize>,
    /// The number of items that the gateway misses, when it has asked since the
    /// last copy was planned.
    missing: Option<usize>,
    /// Bytes per second for the results that the gateway asks for.
    limit: Option<usize>,
    next: Option<Planned>,
    /// Position of the last copy. It is on its way until `free_at`.
    last: Option<usize>,
    /// When the next copy may be planned.
    free_at: Option<Instant>,
}

impl Answer {
    /// Compute the limit from all that is still to be sent. This runs once for all
    /// questions since the last copy, however many there are.
    fn update_limit(&mut self, kept: &VecDeque<Kept>, dropped: usize) {
        let Some(missing) = self.missing.take() else {
            return;
        };
        // Both results of an item that ran twice are one missing item.
        let mut items = HashSet::new();
        let mut bytes = 0;
        for position in &self.asked {
            let index = position.checked_sub(dropped);
            if let Some(kept) = index.and_then(|index| kept.get(index)) {
                items.insert((kept.subject.as_str(), kept.item_index));
                bytes += kept.counted;
            }
        }
        let share = ANSWERS_PER_SECOND * items.len() / missing.max(1);
        // A later question does not slow down the rest of the answer.
        self.limit = self.limit.max(Some(share.max(bytes / MAX_ANSWER_SECS)));
    }

    fn pop(&mut self) -> Option<(usize, Resend)> {
        let asked = self.asked.pop_front().map(|at| (at, Resend::Asked));
        asked.or_else(|| self.unasked.pop_front().map(|at| (at, Resend::Unasked)))
    }

    fn is_done(&self, now: Instant) -> bool {
        self.asked.is_empty()
            && self.unasked.is_empty()
            && self.next.is_none()
            && self.free_at.is_none_or(|at| at <= now)
    }
}

#[derive(Default)]
pub(crate) struct KeptResults {
    kept: VecDeque<Kept>,
    bytes: usize,
    /// The number of results dropped so far, which is the position of the first
    /// one in `kept`.
    dropped: usize,
    /// How many of them were still to be sent again, since the last `plan`.
    unsent: usize,
    /// By the inbox of the gateway.
    answers: HashMap<String, Answer>,
    /// When the next copy to any gateway may be planned.
    free_at: Option<Instant>,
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
            if oldest.resend != Resend::No {
                self.unsent += 1;
            }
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
        let now = Instant::now();
        self.answers.retain(|_, answer| !answer.is_done(now));
        let inbox = format!("_INBOX.{router_id}");
        let on_its_way = self
            .answers
            .get(&inbox)
            .filter(|answer| answer.free_at.is_some_and(|at| at > now))
            .and_then(|answer| answer.last);
        // The oldest goes first, which is the closest to its timeout. An item
        // that ran twice has two results, and the gateway may refuse one: it
        // takes only the pool's after it gave up on a single worker.
        let mut found = Vec::new();
        for (index, kept) in self.kept.iter_mut().enumerate() {
            let position = self.dropped + index;
            let is_missing = split_subject(&kept.subject)
                .filter(|(of_gateway, _)| *of_gateway == inbox)
                .and_then(|(_, request_id)| missing.get(request_id))
                .is_some_and(|items| items.contains(&kept.item_index));
            let is_coming = kept.resend == Resend::Asked || on_its_way == Some(position);
            if is_missing && !is_coming {
                kept.resend = Resend::Asked;
                found.push(position);
            }
        }
        let count = found.len();
        if count > 0 || self.answers.contains_key(&inbox) {
            let answer = self.answers.entry(inbox).or_default();
            answer.asked.extend(found);
            answer.missing = Some(total);
        }
        count
    }

    /// The connection was lost at `since` and is back. Mark the results over
    /// `size` bytes published after that, or up to `margin` before it.
    pub(crate) fn want_larger_than(&mut self, size: usize, since: Instant, margin: Duration) {
        let now = Instant::now();
        self.answers.retain(|_, answer| !answer.is_done(now));
        for answer in self.answers.values_mut() {
            answer.last = None;
        }
        for (index, kept) in self.kept.iter_mut().enumerate() {
            let is_recent = since.saturating_duration_since(kept.at) <= margin;
            if is_recent && kept.counted > size && kept.resend == Resend::No {
                kept.resend = Resend::Unasked;
                let inbox = split_subject(&kept.subject).map_or("", |(inbox, _)| inbox);
                let answer = self.answers.entry(inbox.to_string()).or_default();
                answer.unasked.push_back(self.dropped + index);
            }
        }
    }

    /// Plan the next copy to each gateway, at no more than `bytes_per_second`
    /// together. Returns when to `take` a copy or to plan again, or `None` if
    /// there is nothing to send, and how many results were dropped since the last
    /// time although they were still to be sent. Time before `earliest` is not made
    /// up for.
    pub(crate) fn plan(
        &mut self,
        bytes_per_second: usize,
        earliest: Instant,
    ) -> (Option<Instant>, usize) {
        self.prune();
        let now = Instant::now();
        let mut wake_at: Option<Instant> = None;
        for answer in self.answers.values_mut() {
            if answer.next.is_none() && answer.free_at.is_none_or(|at| at <= now) {
                answer.update_limit(&self.kept, self.dropped);
                while let Some((position, marked)) = answer.pop() {
                    let index = position.checked_sub(self.dropped);
                    let kept = index.and_then(|index| self.kept.get_mut(index));
                    // It may have been dropped, or asked for since it was marked.
                    let Some(kept) = kept.filter(|kept| kept.resend == marked) else {
                        continue;
                    };
                    kept.resend = Resend::Asked;
                    let size: usize = kept.messages.iter().map(Bytes::len).sum();
                    let size = size.max(MIN_COUNTED_BYTES);
                    let limit = answer.limit.filter(|_| marked == Resend::Asked);
                    let limit = limit.map(|limit| limit.max(size / MAX_COPY_SECS));
                    let free_at = self.free_at.max(answer.free_at);
                    let start = free_at.map_or(earliest, |at| at.max(earliest));
                    let time = time_for(size, bytes_per_second.min(limit.unwrap_or(usize::MAX)));
                    let shared = time_for(size, bytes_per_second);
                    self.free_at = Some(start + shared);
                    answer.next = Some(Planned {
                        position,
                        // Every sidecar gets the question at the same time.
                        send_at: start + time.mul_f64(random_fraction()),
                        until: start + time,
                        shared,
                    });
                    break;
                }
            }
            let is_waiting = !answer.asked.is_empty() || !answer.unasked.is_empty();
            let at = match &answer.next {
                Some(next) => Some(next.send_at),
                None => answer.free_at.filter(|_| is_waiting),
            };
            wake_at = [wake_at, at].into_iter().flatten().min();
        }
        (wake_at, std::mem::take(&mut self.unsent))
    }

    /// The next copy whose moment has come. It is on its way until its time is
    /// over, and nobody has to ask for it. If the connection is lost before that,
    /// it can be marked again.
    pub(crate) fn take(&mut self) -> Option<(Subject, Vec<Bytes>)> {
        self.prune();
        let now = Instant::now();
        let answer = self
            .answers
            .values_mut()
            .filter(|answer| answer.next.as_ref().is_some_and(|next| next.send_at <= now))
            .min_by_key(|answer| answer.next.as_ref().map(|next| next.send_at))?;
        let next = answer.next.take()?;
        let index = next.position.checked_sub(self.dropped);
        let Some(kept) = index.and_then(|index| self.kept.get_mut(index)) else {
            // It was dropped meanwhile. The next one need not wait for its time.
            self.free_at = self.free_at.map(|at| at - next.shared);
            return None;
        };
        answer.free_at = Some(next.until);
        kept.resend = Resend::No;
        answer.last = Some(next.position);
        Some((kept.subject.clone(), kept.messages.clone()))
    }

    /// The planned copies cannot be sent now. They are the next ones again.
    pub(crate) fn put_back(&mut self) {
        for answer in self.answers.values_mut() {
            if let Some(next) = answer.next.take() {
                answer.asked.push_front(next.position);
                // They get new time, so the others need not wait for the old one.
                self.free_at = self.free_at.map(|at| at - next.shared);
            }
        }
    }

    /// Whether a copy has its time at `at`.
    pub(crate) fn is_sending(&self, at: Instant) -> bool {
        self.answers.values().any(|answer| {
            answer.next.is_some() || answer.free_at.is_some_and(|free_at| free_at >= at)
        })
    }

    /// When the time of the last copy ends.
    #[cfg(test)]
    pub(crate) fn sending_until(&self) -> Option<Instant> {
        self.answers
            .values()
            .filter_map(|answer| answer.free_at)
            .max()
    }

    #[cfg(test)]
    pub(crate) fn unsent(&self) -> usize {
        self.unsent
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

/// The gateway's inbox and the request id.
fn split_subject(subject: &Subject) -> Option<(&str, &str)> {
    subject.rsplit_once('.')
}

fn time_for(bytes: usize, bytes_per_second: usize) -> Duration {
    Duration::from_secs_f64(bytes as f64 / bytes_per_second as f64)
}
