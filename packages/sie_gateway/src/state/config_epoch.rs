//! Monotonic epoch counter tracking how far forward this gateway's view of the
//! control plane has advanced.
//!
//! The value is the highest epoch we've either (a) fetched from
//! `GET /v1/configs/export` during bootstrap/recovery or (b) observed on an
//! incoming NATS config delta. The counter is lock-free and can be read from
//! any task.
//!
//! The epoch poller (`state::config_poller`) compares this value to
//! `GET /v1/configs/epoch` on `sie-config`. If `sie-config` is ahead, the
//! poller triggers a fresh export fetch to catch up — this is the only
//! mechanism that closes the staleness window when NATS deltas were silently
//! dropped (NATS Core pub/sub has no replay).
//!
//! Invariant: `set_max` only increases the counter. We never roll backward,
//! so if bootstrap and an inbound delta race, the larger wins.
//!
//! The handle also records whether a complete export snapshot has ever been
//! applied. A NATS delta can move the epoch above `0` before any export, so
//! the epoch value alone cannot answer that question. The flag only moves
//! from `false` to `true`.
//!
//! A subscriber that had to refuse a delta knows that this gateway is behind,
//! so it asks through the handle for a poll before the next regular one.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use tokio::sync::Notify;

/// Shared, monotonically non-decreasing epoch counter.
#[derive(Debug, Clone, Default)]
pub struct ConfigEpoch {
    inner: Arc<AtomicU64>,
    bootstrapped: Arc<AtomicBool>,
    poll_request: Arc<Notify>,
}

impl ConfigEpoch {
    pub fn new() -> Self {
        let epoch = Self::default();
        crate::observability::metrics::set_config_applied_epoch(0);
        epoch
    }

    /// Current best-known epoch. `0` means "never bootstrapped / no deltas
    /// seen yet".
    pub fn get(&self) -> u64 {
        self.inner.load(Ordering::Relaxed)
    }

    /// Set the epoch to `value` iff `value` is strictly greater than the
    /// current value. Returns `true` if the value moved forward. On a
    /// successful forward move.
    pub fn set_max(&self, value: u64) -> bool {
        let mut current = self.inner.load(Ordering::Relaxed);
        loop {
            if value <= current {
                return false;
            }
            match self.inner.compare_exchange_weak(
                current,
                value,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    crate::observability::metrics::set_config_applied_epoch(value);
                    return true;
                }
                Err(observed) => current = observed,
            }
        }
    }

    /// Force the epoch to `value` unconditionally, bypassing the
    /// monotonic invariant. MUST ONLY be called when the caller has
    /// authoritative evidence that the local counter is ahead of the
    /// control plane (specifically: `state::config_poller` observed
    /// `remote < local` against `sie-config`). The caller is expected
    /// to follow this with a full export fetch so the registry and the
    /// counter land on the same snapshot.
    pub fn force_set(&self, value: u64) {
        self.inner.store(value, Ordering::Relaxed);
        crate::observability::metrics::set_config_applied_epoch(value);
    }

    /// Record that a complete `sie-config` export snapshot was applied.
    pub fn mark_bootstrapped(&self) {
        self.bootstrapped.store(true, Ordering::Release);
    }

    /// Whether a complete `sie-config` export snapshot has ever been applied
    /// on this replica.
    pub fn is_bootstrapped(&self) -> bool {
        self.bootstrapped.load(Ordering::Acquire)
    }

    /// Ask the poller to compare this gateway with `sie-config` before its
    /// next regular poll. Requests it has not answered yet count as one.
    pub fn request_poll(&self) {
        self.poll_request.notify_one();
    }

    /// Wait for a [`Self::request_poll`] that no earlier call returned for.
    pub async fn poll_requested(&self) {
        self.poll_request.notified().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_at_zero() {
        let e = ConfigEpoch::new();
        assert_eq!(e.get(), 0);
    }

    #[test]
    fn set_max_only_advances() {
        let e = ConfigEpoch::new();
        assert!(e.set_max(5));
        assert_eq!(e.get(), 5);
        assert!(!e.set_max(3));
        assert_eq!(e.get(), 5);
        assert!(!e.set_max(5));
        assert_eq!(e.get(), 5);
        assert!(e.set_max(10));
        assert_eq!(e.get(), 10);
    }

    #[test]
    fn clones_share_state() {
        let a = ConfigEpoch::new();
        let b = a.clone();
        a.set_max(7);
        assert_eq!(b.get(), 7);
    }

    #[test]
    fn force_set_bypasses_monotonic_invariant() {
        let e = ConfigEpoch::new();
        e.set_max(42);
        assert_eq!(e.get(), 42);
        // Normal `set_max` refuses to go backward.
        assert!(!e.set_max(10));
        assert_eq!(e.get(), 42);
        // `force_set` overrides that and resets the counter to the
        // authoritative value. Used exclusively by the epoch poller's
        // local > remote recovery path.
        e.force_set(10);
        assert_eq!(e.get(), 10);
        // And after a force_set we can still advance normally.
        assert!(e.set_max(15));
        assert_eq!(e.get(), 15);
    }

    #[test]
    fn bootstrapped_is_shared_and_independent_of_the_epoch() {
        let a = ConfigEpoch::new();
        let b = a.clone();
        a.set_max(3);
        assert!(!b.is_bootstrapped());
        a.mark_bootstrapped();
        assert!(b.is_bootstrapped());
        b.force_set(0);
        assert!(a.is_bootstrapped());
    }
}
