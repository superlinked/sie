#[cfg(test)]
mod auth_tests;
#[cfg(test)]
mod cluster_tests;
pub mod manager;

use std::time::Duration;

/// How often an idle connection sends a PING. `async-nats` drops the
/// connection at the third interval in a row without any server traffic, so a
/// server that vanished without closing the connection is noticed after 3 s.
pub(crate) const PING_INTERVAL: Duration = Duration::from_secs(1);

/// Limit for one connection attempt. A Service can still name the address of a
/// server that is gone, and nothing answers there.
pub(crate) const CONNECT_TIMEOUT: Duration = Duration::from_secs(1);

const MAX_RECONNECT_DELAY: Duration = Duration::from_secs(2);

/// Wait before connection attempt `attempt`, counted from 1 since the last
/// connection: none, then 100 ms, doubling to 2 s.
pub(crate) fn reconnect_delay(attempt: usize) -> Duration {
    match attempt {
        0 | 1 => Duration::ZERO,
        _ => Duration::from_millis(100 << (attempt - 2).min(5)).min(MAX_RECONNECT_DELAY),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_reconnect_is_immediate_and_later_ones_back_off() {
        let delays: Vec<u64> = (1..=8)
            .map(|attempt| reconnect_delay(attempt).as_millis() as u64)
            .collect();
        assert_eq!(delays, [0, 100, 200, 400, 800, 1600, 2000, 2000]);
        assert_eq!(reconnect_delay(usize::MAX), MAX_RECONNECT_DELAY);
    }
}
