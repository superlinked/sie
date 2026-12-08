pub mod manager;

use std::time::Duration;

/// How often an idle connection sends a PING. `async-nats` drops the
/// connection at the third interval in a row without any server traffic, so a
/// server that vanished without closing the connection is noticed after 6 s.
/// That is longer than the 5 s JetStream acknowledgement timeout: a server slow
/// enough to lose the connection has already failed its publishes.
pub(crate) const PING_INTERVAL: Duration = Duration::from_secs(2);
