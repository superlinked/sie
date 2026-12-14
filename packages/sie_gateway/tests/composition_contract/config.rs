//! `sie_gateway::config`.

use sie_gateway::config::{self, Config};

#[test]
fn paths_resolve() {
    let _ = Config::load;
    let _ = config::MAX_TIMEOUT;
    let _ = config::host_is_loopback;
    let _ = config::parse_https_origin;
    let _ = config::timeout_from_secs;
}
