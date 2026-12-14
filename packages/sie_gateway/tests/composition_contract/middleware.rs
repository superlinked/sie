//! `sie_gateway::middleware`.

use sie_gateway::middleware::audit::AuditLayer;
use sie_gateway::middleware::{auth, metrics};

#[test]
fn paths_resolve() {
    let _: Option<AuditLayer> = None;
    let _ = auth::PROBE_PATHS;
    let _ = auth::extract_bearer_token;
    let _ = auth::is_auth_enabled;
    let _ = metrics::apply_request_telemetry;
}
