//! `composition::middleware`.

use sie_gateway::composition::middleware::{self, AuditLayer};

#[test]
fn paths_resolve() {
    let _: Option<AuditLayer> = None;
    let _ = middleware::PROBE_PATHS;
    let _ = middleware::extract_bearer_token;
    let _ = middleware::is_auth_enabled;
    let _ = middleware::apply_request_telemetry;
}
