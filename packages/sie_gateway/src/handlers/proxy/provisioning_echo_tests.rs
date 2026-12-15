//! A `503 PROVISIONING` answer names the model as the caller sent it. With
//! no model registered the gateway routes any name to the default bundle, so
//! that name can be anything. The answer repeats at most its first 64
//! characters, counted in characters, so a multibyte name is cut whole.

use super::*;
use crate::handlers::test_support::{TestGateway, HYBRID_GENERATE_MODEL};
use axum::body::to_bytes;

/// The message of the provisioning answer about `model` on `surface`.
async fn message(model: &str, surface: ProvisioningSurface) -> String {
    let gateway = TestGateway::new(&[HYBRID_GENERATE_MODEL]).await;
    let estimate = ProvisioningEstimate::new(&gateway.state, Vec::new(), RouteKind::Compatibility);
    let response = provisioning_response(model, estimate, surface);
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    let body: Value = serde_json::from_slice(&bytes).expect("JSON body");
    body["error"]["message"]
        .as_str()
        .expect("message")
        .to_string()
}

fn expected(shown: &str) -> String {
    format!(
        "Capacity for model '{shown}' is starting. Retry after the number of seconds in Retry-After."
    )
}

const SURFACES: [ProvisioningSurface; 2] = [
    ProvisioningSurface::Native,
    ProvisioningSurface::OpenAiCompat,
];

#[tokio::test]
async fn a_short_model_name_is_repeated_whole() {
    for surface in SURFACES {
        assert_eq!(message("acme/m", surface).await, expected("acme/m"));
    }
}

#[tokio::test]
async fn a_long_model_name_is_cut_at_64_characters() {
    for unit in ["k", "é"] {
        let model = unit.repeat(10_000);
        for surface in SURFACES {
            assert_eq!(
                message(&model, surface).await,
                expected(&unit.repeat(64)),
                "{unit}"
            );
        }
    }
}
