//! Pins the config routes' answer for a model or bundle they do not hold, and
//! for a resolve whose bundle does not serve the model. Each answer repeats
//! at most the first 64 characters of the caller's id.

use super::*;
use crate::handlers::test_support::{TestGateway, LOCAL_ENCODE_MODEL};
use axum::body::to_bytes;
use serde_json::Value;

async fn gateway() -> TestGateway {
    TestGateway::new(&[LOCAL_ENCODE_MODEL]).await
}

async fn json_body(response: Response) -> (StatusCode, Value) {
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    (status, serde_json::from_slice(&bytes).expect("JSON body"))
}

/// `GET /v1/configs/models/{id}` for an id the registry does not hold.
async fn model_config(id: &str) -> (StatusCode, Value) {
    let gateway = gateway().await;
    json_body(
        get_model_config_or_status(
            State(Arc::clone(&gateway.state)),
            Path(id.to_string()),
            Request::default(),
        )
        .await,
    )
    .await
}

/// `GET /v1/configs/bundles/{id}` for a bundle the registry does not hold.
async fn bundle_config(id: &str) -> (StatusCode, Value) {
    let gateway = gateway().await;
    json_body(
        get_bundle_config(State(Arc::clone(&gateway.state)), Path(id.to_string()))
            .await
            .into_response(),
    )
    .await
}

/// `POST /v1/configs/resolve`.
async fn resolve(model: &str, bundle: Option<&str>) -> (StatusCode, Value) {
    let gateway = gateway().await;
    let request = ResolveRequest {
        model: model.to_string(),
        bundle: bundle.map(str::to_string),
    };
    json_body(
        resolve_config(
            State(Arc::clone(&gateway.state)),
            Uri::from_static("/v1/configs/resolve"),
            CappedJson(request),
        )
        .await
        .into_response(),
    )
    .await
}

fn model_not_found(id: &str) -> Value {
    json!({"detail": {"code": "MODEL_NOT_FOUND", "message": format!("Model '{id}' not found")}})
}

fn bundle_not_found(id: &str) -> Value {
    json!({"detail": {"code": "BUNDLE_NOT_FOUND", "message": format!("Bundle '{id}' not found")}})
}

fn resolve_not_found(model: &str) -> Value {
    json!({"detail": {
        "code": "MODEL_NOT_FOUND",
        "message": format!("Model not found: {model}"),
        "model": model,
    }})
}

fn resolve_conflict(bundle: &str) -> Value {
    json!({"detail": {
        "code": err_code::CONFIG_RESOLVE_BUNDLE_CONFLICT,
        "message": format!(
            r#"Bundle '{bundle}' does not support model 'acme/local'. Compatible bundles: ["default"]"#
        ),
        "model": "acme/local",
        "bundle": bundle,
        "compatible_bundles": ["default"],
    }})
}

#[tokio::test]
async fn each_answer_repeats_a_short_id_whole() {
    assert_eq!(
        model_config("zz-short").await,
        (StatusCode::NOT_FOUND, model_not_found("zz-short"))
    );
    assert_eq!(
        model_config("zz-short/status").await,
        (StatusCode::NOT_FOUND, model_not_found("zz-short/status"))
    );
    assert_eq!(
        bundle_config("zz-short").await,
        (StatusCode::NOT_FOUND, bundle_not_found("zz-short"))
    );
    assert_eq!(
        resolve("zz-short", None).await,
        (StatusCode::NOT_FOUND, resolve_not_found("zz-short"))
    );
    assert_eq!(
        resolve("acme/local", Some("zz-short")).await,
        (StatusCode::CONFLICT, resolve_conflict("zz-short"))
    );
}

#[tokio::test]
async fn each_answer_repeats_a_long_id_up_to_64_characters() {
    let long = format!("{}{}", "a".repeat(64), "b".repeat(200));
    let shown = "a".repeat(64);
    assert_eq!(
        model_config(&long).await,
        (StatusCode::NOT_FOUND, model_not_found(&shown))
    );
    assert_eq!(
        model_config(&format!("{long}/status")).await,
        (StatusCode::NOT_FOUND, model_not_found(&shown))
    );
    assert_eq!(
        bundle_config(&long).await,
        (StatusCode::NOT_FOUND, bundle_not_found(&shown))
    );
    assert_eq!(
        resolve(&long, None).await,
        (StatusCode::NOT_FOUND, resolve_not_found(&shown))
    );
    assert_eq!(
        resolve("acme/local", Some(&long)).await,
        (StatusCode::CONFLICT, resolve_conflict(&shown))
    );
}
