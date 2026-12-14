//! `sie_gateway::observability`.

use sie_gateway::observability::metrics::{
    self, AdmissionOutcome, AdmissionOutcomeSlot, DispatchObservation, DispatchOutcome,
    DispatchPath, FallbackReason, KeySnapshotPollOutcome, RequestTraceContext,
    SettlementConfirmOutcome,
};
use sie_gateway::observability::{propagation, tracing};

#[test]
fn paths_resolve() {
    let _: Option<AdmissionOutcome> = None;
    let _: Option<AdmissionOutcomeSlot> = None;
    let _: Option<DispatchOutcome> = None;
    let _: Option<DispatchPath> = None;
    let _: Option<FallbackReason> = None;
    let _: Option<KeySnapshotPollOutcome> = None;
    let _: Option<RequestTraceContext> = None;
    let _: Option<SettlementConfirmOutcome> = None;
    let _ = metrics::record_dispatch;
    let _ = metrics::record_key_snapshot_poll;
    let _ = metrics::record_settlement_confirm;
    let _ = propagation::inject_current_context;
    let _ = tracing::init_tracing;
    #[cfg(feature = "telemetry-benchmarks")]
    let _ = tracing::install_metrics_benchmark_provider;
    let _ = tracing::metrics_exporter_enabled;
    let _ = tracing::shutdown_tracing;
}

#[test]
fn literal_built_structs_keep_their_fields() {
    let _ = |value: DispatchObservation<'static>| {
        let DispatchObservation {
            operation,
            path,
            outcome,
            fallback_reason,
            lane,
            duration,
        } = value;
        DispatchObservation {
            operation,
            path,
            outcome,
            fallback_reason,
            lane,
            duration,
        }
    };
}
