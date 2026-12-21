//! `composition::observability`.

use sie_gateway::composition::observability::{
    self, AdmissionOutcome, AdmissionOutcomeSlot, DispatchObservation, DispatchOutcome,
    DispatchPath, FallbackReason, KeySnapshotPollOutcome, RequestTraceContext,
    SettlementConfirmOutcome,
};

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
    let _ = observability::record_dispatch;
    let _ = observability::record_key_snapshot_poll;
    let _ = observability::record_settlement_confirm;
    let _ = observability::inject_current_context;
    let _ = observability::init_tracing;
    #[cfg(feature = "telemetry-benchmarks")]
    let _ = observability::install_metrics_benchmark_provider;
    let _ = observability::metrics_exporter_enabled;
    let _ = observability::shutdown_tracing;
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
