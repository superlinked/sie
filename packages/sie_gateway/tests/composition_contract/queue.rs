//! `sie_gateway::queue`: the dispatch seam a composition implements and the
//! work and result types it builds.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use sie_gateway::queue::dispatch::{
    ChunkEnvelope, DispatchBackpressure, DispatchDurability, DispatchError, DispatchInvalidInput,
    DispatchPayloadTooLarge, PendingDispatchKind, PendingGenerationSnapshot, PublishTarget,
    StreamOutcome, WorkDispatcher, WorkParams, WorkResult,
};
use sie_gateway::queue::identity::canonical_work_item_id;
use sie_gateway::queue::lane_admission::LaneKey;
use sie_gateway::queue::payload_store::{create_payload_store, LocalPayloadStore, PayloadStore};
use sie_gateway::queue::publisher::{
    ChatImage, ChatMessage, GenerateInput, GenerateParams, GrammarSpec, PendingGenerationGroup,
    UnitCounts,
};
use sie_gateway::queue::streaming::{
    CandidateData, ChunkApplied, ChunkError, StreamCollector, StreamOutcomeOrigin,
    UpstreamTokenUsage, UsageBlock,
};
use tokio::sync::{broadcast, oneshot, Notify};

#[test]
fn paths_resolve() {
    let _: Option<DispatchBackpressure> = None;
    let _ = <DispatchBackpressure as From<String>>::from;
    let _ = <DispatchBackpressure as From<&str>>::from;
    let _ = DispatchDurability::accepted;
    let _ = DispatchError::Other;
    let _: Option<DispatchInvalidInput> = None;
    let _ = <DispatchInvalidInput as From<String>>::from;
    let _ = <DispatchInvalidInput as From<&str>>::from;
    let _: Option<DispatchPayloadTooLarge> = None;
    let _ = PendingGenerationSnapshot::default;
    let _ = canonical_work_item_id;
    let _: Option<LocalPayloadStore> = None;
    let _: Option<Arc<dyn PayloadStore>> = None;
    let _ = create_payload_store;
    let _: Option<GenerateInput> = None;
    let _: Option<GenerateParams> = None;
    let _: Option<GrammarSpec> = None;
    let _ = [
        ChunkApplied::Delta,
        ChunkApplied::SeqGap,
        ChunkApplied::Terminal,
    ];
    let _ = StreamCollector::new;
    let _ = [
        StreamOutcomeOrigin::GatewaySynthetic,
        StreamOutcomeOrigin::WorkerTerminal,
    ];
}

/// A dispatcher outside the crate, with every method of the trait.
struct ContractDispatcher;

#[async_trait]
impl WorkDispatcher for ContractDispatcher {
    fn supports_execution_authority_v1(&self) -> bool {
        unimplemented!()
    }

    fn pre_dispatch_backpressure(&self, _lane: &LaneKey) -> Result<(), DispatchBackpressure> {
        unimplemented!()
    }

    fn lane_provisioning(&self, _lane: &LaneKey, _model: &str) -> bool {
        unimplemented!()
    }

    fn provisioning_retry_after(&self, _target: &PublishTarget) -> Option<Duration> {
        unimplemented!()
    }

    async fn publish_model_load(
        &self,
        _target: PublishTarget,
        _engine: &str,
        _bundle_config_hash: &str,
    ) -> Result<(String, DispatchDurability), DispatchError> {
        unimplemented!()
    }

    async fn publish_work(
        self: Arc<Self>,
        _target: PublishTarget,
        _admission_pool: &str,
        _endpoint: &str,
        _model: &str,
        _display_model: &str,
        _engine: &str,
        _bundle_config_hash: &str,
        _items: Vec<rmpv::Value>,
        _params: &WorkParams,
    ) -> Result<
        (
            String,
            oneshot::Receiver<Vec<WorkResult>>,
            DispatchDurability,
        ),
        DispatchError,
    > {
        unimplemented!()
    }

    async fn publish_generate_streaming(
        &self,
        _target: PublishTarget,
        _display_model: &str,
        _engine: &str,
        _bundle_config_hash: &str,
        _params: &WorkParams,
        _admission_pool: &str,
    ) -> Result<
        (
            String,
            oneshot::Receiver<StreamOutcome>,
            Arc<Notify>,
            DispatchDurability,
        ),
        String,
    > {
        unimplemented!()
    }

    async fn publish_generate_streaming_sse(
        &self,
        _target: PublishTarget,
        _display_model: &str,
        _engine: &str,
        _bundle_config_hash: &str,
        _params: &WorkParams,
        _admission_pool: &str,
    ) -> Result<
        (
            String,
            oneshot::Receiver<StreamOutcome>,
            broadcast::Receiver<ChunkEnvelope>,
            DispatchDurability,
        ),
        String,
    > {
        unimplemented!()
    }

    async fn publish_cancel(&self, _request_id: &str) {
        unimplemented!()
    }

    async fn abort_pending_dispatch(&self, _request_id: &str, _kind: PendingDispatchKind) {
        unimplemented!()
    }

    fn begin_work_abandonment(&self, _request_id: &str) -> bool {
        unimplemented!()
    }

    async fn finish_work_abandonment(&self, _request_id: &str) {
        unimplemented!()
    }

    async fn republish_to_pool(
        &self,
        _request_id: &str,
        _reason: &'static str,
    ) -> Result<bool, String> {
        unimplemented!()
    }

    async fn republish_pending_result_to_pool(
        &self,
        _request_id: &str,
        _reason: &'static str,
    ) -> Result<bool, String> {
        unimplemented!()
    }

    fn supports_first_chunk_pool_republish(&self) -> bool {
        unimplemented!()
    }

    fn claim_first_chunk_pool_republish(&self, _request_id: &str) -> bool {
        unimplemented!()
    }

    fn drop_pending_stream(&self, _request_id: &str) {
        unimplemented!()
    }

    async fn stream_terminal_usage_extras(
        &self,
        _request_id: &str,
        _carries_usage: bool,
    ) -> Vec<(String, serde_json::Value)> {
        unimplemented!()
    }

    fn drop_pending_stream_client_disconnect(&self, _request_id: &str) {
        unimplemented!()
    }

    fn pending_generation_snapshot(&self) -> PendingGenerationSnapshot {
        unimplemented!()
    }

    fn pending_generation_for_model(&self, _model_id: &str) -> PendingGenerationSnapshot {
        unimplemented!()
    }

    fn stream_observed_first_chunk(&self, _request_id: &str) -> bool {
        unimplemented!()
    }

    fn stream_chunk_timing(&self, _request_id: &str) -> Option<(Option<Instant>, Option<Instant>)> {
        unimplemented!()
    }
}

#[test]
fn a_composition_dispatcher_is_a_work_dispatcher() {
    let _: Arc<dyn WorkDispatcher> = Arc::new(ContractDispatcher);
}

#[test]
fn literal_built_structs_keep_their_fields() {
    let _ = |value: ChatImage| {
        let ChatImage { data, format } = value;
        ChatImage { data, format }
    };
    let _ = |value: ChatMessage| {
        let ChatMessage {
            role,
            content,
            tool_calls,
            tool_call_id,
            images,
            content_parts,
            videos,
        } = value;
        ChatMessage {
            role,
            content,
            tool_calls,
            tool_call_id,
            images,
            content_parts,
            videos,
        }
    };
    let _ = |value: PendingGenerationGroup| {
        let PendingGenerationGroup {
            model,
            display_model,
            pool,
            count,
            waiting_first_chunk,
            active_streams,
            republished,
            oldest_request_age_ms,
        } = value;
        PendingGenerationGroup {
            model,
            display_model,
            pool,
            count,
            waiting_first_chunk,
            active_streams,
            republished,
            oldest_request_age_ms,
        }
    };
    let _ = |value: PendingGenerationSnapshot| {
        let PendingGenerationSnapshot { total, groups } = value;
        PendingGenerationSnapshot { total, groups }
    };
    let _ = |value: UnitCounts| {
        let UnitCounts {
            input_tokens,
            pages,
            images,
            audio_ms,
            pairs,
            gpu_second,
            output_tokens,
            content_input_tokens,
        } = value;
        UnitCounts {
            input_tokens,
            pages,
            images,
            audio_ms,
            pairs,
            gpu_second,
            output_tokens,
            content_input_tokens,
        }
    };
    let _ = |value: WorkResult| {
        let WorkResult {
            work_item_id,
            request_id,
            item_index,
            success,
            result_msgpack,
            error,
            error_code,
            inference_ms,
            queue_ms,
            processing_ms,
            worker_id,
            tokenization_ms,
            postprocessing_ms,
            payload_fetch_ms,
            units,
            worker_direct,
            executed_bundle_config_hash,
            execution_identity_sha256,
            execution_binding_sha256,
            retry_after_s,
        } = value;
        WorkResult {
            work_item_id,
            request_id,
            item_index,
            success,
            result_msgpack,
            error,
            error_code,
            inference_ms,
            queue_ms,
            processing_ms,
            worker_id,
            tokenization_ms,
            postprocessing_ms,
            payload_fetch_ms,
            units,
            worker_direct,
            executed_bundle_config_hash,
            execution_identity_sha256,
            execution_binding_sha256,
            retry_after_s,
        }
    };
    let _ = |value: CandidateData| {
        let CandidateData {
            text,
            finish_reason,
            logprobs,
            tool_calls,
            reasoning_content,
        } = value;
        CandidateData {
            text,
            finish_reason,
            logprobs,
            tool_calls,
            reasoning_content,
        }
    };
    let _ = |value: ChunkError| {
        let ChunkError {
            code,
            message,
            param,
            retry_after_s,
            reason,
        } = value;
        ChunkError {
            code,
            message,
            param,
            retry_after_s,
            reason,
        }
    };
    let _ = |value: StreamOutcome| {
        let StreamOutcome {
            text,
            finish_reason,
            usage,
            attempt_id,
            ttft_ms,
            tpot_ms,
            error,
            origin,
            tool_calls,
            logprobs,
            candidates,
            executed_bundle_config_hash,
            execution_identity_sha256,
            execution_binding_sha256,
            reasoning,
        } = value;
        StreamOutcome {
            text,
            finish_reason,
            usage,
            attempt_id,
            ttft_ms,
            tpot_ms,
            error,
            origin,
            tool_calls,
            logprobs,
            candidates,
            executed_bundle_config_hash,
            execution_identity_sha256,
            execution_binding_sha256,
            reasoning,
        }
    };
    let _ = |value: UpstreamTokenUsage| {
        let UpstreamTokenUsage {
            prompt_tokens,
            completion_tokens,
            cached_tokens,
        } = value;
        UpstreamTokenUsage {
            prompt_tokens,
            completion_tokens,
            cached_tokens,
        }
    };
    let _ = |value: UsageBlock| {
        let UsageBlock {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            images,
            gpu_second,
            prompt_tokens_details,
            completion_tokens_details,
            upstream_usage,
        } = value;
        UsageBlock {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            images,
            gpu_second,
            prompt_tokens_details,
            completion_tokens_details,
            upstream_usage,
        }
    };
}
