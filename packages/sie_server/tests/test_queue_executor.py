from __future__ import annotations

import asyncio
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import msgpack
import numpy as np
import pytest
from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._utils import extract_text, extract_texts
from sie_server.adapters.gliner2.adapter import GLiNER2Adapter
from sie_server.adapters.laya.adapter import LayaAdapter
from sie_server.config.model import (
    EmbeddingDim,
    EncodeTask,
    ModelConfig,
    ProfileAdaptiveBatching,
    ProfileConfig,
    Tasks,
)
from sie_server.core.batcher import BatchConfig
from sie_server.core.extract_cost import MAX_EXTRACT_LABELS
from sie_server.core.inference_output import EncodeOutput, ExtractOutput, ScoreOutput
from sie_server.core.loader import expand_profile_variants, load_model_config
from sie_server.core.registry import ModelRegistry
from sie_server.core.timing import RequestTiming
from sie_server.core.worker import ModelWorker
from sie_server.core.worker.types import WorkerConfig, WorkerResult
from sie_server.ipc_types import (
    EncodeBatchItem,
    ExtractBatchItem,
    ProcessEncodeBatchRequest,
    ProcessExtractBatchRequest,
    ProcessScoreBatchRequest,
    ScoreBatchItem,
)
from sie_server.queue_executor import QueueExecutor, _validate_prepared_audio
from sie_server.types.inputs import MAX_ITEM_TEXT_BYTES, InvalidInputError, Item

_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def _load_profile_variant(model_file: str, route: str) -> ModelConfig:
    return expand_profile_variants([load_model_config(_MODELS_DIR / model_file)])[route]


def test_prepared_audio_rejects_zero_source_sample_rate() -> None:
    audio = MagicMock(
        sample_rate=16_000,
        source_sample_rate=0,
        sample_count=16_000,
        source_sample_count=48_000,
        duration_ms=1_000,
        pcm_s16le=b"\x00\x00" * 16_000,
    )

    with pytest.raises(ValueError, match="source_sample_rate must be between 8000 and 48000"):
        _validate_prepared_audio(audio)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("source_channels", 3, "source_channels must be 1 or 2"),
        ("container", "aac", "container is unsupported"),
        ("duration_ms", 720_001, "duration_ms exceeds"),
        ("sample_count", 11_522_049, "canonical sample_count exceeds"),
    ],
)
def test_prepared_audio_rejects_untrusted_provenance(field: str, value: object, message: str) -> None:
    audio = MagicMock(
        sample_rate=16_000,
        source_sample_rate=16_000,
        source_channels=1,
        sample_count=16_000,
        source_sample_count=16_000,
        duration_ms=1_000,
        pcm_s16le=b"\x00\x00" * 16_000,
        container="wav",
    )
    setattr(audio, field, value)
    if field == "duration_ms":
        audio.source_sample_count = 11_520_016
    elif field == "sample_count":
        audio.pcm_s16le = b"\x00\x00" * value

    with pytest.raises(ValueError, match=message):
        _validate_prepared_audio(audio)


@pytest.mark.parametrize(("source_sample_count", "duration_ms"), [(1, 1), (1_601, 101)])
def test_prepared_audio_accepts_ceil_duration(source_sample_count: int, duration_ms: int) -> None:
    audio = MagicMock(
        sample_rate=16_000,
        source_sample_rate=16_000,
        source_channels=1,
        sample_count=source_sample_count,
        source_sample_count=source_sample_count,
        duration_ms=duration_ms,
        pcm_s16le=b"\x00\x00" * source_sample_count,
        container="wav",
    )

    _validate_prepared_audio(audio)


@pytest.mark.parametrize(
    ("source_sample_count", "duration_ms", "message"),
    [(1, 0, "duration_ms must be positive"), (1_601, 100, "does not match")],
)
def test_prepared_audio_rejects_nonpositive_or_floor_duration(
    source_sample_count: int, duration_ms: int, message: str
) -> None:
    audio = MagicMock(
        sample_rate=16_000,
        source_sample_rate=16_000,
        source_channels=1,
        sample_count=source_sample_count,
        source_sample_count=source_sample_count,
        duration_ms=duration_ms,
        pcm_s16le=b"\x00\x00" * source_sample_count,
        container="wav",
    )

    with pytest.raises(ValueError, match=message):
        _validate_prepared_audio(audio)


def _make_registry(*, loaded: bool = True, loading: bool = False) -> MagicMock:
    reg = MagicMock()
    reg.model_names = ["test/model"]
    reg.device = "cpu"
    reg.has_model.return_value = True
    reg.is_loaded.return_value = loaded
    reg.is_loading.return_value = loading
    reg.get_config.return_value = ModelConfig(
        sie_id="test/model",
        package_backed=True,
        tasks=Tasks(
            encode=EncodeTask(
                dense=EmbeddingDim(dim=768),
                sparse=EmbeddingDim(dim=768),
                multivector=EmbeddingDim(dim=128),
            )
        ),
        profiles={
            "default": ProfileConfig(
                adapter_path="sie_server.adapters.sentence_transformer:SentenceTransformerDenseAdapter",
                max_batch_tokens=8192,
            )
        },
    )
    # No recorded load failure by default — a bare MagicMock would otherwise
    # return a truthy stub for ``get_failure(...)`` and its ``.is_permanent``,
    # which ``ensure_model_ready`` now reads to gate the terminal ``failed``
    # state (#1786 fast-path). Tests that want the terminal path set this.
    reg.get_failure.return_value = None
    return reg


def _make_config(name: str) -> ModelConfig:
    return ModelConfig(
        sie_id=name,
        package_backed=True,
        tasks=Tasks(encode=EncodeTask(dense=EmbeddingDim(dim=768))),
        profiles={
            "default": ProfileConfig(
                adapter_path="sie_server.adapters.sentence_transformer:SentenceTransformerDenseAdapter",
                max_batch_tokens=8192,
            )
        },
    )


async def _wait_until_loaded(registry: ModelRegistry, *model_ids: str, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(registry.is_loaded(model_id) for model_id in model_ids):
            return
        await asyncio.sleep(0.01)
    if all(registry.is_loaded(model_id) for model_id in model_ids):
        return
    missing = [model_id for model_id in model_ids if not registry.is_loaded(model_id)]
    raise AssertionError(f"timed out waiting for models to load: {missing}")


def _encode_item(
    *,
    wiid: str = "req-1.0",
    item: dict | None = None,
    output_types: list[str] | None = None,
    instruction: str | None = None,
    is_query: bool = False,
    options: dict | None = None,
    item_index: int = 0,
) -> EncodeBatchItem:
    return EncodeBatchItem(
        work_item_id=wiid,
        request_id=wiid.split(".", maxsplit=1)[0],
        item_index=item_index,
        total_items=1,
        timestamp=time.time(),
        item=item or {"text": "hello"},
        output_types=output_types,
        instruction=instruction,
        is_query=is_query,
        options=options,
    )


def _score_item(
    *,
    wiid: str = "req-1.0",
    options: dict | None = None,
    item_index: int = 0,
) -> ScoreBatchItem:
    return ScoreBatchItem(
        work_item_id=wiid,
        request_id=wiid.split(".", maxsplit=1)[0],
        item_index=item_index,
        total_items=1,
        timestamp=time.time(),
        query_item={"text": "q"},
        score_items=[{"text": "a", "id": "doc-a"}],
        options=options,
    )


def _extract_item(
    *,
    wiid: str = "req-1.0",
    options: dict | None = None,
    item_index: int = 0,
) -> ExtractBatchItem:
    return ExtractBatchItem(
        work_item_id=wiid,
        request_id=wiid.split(".", maxsplit=1)[0],
        item_index=item_index,
        total_items=1,
        timestamp=time.time(),
        item={"text": "Alice works at Acme."},
        labels=["person"],
        options=options,
    )


def _runtime_profile_config() -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "sie_id": "test/runtime-profiles",
            "hf_id": "test/runtime-profiles",
            "inputs": {"text": True},
            "tasks": {"encode": {"dense": {"dim": 8}}},
            "max_sequence_length": 512,
            "profiles": {
                "default": {
                    "max_batch_tokens": 8192,
                    "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter",
                    "adapter_options": {"runtime": {"threshold": 0.25}},
                },
                "tuned": {
                    "max_batch_tokens": 8192,
                    "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter",
                    "adapter_options": {
                        "loadtime": {"lora_paths": ["request-lora", "profile-lora"]},
                        "runtime": {
                            "threshold": 0.5,
                            "lora": "profile-lora",
                        },
                    },
                },
            },
        }
    )


# -----------------------------------------------------------------------------
# ensure_model_ready
# -----------------------------------------------------------------------------


class TestEnsureModelReady:
    @pytest.mark.asyncio
    async def test_loaded_returns_ready(self) -> None:
        reg = _make_registry(loaded=True)
        ex = QueueExecutor(reg)
        assert await ex.ensure_model_ready("test/model") == "ready"
        reg.start_load_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_loaded_but_no_config_returns_retry_later(self) -> None:
        reg = _make_registry(loaded=True)
        reg.has_model.return_value = False
        ex = QueueExecutor(reg)
        assert await ex.ensure_model_ready("test/model") == "retry_later"
        reg.start_load_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_already_loading_returns_in_progress(self) -> None:
        reg = _make_registry(loaded=False, loading=True)
        ex = QueueExecutor(reg)
        assert await ex.ensure_model_ready("test/model") == "loading_in_progress"
        reg.start_load_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_triggers_new_load(self) -> None:
        reg = _make_registry(loaded=False, loading=False)
        reg.start_load_async = AsyncMock(return_value=True)
        ex = QueueExecutor(reg)
        assert await ex.ensure_model_ready("test/model") == "loading_started"
        reg.start_load_async.assert_awaited_once_with("test/model", "cpu")

    @pytest.mark.asyncio
    async def test_start_load_already_running_returns_in_progress(self) -> None:
        reg = _make_registry(loaded=False, loading=False)
        reg.start_load_async = AsyncMock(return_value=False)  # already loading/loaded in another task
        ex = QueueExecutor(reg)
        assert await ex.ensure_model_ready("test/model") == "loading_in_progress"

    @pytest.mark.asyncio
    async def test_unknown_model_returns_retry_later(self) -> None:
        reg = _make_registry(loaded=False, loading=False)
        reg.start_load_async = AsyncMock(side_effect=KeyError("test/model"))
        ex = QueueExecutor(reg)
        assert await ex.ensure_model_ready("test/model") == "retry_later"

    @pytest.mark.asyncio
    async def test_permanent_failure_returns_terminal_failed(self) -> None:
        """#1786 fast-path: a PERMANENT load failure surfaces as the terminal
        ``failed`` state (not ``loading_in_progress``) so the sidecar
        dead-letters instead of re-driving forever.
        """
        from sie_server.core.load_errors import LoadErrorClass, LoadFailure

        reg = _make_registry(loaded=False, loading=False)
        reg.get_failure.return_value = LoadFailure(
            error_class=LoadErrorClass.GATED,
            message="repository is gated",
            attempts=1,
            last_attempt_ts=time.monotonic(),
            cooldown_s=None,  # permanent
        )
        ex = QueueExecutor(reg)
        assert await ex.ensure_model_ready("test/model") == "failed"
        # Terminal — must NOT try to (re)start a doomed load.
        reg.start_load_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_transient_failure_in_cooldown_is_retried_later(self) -> None:
        """A TRANSIENT in-cooldown failure is not terminal: the sidecar NAKs
        the item with a delay so it is redelivered, possibly to another
        worker, instead of dead-lettering it or holding it here.
        """
        from sie_server.core.load_errors import LoadErrorClass, LoadFailure

        reg = _make_registry(loaded=False, loading=False)
        reg.get_failure.return_value = LoadFailure(
            error_class=LoadErrorClass.OOM,
            message="cuda oom",
            attempts=1,
            last_attempt_ts=time.monotonic(),
            cooldown_s=30.0,  # transient
        )
        reg.start_load_async = AsyncMock(return_value=False)
        ex = QueueExecutor(reg)
        assert await ex.ensure_model_ready("test/model") == "retry_later"
        reg.start_load_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_transient_failure_past_its_cooldown_starts_a_new_load(self) -> None:
        from sie_server.core.load_errors import LoadErrorClass, LoadFailure

        reg = _make_registry(loaded=False, loading=False)
        reg.get_failure.return_value = LoadFailure(
            error_class=LoadErrorClass.NETWORK,
            message="HfHubHTTPError: 503",
            attempts=2,
            last_attempt_ts=time.monotonic() - 1000.0,
            cooldown_s=60.0,
        )
        reg.start_load_async = AsyncMock(return_value=True)
        ex = QueueExecutor(reg)
        assert await ex.ensure_model_ready("test/model") == "loading_started"
        reg.start_load_async.assert_awaited_once_with("test/model", "cpu")

    @pytest.mark.asyncio
    async def test_transient_failure_recorded_mid_start_is_retried_later(self) -> None:
        from sie_server.core.load_errors import LoadErrorClass, LoadFailure

        reg = _make_registry(loaded=False, loading=False)
        reg.get_failure.side_effect = [
            None,
            LoadFailure(
                error_class=LoadErrorClass.NETWORK,
                message="ConnectionError: reset",
                attempts=1,
                last_attempt_ts=time.monotonic(),
                cooldown_s=30.0,
            ),
        ]
        reg.start_load_async = AsyncMock(return_value=False)
        ex = QueueExecutor(reg)
        assert await ex.ensure_model_ready("test/model") == "retry_later"

    @pytest.mark.asyncio
    async def test_permanent_failure_recorded_mid_start_returns_failed(self) -> None:
        """A load that flips to a PERMANENT failure while ``start_load_async``
        runs (so it returns ``False``) is dead-lettered, not re-driven.
        """
        from sie_server.core.load_errors import LoadErrorClass, LoadFailure

        reg = _make_registry(loaded=False, loading=False)
        # Clean at the up-front check, permanent by the time start returns False.
        reg.get_failure.side_effect = [
            None,
            LoadFailure(
                error_class=LoadErrorClass.DEPENDENCY,
                message="missing dep",
                attempts=1,
                last_attempt_ts=time.monotonic(),
                cooldown_s=None,
            ),
        ]
        reg.start_load_async = AsyncMock(return_value=False)
        ex = QueueExecutor(reg)
        assert await ex.ensure_model_ready("test/model") == "failed"

    @pytest.mark.asyncio
    @patch("sie_server.core.model_loader.load_adapter")
    async def test_concurrent_sidecar_ready_loads_use_distinct_configured_devices(
        self,
        mock_load_adapter: MagicMock,
    ) -> None:
        """Concurrent sidecar-triggered loads serialize placement through the registry lock."""
        registry = ModelRegistry(device="cuda", devices=["cuda:0", "cuda:1"])
        registry.add_config(_make_config("model-a"))
        registry.add_config(_make_config("model-b"))

        adapters = [MagicMock(), MagicMock()]
        for adapter in adapters:
            adapter.aclose_client = None
            adapter.capabilities.outputs = ["dense"]
            adapter.memory_footprint.return_value = 1000
            adapter.requires_main_thread = False
        mock_load_adapter.side_effect = adapters

        with ExitStack() as stack:
            for manager in registry.memory_managers.values():
                stack.enter_context(patch.object(manager, "check_pressure", return_value=False))

            executor = QueueExecutor(registry)
            states = await asyncio.gather(
                executor.ensure_model_ready("model-a"),
                executor.ensure_model_ready("model-b"),
            )
            await _wait_until_loaded(registry, "model-a", "model-b")

        assert states == ["loading_started", "loading_started"]
        assert registry._loaded["model-a"].device == "cuda:0"
        assert registry._loaded["model-b"].device == "cuda:1"
        adapters[0].load.assert_called_once_with("cuda:0")
        adapters[1].load.assert_called_once_with("cuda:1")


class TestGetBatchBudget:
    """Per-model batch budget advertised to the Rust queue consumer via
    EnsureModelReadyResponse.
    """

    def test_returns_max_batch_requests_when_worker_has_batch_config(self) -> None:
        reg = _make_registry()
        worker = MagicMock()
        worker._batch_config = MagicMock(max_batch_requests=37)
        reg.get_worker.return_value = worker
        ex = QueueExecutor(reg)
        assert ex.get_batch_budget("test/model") == 37

    def test_returns_none_when_worker_missing(self) -> None:
        reg = _make_registry()
        reg.get_worker.return_value = None
        ex = QueueExecutor(reg)
        assert ex.get_batch_budget("test/model") is None

    def test_returns_none_when_worker_has_no_batch_config(self) -> None:
        reg = _make_registry()
        worker = object()  # no `_batch_config` attribute
        reg.get_worker.return_value = worker
        ex = QueueExecutor(reg)
        assert ex.get_batch_budget("test/model") is None

    def test_returns_none_when_registry_raises(self) -> None:
        reg = _make_registry()
        reg.get_worker.side_effect = KeyError("test/model")
        ex = QueueExecutor(reg)
        assert ex.get_batch_budget("test/model") is None

    def test_returns_none_when_budget_is_non_int(self) -> None:
        # Protect the wire: a misconfigured BatchConfig with a non-int
        # max_batch_requests should not leak a MagicMock / string / None
        # into the IPC response where msgspec would choke on it.
        reg = _make_registry()
        worker = MagicMock()
        worker._batch_config = MagicMock(max_batch_requests="64")  # str, not int
        reg.get_worker.return_value = worker
        ex = QueueExecutor(reg)
        assert ex.get_batch_budget("test/model") is None

    def test_returns_none_when_budget_is_non_positive(self) -> None:
        reg = _make_registry()
        worker = MagicMock()
        worker._batch_config = MagicMock(max_batch_requests=0)
        reg.get_worker.return_value = worker
        ex = QueueExecutor(reg)
        assert ex.get_batch_budget("test/model") is None


class TestGetMaxBatchTokens:
    """Per-model batch cost budget advertised to the worker-sidecar via
    EnsureModelReadyResponse.
    """

    def test_returns_the_profile_budget_from_the_worker_config(self) -> None:
        reg = _make_registry()
        worker = MagicMock()
        worker.config = WorkerConfig(max_batch_tokens=720_000)
        reg.get_worker.return_value = worker
        ex = QueueExecutor(reg)
        assert ex.get_max_batch_tokens("test/model") == 720_000

    def test_ignores_the_adaptive_batch_config_cost(self) -> None:
        # The direct-path adaptive controller rewrites
        # ``_batch_config.max_batch_cost`` (aliased as ``max_batch_tokens``) in
        # place as it steps; the advertised budget must stay the profile value.
        reg = _make_registry()
        worker = MagicMock()
        worker.config = WorkerConfig(max_batch_tokens=720_000)
        worker._batch_config = BatchConfig(max_batch_tokens=720_000)
        worker._batch_config.max_batch_cost = 180_000
        reg.get_worker.return_value = worker
        ex = QueueExecutor(reg)
        assert worker._batch_config.max_batch_tokens == 180_000
        assert ex.get_max_batch_tokens("test/model") == 720_000

    def test_returns_none_when_worker_missing(self) -> None:
        reg = _make_registry()
        reg.get_worker.return_value = None
        ex = QueueExecutor(reg)
        assert ex.get_max_batch_tokens("test/model") is None

    def test_returns_none_when_worker_has_no_config(self) -> None:
        reg = _make_registry()
        reg.get_worker.return_value = object()  # no `config` attribute
        ex = QueueExecutor(reg)
        assert ex.get_max_batch_tokens("test/model") is None

    def test_returns_none_when_registry_raises(self) -> None:
        reg = _make_registry()
        reg.get_worker.side_effect = KeyError("test/model")
        ex = QueueExecutor(reg)
        assert ex.get_max_batch_tokens("test/model") is None

    @pytest.mark.parametrize("budget", ["720000", True, 0, -1, 720_000.0, None])
    def test_returns_none_for_a_non_positive_or_non_int_budget(self, budget: object) -> None:
        # Protect the wire: only a positive int reaches the IPC response.
        reg = _make_registry()
        worker = MagicMock()
        worker.config = MagicMock(max_batch_tokens=budget)
        reg.get_worker.return_value = worker
        ex = QueueExecutor(reg)
        assert ex.get_max_batch_tokens("test/model") is None


class TestGetAdaptiveBatching:
    """Per-model profile adaptive-batching overrides advertised to the
    worker-sidecar via EnsureModelReadyResponse (#1135).
    """

    def test_returns_only_the_fields_the_profile_sets(self) -> None:
        reg = _make_registry()
        worker = MagicMock()
        worker.config = WorkerConfig(
            adaptive_batching_profile=ProfileAdaptiveBatching(target_p50_ms=123.0, min_wait_ms=7.0)
        )
        reg.get_worker.return_value = worker
        ex = QueueExecutor(reg)

        overrides = ex.get_adaptive_batching("test/model")

        assert overrides is not None
        assert overrides.target_p50_ms == 123.0
        assert overrides.min_wait_ms == 7.0
        assert overrides.enabled is None
        assert overrides.max_wait_ms is None
        assert overrides.gain is None

    def test_returns_none_when_profile_sets_nothing(self) -> None:
        reg = _make_registry()
        worker = MagicMock()
        worker.config = WorkerConfig()
        reg.get_worker.return_value = worker
        ex = QueueExecutor(reg)
        assert ex.get_adaptive_batching("test/model") is None

    def test_returns_none_when_profile_block_is_all_none(self) -> None:
        reg = _make_registry()
        worker = MagicMock()
        worker.config = WorkerConfig(adaptive_batching_profile=ProfileAdaptiveBatching())
        reg.get_worker.return_value = worker
        ex = QueueExecutor(reg)
        assert ex.get_adaptive_batching("test/model") is None

    def test_returns_none_when_worker_config_carries_no_profile_block(self) -> None:
        # A worker whose config is not a WorkerConfig must not put arbitrary
        # objects into the EnsureModelReady response, which the IPC encoder rejects.
        reg = _make_registry()
        reg.get_worker.return_value = MagicMock()
        ex = QueueExecutor(reg)
        assert ex.get_adaptive_batching("test/model") is None

    def test_returns_none_when_worker_missing_or_registry_raises(self) -> None:
        reg = _make_registry()
        reg.get_worker.return_value = None
        ex = QueueExecutor(reg)
        assert ex.get_adaptive_batching("test/model") is None

        reg.get_worker.side_effect = KeyError("test/model")
        assert ex.get_adaptive_batching("test/model") is None


# -----------------------------------------------------------------------------
# process_encode_batch
# -----------------------------------------------------------------------------


class TestProcessEncodeBatch:
    @pytest.mark.asyncio
    async def test_single_item_publish_and_ack(self) -> None:
        reg = _make_registry()
        ex = QueueExecutor(reg)

        fake_outputs = [{"dense": [0.1, 0.2]}]
        fake_timing = RequestTiming()

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new_callable=AsyncMock,
            return_value=(fake_outputs, fake_timing),
        ) as mock_encode:
            outcome = await ex.process_encode_batch(
                ProcessEncodeBatchRequest(model_id="test/model", items=[_encode_item()])
            )

        assert len(outcome.outcomes) == 1
        item = outcome.outcomes[0]
        assert item.disposition == "publish_and_ack"
        assert item.result_msgpack is not None
        inner = msgpack.unpackb(item.result_msgpack, raw=False)
        assert inner == {"dense": [0.1, 0.2]}
        mock_encode.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_overly_deep_output_schema_is_isolated_as_invalid_input(self) -> None:
        reg = _make_registry()
        worker = AsyncMock()
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(WorkerResult(output=ExtractOutput(entities=[[]]), timing=RequestTiming()))
        worker.submit_extract_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)
        schema: dict = {"type": "string"}
        for _ in range(400):
            schema = {"type": "object", "properties": {"a": schema}}
        deep = _extract_item(wiid="deep.0")
        deep.output_schema = schema

        outcome = await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(model_id="test/model", items=[deep, _extract_item(wiid="ok.0")])
        )

        by_id = {item.work_item_id: item for item in outcome.outcomes}
        assert by_id["deep.0"].disposition == "publish_error_and_ack"
        assert by_id["deep.0"].error_code == "INVALID_INPUT"
        assert by_id["ok.0"].disposition == "publish_and_ack"
        submitted = worker.submit_extract_preformed_batch.await_args.args[0]
        assert [request.output_schema for request in submitted] == [None]

    @pytest.mark.asyncio
    async def test_too_many_labels_is_isolated_as_invalid_input(self) -> None:
        reg = _make_registry()
        worker = AsyncMock()
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(WorkerResult(output=ExtractOutput(entities=[[]]), timing=RequestTiming()))
        worker.submit_extract_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)
        over = _extract_item(wiid="over.0")
        over.labels = [f"label {index}" for index in range(MAX_EXTRACT_LABELS + 1)]
        at_limit = _extract_item(wiid="limit.0")
        at_limit.labels = [f"label {index}" for index in range(MAX_EXTRACT_LABELS)]

        outcome = await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(model_id="test/model", items=[over, at_limit])
        )

        by_id = {item.work_item_id: item for item in outcome.outcomes}
        assert by_id["over.0"].disposition == "publish_error_and_ack"
        assert by_id["over.0"].error_code == "INVALID_INPUT"
        assert by_id["limit.0"].disposition == "publish_and_ack"
        submitted = worker.submit_extract_preformed_batch.await_args.args[0]
        assert [len(request.labels) for request in submitted] == [MAX_EXTRACT_LABELS]

    @pytest.mark.asyncio
    async def test_malformed_item_isolated_as_invalid_input(self) -> None:
        """A typed-decode failure on one item in a sub-group is isolated as an
        INVALID_INPUT outcome; the valid item in the same group still runs.
        Regression for #1537 (queue path bypassed Item validation).
        """
        reg = _make_registry()
        ex = QueueExecutor(reg)

        async def fake_run_encode(**kwargs):
            n = len(kwargs["items"])
            return [{"dense": [0.0]} for _ in range(n)], RequestTiming()

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new=AsyncMock(side_effect=fake_run_encode),
        ) as mock_encode:
            outcome = await ex.process_encode_batch(
                ProcessEncodeBatchRequest(
                    model_id="test/model",
                    items=[
                        _encode_item(wiid="req-1.0", item={"text": "ok"}, item_index=0),
                        # text must be str | None — an int is rejected at the seam.
                        _encode_item(wiid="req-1.1", item={"text": 123}, item_index=1),
                    ],
                )
            )

        by_id = {o.work_item_id: o for o in outcome.outcomes}
        assert by_id["req-1.0"].disposition == "publish_and_ack"
        assert by_id["req-1.1"].disposition == "publish_error_and_ack"
        assert by_id["req-1.1"].error_code == "INVALID_INPUT"
        # The malformed item never reached inference; only the valid one did.
        mock_encode.assert_awaited_once()
        assert len(mock_encode.await_args.kwargs["items"]) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [{"id": "no-text"}, {"images": [{"data": b"image-bytes"}]}])
    async def test_item_without_text_fails_alone_on_a_text_model(self, bad: dict) -> None:
        def encode(items, output_types, **kwargs) -> EncodeOutput:
            texts = extract_texts(items, None, is_query=False, query_template=None, doc_template=None)
            return EncodeOutput(dense=np.zeros((len(texts), 768), dtype=np.float32), batch_size=len(texts))

        reg = _make_registry()
        reg.get.return_value.encode.side_effect = encode
        reg.preprocessor_registry.has_preprocessor.return_value = False
        reg.postprocessor_registry.transform_sync.return_value = 0.0

        outcome = await QueueExecutor(reg).process_encode_batch(
            ProcessEncodeBatchRequest(
                model_id="test/model",
                items=[
                    _encode_item(wiid="ok.0", output_types=["dense"]),
                    _encode_item(wiid="bad.0", item=bad, output_types=["dense"]),
                ],
            )
        )

        by_id = {item.work_item_id: item for item in outcome.outcomes}
        assert by_id["ok.0"].disposition == "publish_and_ack"
        assert by_id["bad.0"].disposition == "publish_error_and_ack"
        assert by_id["bad.0"].error_code == "INVALID_INPUT"

    @pytest.mark.asyncio
    async def test_item_over_the_text_cap_is_isolated_as_invalid_input(self) -> None:
        """An item over the per-item text bound fails alone with INVALID_INPUT,
        naming its place in the request, before anything tokenizes it. A sibling
        at the bound still runs, and the rejected item reports no units.
        """
        reg = _make_registry()

        async def fake_run_encode(**kwargs):
            return [{"dense": [0.0]} for _ in kwargs["items"]], RequestTiming()

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new=AsyncMock(side_effect=fake_run_encode),
        ) as mock_encode:
            outcome = await QueueExecutor(reg).process_encode_batch(
                ProcessEncodeBatchRequest(
                    model_id="test/model",
                    items=[
                        _encode_item(wiid="req-1.0", item={"text": "x" * MAX_ITEM_TEXT_BYTES}, item_index=0),
                        # Two bytes per character: over the bound in bytes, not in characters.
                        _encode_item(wiid="req-1.1", item={"text": "é" * (MAX_ITEM_TEXT_BYTES // 2 + 1)}, item_index=1),
                    ],
                )
            )

        by_id = {o.work_item_id: o for o in outcome.outcomes}
        assert by_id["req-1.0"].disposition == "publish_and_ack"
        rejected = by_id["req-1.1"]
        assert rejected.disposition == "publish_error_and_ack"
        assert rejected.error_code == "INVALID_INPUT"
        assert rejected.error == f"Field 'items[1]' must hold at most {MAX_ITEM_TEXT_BYTES} bytes of UTF-8 text"
        assert rejected.units is None
        mock_encode.assert_awaited_once()
        (encoded,) = mock_encode.await_args.kwargs["items"]
        assert len(encoded.text) == MAX_ITEM_TEXT_BYTES

    @pytest.mark.asyncio
    async def test_metadata_msgspec_cannot_encode_is_still_measured(self) -> None:
        """IPC frames are decoded with ``msgpack.unpackb``, which leaves a timestamp
        extension as ``msgpack.Timestamp``. Measuring it must not raise and fail
        the whole batch; the item is encoded as before.
        """
        reg = _make_registry()
        frame = msgpack.packb({"text": "hi", "metadata": {"at": msgpack.Timestamp(1, 0)}}, datetime=False)
        item = msgpack.unpackb(frame, raw=False)

        async def fake_run_encode(**kwargs):
            return [{"dense": [0.0]} for _ in kwargs["items"]], RequestTiming()

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new=AsyncMock(side_effect=fake_run_encode),
        ):
            outcome = await QueueExecutor(reg).process_encode_batch(
                ProcessEncodeBatchRequest(model_id="test/model", items=[_encode_item(item=item)])
            )

        assert outcome.outcomes[0].disposition == "publish_and_ack"

    @pytest.mark.asyncio
    async def test_merges_profile_runtime_options_into_adapter_call(self) -> None:
        """Regression for #1489: the cluster worker path must merge the model
        profile's ``adapter_options.runtime`` defaults (query_template,
        default_instruction, …) into the options the adapter sees — the Rust
        gateway publishes only raw SDK options, so the worker has to do the
        merge that ``api.encode`` does for the single-server path.
        """
        config = ModelConfig.model_validate(
            {
                "sie_id": "test/instruct-embedder",
                "hf_id": "test/instruct-embedder",
                "inputs": {"text": True},
                "tasks": {"encode": {"dense": {"dim": 8}}},
                "max_sequence_length": 512,
                "profiles": {
                    "default": {
                        "max_batch_tokens": 8192,
                        "adapter_path": "sie_server.adapters.sglang.embedding:SGLangEmbeddingAdapter",
                        "adapter_options": {
                            "runtime": {
                                "query_template": "Instruct: {instruction}\nQuery: {text}",
                                "default_instruction": "Given a query, retrieve relevant passages",
                                "normalize": True,
                            },
                        },
                    },
                },
            }
        )
        reg = _make_registry()
        reg.get_config.return_value = config
        ex = QueueExecutor(reg)

        captured: dict = {}

        async def fake_run_encode(**kwargs):
            captured.update(kwargs["options"])
            n = len(kwargs["items"])
            return [{"dense": [0.0]} for _ in range(n)], RequestTiming()

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new=AsyncMock(side_effect=fake_run_encode),
        ):
            outcome = await ex.process_encode_batch(
                ProcessEncodeBatchRequest(
                    model_id="test/model",
                    items=[_encode_item(options={"is_query": True})],
                )
            )

        assert outcome.outcomes[0].disposition == "publish_and_ack"
        # The adapter must receive the profile's runtime template + instruction,
        # not just the raw {"is_query": True} the SDK sent.
        assert captured["query_template"] == "Instruct: {instruction}\nQuery: {text}"
        assert captured["default_instruction"] == "Given a query, retrieve relevant passages"
        assert captured["normalize"] is True
        assert captured["is_query"] is True

    @pytest.mark.asyncio
    async def test_merges_non_default_profile_runtime_from_options(self) -> None:
        """A queued request selects its profile via options["profile"] (the gateway
        forwards raw SDK options; the wire profile_id is a hardcoded routing
        placeholder), so the worker must resolve that profile's runtime defaults.
        """
        config = ModelConfig.model_validate(
            {
                "sie_id": "test/multi-profile-embedder",
                "hf_id": "test/multi-profile-embedder",
                "inputs": {"text": True},
                "tasks": {"encode": {"dense": {"dim": 8}}},
                "max_sequence_length": 512,
                "profiles": {
                    "default": {
                        "max_batch_tokens": 8192,
                        "adapter_path": "sie_server.adapters.sglang.embedding:SGLangEmbeddingAdapter",
                        "adapter_options": {"runtime": {"query_template": "default: {text}"}},
                    },
                    "fast": {
                        "max_batch_tokens": 8192,
                        "adapter_path": "sie_server.adapters.sglang.embedding:SGLangEmbeddingAdapter",
                        "adapter_options": {"runtime": {"query_template": "fast: {text}"}},
                    },
                },
            }
        )
        reg = _make_registry()
        reg.get_config.return_value = config
        ex = QueueExecutor(reg)

        captured: dict = {}

        async def fake_run_encode(**kwargs):
            captured.update(kwargs["options"])
            return [{"dense": [0.0]} for _ in kwargs["items"]], RequestTiming()

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new=AsyncMock(side_effect=fake_run_encode),
        ):
            await ex.process_encode_batch(
                ProcessEncodeBatchRequest(
                    model_id="test/model",
                    items=[_encode_item(options={"is_query": True, "profile": "fast"})],
                )
            )

        # The non-default profile's runtime wins, and "profile" is consumed.
        assert captured["query_template"] == "fast: {text}"
        assert "profile" not in captured

    @pytest.mark.asyncio
    async def test_profile_default_output_types_applied(self) -> None:
        """Regression for dade77d64: a profile whose runtime declares an
        ``output_types`` default must resolve on the managed path exactly as
        OSS ``api.encode`` does (profile > request > default).

        Mirrors the ``bge-m3:sparse`` synthetic variant — its promoted
        "default" profile carries ``output_types: [sparse]``. A queued request
        with NO request-level output_types must reach the engine as
        ``["sparse"]`` and be served as sparse, not silently fall back to
        dense-only (the managed path dropped the profile default).
        """
        config = ModelConfig.model_validate(
            {
                "sie_id": "test/bge-m3:sparse",
                "hf_id": "test/bge-m3",
                "inputs": {"text": True},
                "tasks": {"encode": {"dense": {"dim": 8}, "sparse": {"dim": 250002}}},
                "max_sequence_length": 512,
                "profiles": {
                    "default": {
                        "max_batch_tokens": 8192,
                        "adapter_path": "sie_server.adapters.bge_m3_flash:BGEM3FlashAdapter",
                        "adapter_options": {
                            "runtime": {"pooling": "cls", "normalize": True, "output_types": ["sparse"]},
                        },
                    },
                },
            }
        )
        reg = _make_registry()
        reg.get_config.return_value = config
        ex = QueueExecutor(reg)

        observed: list[list[str]] = []

        async def fake_run_encode(**kwargs):
            observed.append(kwargs["output_types"])
            sparse = {
                "sparse": {
                    "indices": np.array([1, 2], dtype=np.int32),
                    "values": np.array([0.5, 0.25], dtype=np.float32),
                }
            }
            return [sparse for _ in kwargs["items"]], RequestTiming()

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new=AsyncMock(side_effect=fake_run_encode),
        ):
            outcome = await ex.process_encode_batch(
                ProcessEncodeBatchRequest(
                    model_id="test/bge-m3:sparse",
                    items=[_encode_item(options=None)],  # no request-level output_types
                )
            )

        # Engine received the profile's head, not the ["dense"] fallback...
        assert observed == [["sparse"]]
        # ...and the item is served as sparse.
        assert outcome.outcomes[0].disposition == "publish_and_ack"
        assert outcome.outcomes[0].raw_output is not None
        assert outcome.outcomes[0].raw_output.sparse is not None

    @pytest.mark.parametrize(
        ("model_file", "route"),
        [
            (
                "nvidia__llama-nemoretriever-colembed-3b-v1.yaml",
                "nvidia/llama-nemoretriever-colembed-3b-v1:muvera",
            ),
            ("nvidia__nemotron-colembed-vl-4b-v2.yaml", "nvidia/nemotron-colembed-vl-4b-v2:muvera"),
            ("vidore__colpali-v1.3-hf.yaml", "vidore/colpali-v1.3-hf:muvera"),
        ],
    )
    @pytest.mark.asyncio
    async def test_multimodal_muvera_route_translates_managed_adapter_output(
        self,
        model_file: str,
        route: str,
    ) -> None:
        """Canonical multimodal routes authorize dense while adapters emit multivectors."""
        config = _load_profile_variant(model_file, route)
        assert config.inputs.image is True
        assert config.synthetic_profile_variant_source is not None
        reg = _make_registry()
        reg.get_config.return_value = config
        ex = QueueExecutor(reg)

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new_callable=AsyncMock,
            return_value=([{"dense": [0.1, 0.2]}], RequestTiming()),
        ) as mock_encode:
            outcome = await ex.process_encode_batch(ProcessEncodeBatchRequest(model_id=route, items=[_encode_item()]))

        call = mock_encode.await_args.kwargs
        assert call["model"] == route
        assert call["output_types"] == ["multivector"]
        assert call["response_output_types"] == ["dense"]
        assert outcome.outcomes[0].disposition == "publish_and_ack"
        assert outcome.outcomes[0].result_msgpack is not None
        assert msgpack.unpackb(outcome.outcomes[0].result_msgpack, raw=False) == {"dense": [0.1, 0.2]}

    @pytest.mark.parametrize(
        ("model_file", "route"),
        [
            ("topk-io__Iso-ModernColBERT.yaml", "topk-io/Iso-ModernColBERT:smve"),
            ("topk-io__topk-embed-v1-small.yaml", "topk-io/topk-embed-v1-small:smve"),
            ("topk-io__topk-embed-v1-xsmall.yaml", "topk-io/topk-embed-v1-xsmall:smve"),
        ],
    )
    @pytest.mark.asyncio
    async def test_smve_route_translates_managed_adapter_output(self, model_file: str, route: str) -> None:
        """SMVE routes authorize sparse while adapters emit multivectors."""
        config = _load_profile_variant(model_file, route)
        assert config.synthetic_profile_variant_source is not None
        reg = _make_registry()
        reg.get_config.return_value = config
        ex = QueueExecutor(reg)
        sparse = {"sparse": {"indices": [3, 9], "values": [0.5, 0.25]}}

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new_callable=AsyncMock,
            return_value=([sparse], RequestTiming()),
        ) as mock_encode:
            outcome = await ex.process_encode_batch(ProcessEncodeBatchRequest(model_id=route, items=[_encode_item()]))

        call = mock_encode.await_args.kwargs
        assert call["model"] == route
        assert call["output_types"] == ["multivector"]
        assert call["response_output_types"] == ["sparse"]
        assert outcome.outcomes[0].disposition == "publish_and_ack"
        assert outcome.outcomes[0].result_msgpack is not None
        # The queue path re-encodes the sparse vector in its wire format.
        assert set(msgpack.unpackb(outcome.outcomes[0].result_msgpack, raw=False)) == {"sparse"}

    @pytest.mark.asyncio
    async def test_request_options_cannot_self_authorize_managed_output(self) -> None:
        """Caller options cannot expand the managed route's output allowlist."""
        config = ModelConfig(
            sie_id="test/colbert",
            hf_id="test/colbert",
            tasks=Tasks(encode=EncodeTask(multivector=EmbeddingDim(dim=8))),
            profiles={
                "default": ProfileConfig(
                    adapter_path="sie_server.adapters.colbert:ColBERTAdapter",
                    max_batch_tokens=8192,
                )
            },
        )
        reg = _make_registry()
        reg.get_config.return_value = config
        ex = QueueExecutor(reg)

        outcome = await ex.process_encode_batch(
            ProcessEncodeBatchRequest(
                model_id="test/colbert",
                items=[_encode_item(options={"muvera": {}, "output_types": ["dense"]})],
            )
        )

        assert outcome.outcomes[0].disposition == "publish_error_and_ack"
        assert outcome.outcomes[0].error_code == "INVALID_INPUT"
        assert "dense" in (outcome.outcomes[0].error or "")

    @pytest.mark.parametrize("output_types", ["dense", [], [{}], ["score"], [1]])
    @pytest.mark.asyncio
    async def test_managed_output_types_reject_malformed_values(self, output_types: object) -> None:
        outcome = await QueueExecutor(_make_registry()).process_encode_batch(
            ProcessEncodeBatchRequest(
                model_id="test/model",
                items=[_encode_item(options={"output_types": output_types})],
            )
        )

        assert outcome.outcomes[0].disposition == "publish_error_and_ack"
        assert outcome.outcomes[0].error_code == "INVALID_INPUT"

    @pytest.mark.parametrize("output_types", [[], ["score"]])
    @pytest.mark.asyncio
    async def test_managed_top_level_output_types_fail_closed(self, output_types: list[str]) -> None:
        outcome = await QueueExecutor(_make_registry()).process_encode_batch(
            ProcessEncodeBatchRequest(
                model_id="test/model",
                items=[_encode_item(output_types=output_types)],
            )
        )

        assert outcome.outcomes[0].disposition == "publish_error_and_ack"
        assert outcome.outcomes[0].error_code == "INVALID_INPUT"

    @pytest.mark.parametrize("profile", ["", " ", [], {}, 0, False, ["default"], {"name": "default"}])
    @pytest.mark.asyncio
    async def test_managed_profile_selector_rejects_malformed_values(self, profile: object) -> None:
        outcome = await QueueExecutor(_make_registry()).process_encode_batch(
            ProcessEncodeBatchRequest(
                model_id="test/model",
                items=[_encode_item(options={"profile": profile})],
            )
        )

        assert outcome.outcomes[0].disposition == "publish_error_and_ack"
        assert outcome.outcomes[0].error_code == "INVALID_INPUT"

    @pytest.mark.asyncio
    async def test_managed_unknown_profile_is_invalid_input(self) -> None:
        outcome = await QueueExecutor(_make_registry()).process_encode_batch(
            ProcessEncodeBatchRequest(
                model_id="test/model",
                items=[_encode_item(options={"profile": "missing"})],
            )
        )

        assert outcome.outcomes[0].disposition == "publish_error_and_ack"
        assert outcome.outcomes[0].error_code == "INVALID_INPUT"

    @pytest.mark.parametrize("key", ["lora_adapter", "lora", "lora_id"])
    @pytest.mark.asyncio
    async def test_an_undeclared_lora_is_an_invalid_request(self, key: str) -> None:
        reg = _make_registry()
        outcome = await QueueExecutor(reg).process_encode_batch(
            ProcessEncodeBatchRequest(
                model_id="test/model",
                items=[_encode_item(options={key: "attacker/lora"})],
            )
        )

        assert outcome.outcomes[0].disposition == "publish_error_and_ack"
        assert outcome.outcomes[0].error_code == "invalid_request"
        reg.ensure_lora_loaded_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_muvera_profile_translates_managed_adapter_output(self) -> None:
        """Managed queue requests must use the same MuVERA contract as HTTP."""
        config = ModelConfig.model_validate(
            {
                "sie_id": "test/colbert:muvera",
                "hf_id": "test/colbert",
                "inputs": {"text": True},
                "tasks": {"encode": {"multivector": {"dim": 8}}},
                "profiles": {
                    "default": {
                        "max_batch_tokens": 8192,
                        "adapter_path": "sie_server.adapters.colbert:ColBERTAdapter",
                        "adapter_options": {
                            "runtime": {"muvera": {}, "output_types": ["dense"]},
                        },
                    },
                },
            }
        )
        reg = _make_registry()
        reg.get_config.return_value = config
        ex = QueueExecutor(reg)

        fake_timing = RequestTiming()
        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new_callable=AsyncMock,
            return_value=([{"dense": [0.1, 0.2]}], fake_timing),
        ) as mock_encode:
            outcome = await ex.process_encode_batch(
                ProcessEncodeBatchRequest(model_id="test/colbert:muvera", items=[_encode_item()])
            )

        call = mock_encode.await_args.kwargs
        assert call["output_types"] == ["multivector"]
        assert call["response_output_types"] == ["dense"]
        assert outcome.outcomes[0].disposition == "publish_and_ack"
        assert outcome.outcomes[0].result_msgpack is not None
        assert msgpack.unpackb(outcome.outcomes[0].result_msgpack, raw=False) == {"dense": [0.1, 0.2]}

    @pytest.mark.asyncio
    async def test_request_output_types_and_base_default_unchanged(self) -> None:
        """The profile-default fix must not over-reach: with NO profile-level
        ``output_types`` default, the managed path keeps OSS ``request >
        default`` — an explicit request output_types is honoured, an absent one
        falls back to ``["dense"]``.
        """
        config = ModelConfig.model_validate(
            {
                "sie_id": "test/plain-embedder",
                "hf_id": "test/plain-embedder",
                "inputs": {"text": True},
                "tasks": {"encode": {"dense": {"dim": 8}, "multivector": {"dim": 8}}},
                "max_sequence_length": 512,
                "profiles": {
                    "default": {
                        "max_batch_tokens": 8192,
                        "adapter_path": "sie_server.adapters.bge_m3_flash:BGEM3FlashAdapter",
                        "adapter_options": {"runtime": {"pooling": "cls", "normalize": True}},
                    },
                },
            }
        )
        reg = _make_registry()
        reg.get_config.return_value = config
        ex = QueueExecutor(reg)

        observed: list[tuple[str, ...]] = []

        async def fake_run_encode(**kwargs):
            observed.append(tuple(kwargs["output_types"]))
            return [{"dense": [0.0]} for _ in kwargs["items"]], RequestTiming()

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new=AsyncMock(side_effect=fake_run_encode),
        ):
            await ex.process_encode_batch(
                ProcessEncodeBatchRequest(
                    model_id="test/plain-embedder",
                    items=[
                        # Explicit request output_types -> honoured (not clobbered).
                        _encode_item(wiid="a.0", output_types=["multivector"], item_index=0),
                        # No request output_types -> base ["dense"] default.
                        _encode_item(wiid="b.0", output_types=None, item_index=1),
                    ],
                )
            )

        assert sorted(observed) == [("dense",), ("multivector",)]

    @pytest.mark.asyncio
    async def test_model_evicted_naks_all(self) -> None:
        reg = _make_registry()
        reg.get_config.side_effect = KeyError("test/model")
        ex = QueueExecutor(reg)

        outcome = await ex.process_encode_batch(
            ProcessEncodeBatchRequest(
                model_id="test/model",
                items=[_encode_item(wiid="a.0"), _encode_item(wiid="b.0", item_index=1)],
            )
        )
        assert len(outcome.outcomes) == 2
        assert all(o.disposition == "nak_retry" for o in outcome.outcomes)
        assert all((o.nak_delay_ms or 0) > 0 for o in outcome.outcomes)

    @pytest.mark.asyncio
    async def test_pipeline_exception_error_outcome(self) -> None:
        reg = _make_registry()
        ex = QueueExecutor(reg)

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new_callable=AsyncMock,
            side_effect=RuntimeError("boom"),
        ):
            outcome = await ex.process_encode_batch(
                ProcessEncodeBatchRequest(model_id="test/model", items=[_encode_item()])
            )

        assert len(outcome.outcomes) == 1
        assert outcome.outcomes[0].disposition == "publish_error_and_ack"
        # Pin the literal lowercase wire value on purpose (not the
        # _INFERENCE_ERROR_CODE constant): this guards the sidecar↔gateway
        # contract so a change to the constant surfaces as a failure here.
        assert outcome.outcomes[0].error_code == "inference_error"
        assert "boom" in (outcome.outcomes[0].error or "")

    @pytest.mark.asyncio
    async def test_pipeline_oom_naks_without_publishing_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SIE_OOM_NAK_DELAY_S", "11.0")
        reg = _make_registry()
        ex = QueueExecutor(reg)

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new_callable=AsyncMock,
            side_effect=RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB"),
        ):
            outcome = await ex.process_encode_batch(
                ProcessEncodeBatchRequest(model_id="test/model", items=[_encode_item()])
            )

        assert len(outcome.outcomes) == 1
        assert outcome.outcomes[0].disposition == "nak_retry"
        assert outcome.outcomes[0].nak_delay_ms == 11_000
        assert outcome.outcomes[0].error_code is None
        assert outcome.outcomes[0].error is None

    @pytest.mark.asyncio
    async def test_heterogeneous_batch_groups_by_params(self) -> None:
        """Items with different (output_types, instruction, is_query, options) run as separate sub-batches."""
        reg = _make_registry()
        ex = QueueExecutor(reg)

        call_count = 0
        observed_output_types: list[list[str]] = []

        async def fake_run_encode(**kwargs):
            nonlocal call_count
            call_count += 1
            observed_output_types.append(kwargs["output_types"])
            n = len(kwargs["items"])
            return [{"dense": [float(call_count)]} for _ in range(n)], RequestTiming()

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new=AsyncMock(side_effect=fake_run_encode),
        ):
            outcome = await ex.process_encode_batch(
                ProcessEncodeBatchRequest(
                    model_id="test/model",
                    items=[
                        _encode_item(wiid="a.0", output_types=["dense"]),
                        _encode_item(wiid="b.0", output_types=["dense"], item_index=1),
                        _encode_item(wiid="c.0", output_types=["sparse"], item_index=2),
                    ],
                )
            )

        assert call_count == 2
        assert sorted([tuple(ot) for ot in observed_output_types]) == [("dense",), ("sparse",)]
        assert len(outcome.outcomes) == 3
        assert all(o.disposition == "publish_and_ack" for o in outcome.outcomes)
        # Outcomes preserve input order regardless of grouping.
        assert [o.work_item_id for o in outcome.outcomes] == ["a.0", "b.0", "c.0"]

    @pytest.mark.asyncio
    async def test_output_ordering_matches_input(self) -> None:
        reg = _make_registry()
        ex = QueueExecutor(reg)

        fake_outputs = [{"dense": [float(i)]} for i in range(3)]
        fake_timing = RequestTiming()

        with patch(
            "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
            new_callable=AsyncMock,
            return_value=(fake_outputs, fake_timing),
        ):
            outcome = await ex.process_encode_batch(
                ProcessEncodeBatchRequest(
                    model_id="test/model",
                    items=[
                        _encode_item(wiid="a.0", item_index=0),
                        _encode_item(wiid="b.0", item_index=1),
                        _encode_item(wiid="c.0", item_index=2),
                    ],
                )
            )

        assert [o.work_item_id for o in outcome.outcomes] == ["a.0", "b.0", "c.0"]


# -----------------------------------------------------------------------------
# process_score_batch
# -----------------------------------------------------------------------------


class TestProcessScoreBatch:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", ["lora_adapter", "lora", "lora_id"])
    @pytest.mark.parametrize("supports_lora", [True, False])
    @pytest.mark.parametrize("default_style", ["served", "source", "alias_and_source"])
    async def test_real_worker_preserves_authorized_lora_and_isolates_rejections(
        self, supports_lora: bool, default_style: str, key: str
    ) -> None:
        reg = _make_registry()
        config_data = _runtime_profile_config().model_dump()
        options = config_data["profiles"]["tuned"]["adapter_options"]
        runtime = options["runtime"]
        if default_style == "source":
            runtime["lora_id"] = runtime.pop("lora")
        elif default_style == "alias_and_source":
            runtime["lora_id"] = "org/profile-lora"
            options["loadtime"]["lora_paths"] = {
                "profile-lora": {"id": "org/profile-lora", "revision": "a" * 40},
                "request-lora": "request-lora",
            }
        reg.get_config.return_value = ModelConfig.model_validate(config_data)
        adapter = MagicMock()
        adapter.supports_lora.return_value = supports_lora
        adapter.lora_capability.return_value = adapter if supports_lora else None
        adapter.max_concurrent_dispatch.return_value = 4
        active: list[str | None] = [None]

        def select(lora: str | None) -> None:
            active[0] = lora

        def score(queries, items, **kwargs) -> ScoreOutput:
            value = {None: 0.0, "profile-lora": 1.0, "request-lora": 2.0}[active[0]]
            return ScoreOutput(scores=np.full(len(items), value, dtype=np.float32))

        adapter.set_active_lora.side_effect = select
        adapter.score_pairs.side_effect = score
        reg.get.return_value = adapter
        worker = ModelWorker(adapter)
        reg.start_worker = AsyncMock(return_value=worker)
        await worker.start()
        try:
            outcome = await QueueExecutor(reg).process_score_batch(
                ProcessScoreBatchRequest(
                    model_id="test/model",
                    items=[
                        _score_item(wiid="profile.0", options={"profile": "tuned"}),
                        _score_item(wiid="request.0", options={"profile": "tuned", key: "request-lora"}),
                        _score_item(wiid="base.0"),
                        _score_item(wiid="reset.0", options={"profile": "tuned", key: None}),
                        _score_item(wiid="profile-again.0", options={"profile": "tuned"}),
                        _score_item(wiid="undeclared.0", options={"profile": "tuned", "lora": "untrusted"}),
                        _score_item(
                            wiid="conflicting.0",
                            options={"profile": "tuned", "lora": "profile-lora", "lora_id": "org/profile-lora"},
                        ),
                    ],
                )
            )
        finally:
            await worker.stop()

        by_id = {item.work_item_id: item for item in outcome.outcomes}
        for wiid, expected in (("profile.0", 1.0), ("request.0", 2.0), ("profile-again.0", 1.0)):
            if supports_lora:
                assert by_id[wiid].disposition == "publish_and_ack"
                assert by_id[wiid].raw_output.score.scores == [expected]
            else:
                assert by_id[wiid].error_code == "invalid_request"
                assert "does not support LoRA scoring" in by_id[wiid].error
        for wiid in ("base.0", "reset.0"):
            assert by_id[wiid].disposition == "publish_and_ack"
            assert by_id[wiid].raw_output.score.scores == [0.0]
        assert by_id["undeclared.0"].error_code == "invalid_request"
        assert "declares" in by_id["undeclared.0"].error
        assert by_id["conflicting.0"].error_code == "invalid_request"
        assert "agree" in by_id["conflicting.0"].error
        selections = [call.args[0] for call in adapter.set_active_lora.call_args_list]
        assert "untrusted" not in selections
        assert selections == (["profile-lora", "request-lora", None] if supports_lora else [])

    @pytest.mark.asyncio
    async def test_item_without_text_fails_alone(self) -> None:
        reg = _make_registry()
        adapter = MagicMock()
        adapter.max_concurrent_dispatch.return_value = 1

        def score_pairs(queries, items, **kwargs) -> ScoreOutput:
            for item in items:
                extract_text(item)
            return ScoreOutput(scores=np.zeros(len(items), dtype=np.float32))

        adapter.score_pairs.side_effect = score_pairs
        reg.get.return_value = adapter
        worker = ModelWorker(adapter)
        reg.start_worker = AsyncMock(return_value=worker)
        bad = _score_item(wiid="bad.0")
        bad.score_items = [{"id": "no-text"}]
        await worker.start()
        try:
            outcome = await QueueExecutor(reg).process_score_batch(
                ProcessScoreBatchRequest(model_id="test/model", items=[_score_item(wiid="ok.0"), bad])
            )
        finally:
            await worker.stop()

        by_id = {item.work_item_id: item for item in outcome.outcomes}
        assert by_id["ok.0"].disposition == "publish_and_ack"
        assert by_id["bad.0"].disposition == "publish_error_and_ack"
        assert by_id["bad.0"].error_code == "INVALID_INPUT"

    @pytest.mark.asyncio
    async def test_single_item_publish_and_ack(self) -> None:
        reg = _make_registry()
        worker = AsyncMock()
        score_output = ScoreOutput(scores=np.array([0.9, 0.1], dtype=np.float32))
        wr = WorkerResult(output=score_output, timing=RequestTiming())
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(wr)
        worker.submit_score_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)

        ex = QueueExecutor(reg)
        outcome = await ex.process_score_batch(
            ProcessScoreBatchRequest(
                model_id="test/model",
                items=[
                    ScoreBatchItem(
                        work_item_id="req-1.0",
                        request_id="req-1",
                        item_index=0,
                        total_items=1,
                        timestamp=time.time(),
                        query_item={"text": "q"},
                        score_items=[{"text": "a", "id": "doc-a"}, {"text": "b", "id": "doc-b"}],
                    )
                ],
            )
        )

        assert len(outcome.outcomes) == 1
        o = outcome.outcomes[0]
        assert o.disposition == "publish_and_ack"
        # Score output is Rust-frameable. The legacy ``result_msgpack``
        # is None; the parallel arrays land on ``raw_output.score`` and
        # ``sie_server_sidecar::output::build_score_payload`` does
        # the descending stable sort + rank assignment byte-identically.
        assert o.result_msgpack is None
        assert o.raw_output is not None
        assert o.raw_output.score is not None
        assert o.raw_output.score.item_ids == ["doc-a", "doc-b"]
        assert o.raw_output.score.scores == pytest.approx([0.9, 0.1])
        assert o.units is not None
        assert o.units.pairs == 2

    @pytest.mark.asyncio
    async def test_profile_runtime_is_effective_and_invalid_profile_is_per_item(self) -> None:
        reg = _make_registry()
        reg.get_config.return_value = _runtime_profile_config()
        worker = AsyncMock()
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(
            WorkerResult(output=ScoreOutput(scores=np.array([0.9], dtype=np.float32)), timing=RequestTiming())
        )
        worker.submit_score_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)

        outcome = await QueueExecutor(reg).process_score_batch(
            ProcessScoreBatchRequest(
                model_id="test/model",
                items=[
                    _score_item(
                        wiid="good.0",
                        options={
                            "profile": "tuned",
                            "threshold": 0.75,
                            "request_only": True,
                        },
                    ),
                    _score_item(wiid="bad.0", options={"profile": "missing"}),
                ],
            )
        )

        by_id = {item.work_item_id: item for item in outcome.outcomes}
        assert by_id["good.0"].disposition == "publish_and_ack"
        assert by_id["bad.0"].disposition == "publish_error_and_ack"
        assert by_id["bad.0"].error_code == "INVALID_INPUT"
        worker.submit_score_preformed_batch.assert_awaited_once()
        requests = worker.submit_score_preformed_batch.await_args.args[0]
        assert len(requests) == 1
        assert requests[0].options == {
            "threshold": 0.75,
            "lora": "profile-lora",
            "request_only": True,
        }

    @pytest.mark.asyncio
    async def test_malformed_item_isolated_as_invalid_input(self) -> None:
        """A typed-decode failure on the query item is isolated as INVALID_INPUT
        while a sibling valid item still runs. Regression for #1537 (the score
        path now decodes through the shared decode_item seam).
        """
        reg = _make_registry()
        worker = AsyncMock()
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(
            WorkerResult(output=ScoreOutput(scores=np.array([0.9], dtype=np.float32)), timing=RequestTiming())
        )
        worker.submit_score_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)

        ex = QueueExecutor(reg)
        outcome = await ex.process_score_batch(
            ProcessScoreBatchRequest(
                model_id="test/model",
                items=[
                    ScoreBatchItem(
                        work_item_id="req-1.0",
                        request_id="req-1",
                        item_index=0,
                        total_items=1,
                        timestamp=time.time(),
                        query_item={"text": "q"},
                        score_items=[{"text": "a", "id": "doc-a"}],
                    ),
                    # query_item.text must be str | None — an int is rejected at the seam.
                    ScoreBatchItem(
                        work_item_id="req-1.1",
                        request_id="req-1",
                        item_index=1,
                        total_items=1,
                        timestamp=time.time(),
                        query_item={"text": 123},
                        score_items=[{"text": "a", "id": "doc-a"}],
                    ),
                ],
            )
        )

        by_id = {o.work_item_id: o for o in outcome.outcomes}
        assert by_id["req-1.0"].disposition == "publish_and_ack"
        assert by_id["req-1.1"].disposition == "publish_error_and_ack"
        assert by_id["req-1.1"].error_code == "INVALID_INPUT"
        assert worker.submit_score_preformed_batch.await_count == 1
        requests = worker.submit_score_preformed_batch.await_args.args[0]
        assert len(requests) == 1

    @pytest.mark.asyncio
    async def test_query_or_item_over_the_text_cap_is_invalid_input(self) -> None:
        reg = _make_registry()
        worker = AsyncMock()
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(
            WorkerResult(output=ScoreOutput(scores=np.array([0.9], dtype=np.float32)), timing=RequestTiming())
        )
        worker.submit_score_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)
        good = _score_item(wiid="good.0")
        long_query = _score_item(wiid="query.0")
        long_query.query_item = {"text": "q" * (MAX_ITEM_TEXT_BYTES + 1)}
        long_doc = _score_item(wiid="doc.0")
        long_doc.score_items = [{"text": "a"}, {"text": "中" * (MAX_ITEM_TEXT_BYTES // 3 + 1)}]

        outcome = await QueueExecutor(reg).process_score_batch(
            ProcessScoreBatchRequest(model_id="test/model", items=[good, long_query, long_doc])
        )

        by_id = {o.work_item_id: o for o in outcome.outcomes}
        assert by_id["good.0"].disposition == "publish_and_ack"
        for wiid, field in (("query.0", "query"), ("doc.0", "items[1]")):
            assert by_id[wiid].disposition == "publish_error_and_ack"
            assert by_id[wiid].error_code == "INVALID_INPUT"
            assert by_id[wiid].error == f"Field '{field}' must hold at most {MAX_ITEM_TEXT_BYTES} bytes of UTF-8 text"
            assert by_id[wiid].units is None
        (request,) = worker.submit_score_preformed_batch.await_args.args[0]
        assert request.query.text == "q"

    @pytest.mark.asyncio
    async def test_multimodal_score_items_contribute_media_batch_cost(self) -> None:
        reg = _make_registry()
        worker = AsyncMock()
        score_output = ScoreOutput(scores=np.array([0.7], dtype=np.float32))
        wr = WorkerResult(output=score_output, timing=RequestTiming())
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(wr)
        worker.submit_score_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)

        ex = QueueExecutor(reg)
        await ex.process_score_batch(
            ProcessScoreBatchRequest(
                model_id="test/model",
                items=[
                    ScoreBatchItem(
                        work_item_id="req-1.0",
                        request_id="req-1",
                        item_index=0,
                        total_items=1,
                        timestamp=time.time(),
                        query_item={"text": "query"},
                        score_items=[{"id": "doc-image", "images": [{"data": b"fake-png", "format": "png"}]}],
                    )
                ],
            )
        )

        requests = worker.submit_score_preformed_batch.await_args.args[0]
        prepared_items = requests[0].prepared_items
        assert prepared_items[0].cost == 5 + 1024

    @pytest.mark.asyncio
    async def test_model_evicted_naks_individual_item(self) -> None:
        reg = _make_registry()
        reg.start_worker = AsyncMock(side_effect=KeyError("test/model"))
        ex = QueueExecutor(reg)

        outcome = await ex.process_score_batch(
            ProcessScoreBatchRequest(
                model_id="test/model",
                items=[
                    ScoreBatchItem(
                        work_item_id="req-1.0",
                        request_id="req-1",
                        item_index=0,
                        total_items=1,
                        timestamp=time.time(),
                        query_item={"text": "q"},
                        score_items=[{"text": "a"}],
                    )
                ],
            )
        )
        assert outcome.outcomes[0].disposition == "nak_retry"

    @pytest.mark.asyncio
    async def test_score_oom_naks_without_publishing_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SIE_OOM_NAK_DELAY_S", "12.0")
        reg = _make_registry()
        worker = AsyncMock()
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_exception(RuntimeError("MPS backend out of memory"))
        worker.submit_score_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)

        ex = QueueExecutor(reg)
        outcome = await ex.process_score_batch(ProcessScoreBatchRequest(model_id="test/model", items=[_score_item()]))

        assert outcome.outcomes[0].disposition == "nak_retry"
        assert outcome.outcomes[0].nak_delay_ms == 12_000
        assert outcome.outcomes[0].error_code is None
        assert outcome.outcomes[0].error is None


# -----------------------------------------------------------------------------
# process_extract_batch
# -----------------------------------------------------------------------------


class TestProcessExtractBatch:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("width", "overlap"), [(2, 2), (1, 1)])
    async def test_lora_groups_run_side_by_side_only_on_a_wide_worker(self, width: int, overlap: int) -> None:
        reg = _make_registry()
        reg.get_config.return_value = _runtime_profile_config()
        worker = AsyncMock()
        worker.dispatch_width = width
        active: list[str | None] = []
        peak = 0

        async def submit(requests, *, lora):
            nonlocal peak
            active.append(lora)
            peak = max(peak, len(active))
            await asyncio.sleep(0.02)
            active.remove(lora)
            future: asyncio.Future[WorkerResult] = asyncio.Future()
            future.set_result(WorkerResult(output=ExtractOutput(entities=[[]]), timing=RequestTiming()))
            return [future for _ in requests]

        worker.submit_extract_preformed_batch = AsyncMock(side_effect=submit)
        reg.start_worker = AsyncMock(return_value=worker)
        reg.get_worker.return_value = worker
        outcome = await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(
                model_id="test/model",
                items=[
                    _extract_item(wiid="a.0", options={"profile": "tuned", "lora": "request-lora"}),
                    _extract_item(wiid="b.0", options={"profile": "tuned", "lora": "profile-lora"}),
                ],
            )
        )

        assert [item.disposition for item in outcome.outcomes] == ["publish_and_ack", "publish_and_ack"]
        assert {call.kwargs["lora"] for call in worker.submit_extract_preformed_batch.await_args_list} == {
            "request-lora",
            "profile-lora",
        }
        assert peak == overlap

    @pytest.mark.asyncio
    async def test_an_adapter_answering_mixed_loras_in_one_call_gets_the_batch_whole(self) -> None:
        reg = _make_registry()
        reg.get_config.return_value = _runtime_profile_config()
        reg.get.return_value.extract_groups_share_one_call.return_value = True
        worker = AsyncMock()
        worker.dispatch_width = 64

        async def submit(requests, *, lora):
            future: asyncio.Future[WorkerResult] = asyncio.Future()
            future.set_result(WorkerResult(output=ExtractOutput(entities=[[]]), timing=RequestTiming()))
            return [future for _ in requests]

        worker.submit_extract_preformed_batch = AsyncMock(side_effect=submit)
        reg.start_worker = AsyncMock(return_value=worker)
        reg.get_worker.return_value = worker
        outcome = await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(
                model_id="test/model",
                items=[
                    _extract_item(wiid="a.0", options={"profile": "tuned", "lora": "request-lora"}),
                    _extract_item(wiid="b.0", options={"profile": "tuned", "lora": "profile-lora"}),
                ],
            )
        )

        assert [item.disposition for item in outcome.outcomes] == ["publish_and_ack", "publish_and_ack"]
        (call,) = worker.submit_extract_preformed_batch.await_args_list
        assert call.kwargs["lora"] is None
        assert [request.options["lora"] for request in call.args[0]] == ["request-lora", "profile-lora"]

    @pytest.mark.asyncio
    async def test_gliner2_invalid_request_does_not_fail_valid_sibling(self) -> None:
        adapter = GLiNER2Adapter("test-model")
        adapter._model = MagicMock()
        adapter._count_prompt = lambda _schema: 8
        adapter._model.extract_entities.return_value = {"entities": {}}
        reg = _make_registry()
        worker = AsyncMock()

        async def submit(requests, *, lora):
            futures: list[asyncio.Future[WorkerResult]] = []
            for request in requests:
                future: asyncio.Future[WorkerResult] = asyncio.Future()
                try:
                    output = adapter.extract(
                        request.items,
                        labels=request.labels,
                        output_schema=request.output_schema,
                        options=request.options,
                    )
                except ValueError as error:
                    future.set_exception(error)
                else:
                    future.set_result(WorkerResult(output=output, timing=RequestTiming()))
                futures.append(future)
            return futures

        worker.submit_extract_preformed_batch = AsyncMock(side_effect=submit)
        reg.start_worker = AsyncMock(return_value=worker)
        outcome = await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(
                model_id="test/model",
                items=[
                    _extract_item(wiid="bad.0", options={"multi_label": "yes"}),
                    _extract_item(wiid="good.0"),
                ],
            )
        )

        by_id = {item.work_item_id: item for item in outcome.outcomes}
        assert by_id["bad.0"].disposition == "publish_error_and_ack"
        assert by_id["bad.0"].error_code == "INVALID_INPUT"
        assert by_id["good.0"].disposition == "publish_and_ack"
        assert by_id["good.0"].error_code is None
        adapter._model.extract_entities.assert_called_once()

    @pytest.mark.asyncio
    async def test_image_item_uses_registered_preprocessor_payload(self) -> None:
        reg = _make_registry()
        worker = AsyncMock()
        prepared_item = MagicMock(cost=1024, original_index=0, payload=object())
        reg.preprocessor_registry.has_preprocessor.return_value = True
        reg.preprocessor_registry.prepare = AsyncMock(return_value=MagicMock(items=[prepared_item], total_cost=1024))
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(WorkerResult(output=ExtractOutput(entities=[[]], objects=[[]]), timing=RequestTiming()))
        worker.submit_extract_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)

        await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(
                model_id="test/model",
                items=[
                    ExtractBatchItem(
                        work_item_id="req-1.0",
                        request_id="req-1",
                        item_index=0,
                        total_items=1,
                        timestamp=time.time(),
                        item={"images": [{"data": b"image-bytes"}]},
                        labels=["bottle"],
                        instruction="find bottles",
                        options={"task": "detect"},
                    )
                ],
            )
        )

        reg.preprocessor_registry.prepare.assert_awaited_once()
        prepare_call = reg.preprocessor_registry.prepare.await_args
        assert prepare_call.args[0] == "test/model"
        assert prepare_call.args[1][0].images[0]["data"] == b"image-bytes"
        assert prepare_call.kwargs == {"instruction": "find bottles", "task": "detect"}
        requests = worker.submit_extract_preformed_batch.await_args.args[0]
        assert requests[0].prepared_items == [prepared_item]

    @pytest.mark.asyncio
    async def test_extract_rejects_a_non_string_options_instruction_per_item(self) -> None:
        reg = _make_registry()
        worker = AsyncMock()
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(WorkerResult(output=ExtractOutput(entities=[[]]), timing=RequestTiming()))
        worker.submit_extract_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)

        def item(index: int, options: dict[str, object]) -> ExtractBatchItem:
            return ExtractBatchItem(
                work_item_id=f"req-{index}.0",
                request_id=f"req-{index}",
                item_index=0,
                total_items=1,
                timestamp=time.time(),
                item={"text": "Charged twice."},
                labels=["billing"],
                options=options,
            )

        outcome = await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(
                model_id="test/model",
                items=[item(1, {"instruction": ["x"]}), item(2, {"instruction": "Classify."})],
            )
        )

        by_id = {o.work_item_id: o for o in outcome.outcomes}
        assert by_id["req-1.0"].error_code == "INVALID_INPUT"
        assert by_id["req-2.0"].disposition == "publish_and_ack"
        requests = worker.submit_extract_preformed_batch.await_args.args[0]
        assert [request.instruction for request in requests] == ["Classify."]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("instruction", "options", "expected"),
        [
            (None, {"instruction": "Classify the ticket."}, "Classify the ticket."),
            ("From the request.", {"instruction": "From the options."}, "From the request."),
            (None, None, None),
        ],
    )
    async def test_extract_instruction_falls_back_to_options_like_http(
        self, instruction: str | None, options: dict[str, str] | None, expected: str | None
    ) -> None:
        reg = _make_registry()
        worker = AsyncMock()
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(WorkerResult(output=ExtractOutput(entities=[[]]), timing=RequestTiming()))
        worker.submit_extract_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)

        await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(
                model_id="test/model",
                items=[
                    ExtractBatchItem(
                        work_item_id="req-1.0",
                        request_id="req-1",
                        item_index=0,
                        total_items=1,
                        timestamp=time.time(),
                        item={"text": "Charged twice."},
                        labels=["billing"],
                        instruction=instruction,
                        options=options,
                    )
                ],
            )
        )

        requests = worker.submit_extract_preformed_batch.await_args.args[0]
        assert requests[0].instruction == expected
        cost_hook = reg.get.return_value.extract_item_costs
        assert cost_hook.call_args.kwargs["instruction"] == expected

    @pytest.mark.asyncio
    async def test_extract_results_echo_or_generate_original_item_ids(self) -> None:
        reg = _make_registry()
        worker = AsyncMock()
        extract_output = ExtractOutput(
            entities=[[{"text": "Alice", "label": "person", "score": 0.99, "start": 0, "end": 5}]]
        )
        futures: list[asyncio.Future[WorkerResult]] = []
        for _ in range(2):
            fut: asyncio.Future[WorkerResult] = asyncio.Future()
            fut.set_result(WorkerResult(output=extract_output, timing=RequestTiming()))
            futures.append(fut)
        worker.submit_extract_preformed_batch = AsyncMock(return_value=futures)
        reg.start_worker = AsyncMock(return_value=worker)

        ex = QueueExecutor(reg)
        outcome = await ex.process_extract_batch(
            ProcessExtractBatchRequest(
                model_id="test/model",
                items=[
                    ExtractBatchItem(
                        work_item_id="req-1.0",
                        request_id="req-1",
                        item_index=0,
                        total_items=2,
                        timestamp=time.time(),
                        item={"id": "caller-id", "text": "Alice works at Acme."},
                        labels=["person"],
                    ),
                    ExtractBatchItem(
                        work_item_id="req-1.1",
                        request_id="req-1",
                        item_index=1,
                        total_items=2,
                        timestamp=time.time(),
                        item={"text": "Bob works at Example."},
                        labels=["person"],
                    ),
                ],
            )
        )

        assert [item.work_item_id for item in outcome.outcomes] == ["req-1.0", "req-1.1"]
        assert [item.disposition for item in outcome.outcomes] == ["publish_and_ack", "publish_and_ack"]
        result_ids = [msgpack.unpackb(item.result_msgpack, raw=False)["id"] for item in outcome.outcomes]
        assert result_ids == ["caller-id", "item-1"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", ["lora_adapter", "lora", "lora_id"])
    async def test_effective_profile_options_drive_lora_grouping_and_invalid_is_per_item(self, key: str) -> None:
        reg = _make_registry()
        reg.get_config.return_value = _runtime_profile_config()
        worker = AsyncMock()
        calls: list[tuple[str | None, list]] = []

        async def submit(requests, *, lora):
            calls.append((lora, list(requests)))
            futures: list[asyncio.Future[WorkerResult]] = []
            for _ in requests:
                fut: asyncio.Future[WorkerResult] = asyncio.Future()
                fut.set_result(
                    WorkerResult(
                        output=ExtractOutput(entities=[[]]),
                        timing=RequestTiming(),
                    )
                )
                futures.append(fut)
            return futures

        worker.submit_extract_preformed_batch = AsyncMock(side_effect=submit)
        reg.start_worker = AsyncMock(return_value=worker)

        outcome = await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(
                model_id="test/model",
                items=[
                    _extract_item(
                        wiid="profile.0",
                        options={"profile": "tuned", "threshold": 0.75},
                    ),
                    _extract_item(
                        wiid="override.0",
                        options={
                            "profile": "tuned",
                            key: "request-lora",
                        },
                    ),
                    _extract_item(
                        wiid="invalid.0",
                        options={"profile": "missing"},
                    ),
                    _extract_item(
                        wiid="undeclared.0",
                        options={"profile": "tuned", "lora": "attacker/lora"},
                    ),
                ],
            )
        )

        by_id = {item.work_item_id: item for item in outcome.outcomes}
        assert by_id["profile.0"].disposition == "publish_and_ack"
        assert by_id["override.0"].disposition == "publish_and_ack"
        assert by_id["invalid.0"].disposition == "publish_error_and_ack"
        assert by_id["invalid.0"].error_code == "INVALID_INPUT"
        assert by_id["undeclared.0"].disposition == "publish_error_and_ack"
        assert by_id["undeclared.0"].error_code == "invalid_request"

        assert len(calls) == 2
        by_lora = dict(calls)
        assert set(by_lora) == {"profile-lora", "request-lora"}
        assert by_lora["profile-lora"][0].options == {
            "threshold": 0.75,
            "lora": "profile-lora",
        }
        assert by_lora["request-lora"][0].options == {
            "threshold": 0.5,
            "lora": "request-lora",
        }

    @pytest.mark.asyncio
    async def test_malformed_item_isolated_as_invalid_input(self) -> None:
        """A typed-decode failure is isolated as INVALID_INPUT while a sibling
        valid item still runs. Regression for #1537 (the extract path now
        decodes through the shared decode_item seam).
        """
        reg = _make_registry()
        worker = AsyncMock()
        extract_output = ExtractOutput(
            entities=[[{"text": "Alice", "label": "person", "score": 0.99, "start": 0, "end": 5}]]
        )
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(WorkerResult(output=extract_output, timing=RequestTiming()))
        worker.submit_extract_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)

        ex = QueueExecutor(reg)
        outcome = await ex.process_extract_batch(
            ProcessExtractBatchRequest(
                model_id="test/model",
                items=[
                    ExtractBatchItem(
                        work_item_id="req-1.0",
                        request_id="req-1",
                        item_index=0,
                        total_items=1,
                        timestamp=time.time(),
                        item={"text": "Alice works at Acme."},
                        labels=["person"],
                    ),
                    # item.text must be str | None — an int is rejected at the seam.
                    ExtractBatchItem(
                        work_item_id="req-1.1",
                        request_id="req-1",
                        item_index=1,
                        total_items=1,
                        timestamp=time.time(),
                        item={"text": 123},
                        labels=["person"],
                    ),
                ],
            )
        )

        by_id = {o.work_item_id: o for o in outcome.outcomes}
        assert by_id["req-1.0"].disposition == "publish_and_ack"
        assert by_id["req-1.1"].disposition == "publish_error_and_ack"
        assert by_id["req-1.1"].error_code == "INVALID_INPUT"
        assert worker.submit_extract_preformed_batch.await_count == 1
        requests = worker.submit_extract_preformed_batch.await_args.args[0]
        assert len(requests) == 1

    @pytest.mark.asyncio
    async def test_model_evicted_naks(self) -> None:
        reg = _make_registry()
        reg.start_worker = AsyncMock(side_effect=RuntimeError("evicted"))
        ex = QueueExecutor(reg)
        outcome = await ex.process_extract_batch(
            ProcessExtractBatchRequest(
                model_id="test/model",
                items=[
                    ExtractBatchItem(
                        work_item_id="req-1.0",
                        request_id="req-1",
                        item_index=0,
                        total_items=1,
                        timestamp=time.time(),
                        item={"text": "x"},
                    )
                ],
            )
        )
        assert outcome.outcomes[0].disposition == "nak_retry"

    @pytest.mark.asyncio
    async def test_extract_oom_naks_without_publishing_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SIE_OOM_NAK_DELAY_S", "13.0")
        reg = _make_registry()
        worker = AsyncMock()
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_exception(RuntimeError("CUDA out of memory"))
        worker.submit_extract_preformed_batch = AsyncMock(return_value=[fut])
        reg.start_worker = AsyncMock(return_value=worker)

        ex = QueueExecutor(reg)
        outcome = await ex.process_extract_batch(
            ProcessExtractBatchRequest(model_id="test/model", items=[_extract_item()])
        )

        assert outcome.outcomes[0].disposition == "nak_retry"
        assert outcome.outcomes[0].nak_delay_ms == 13_000
        assert outcome.outcomes[0].error_code is None
        assert outcome.outcomes[0].error is None

    @pytest.mark.asyncio
    async def test_adapter_cost_hook_sizes_prepared_items(self) -> None:
        reg = _make_registry()
        adapter = _RowCostAdapter()
        reg.get.return_value = adapter
        worker = _extract_worker(ExtractOutput(entities=[[]]))
        reg.start_worker = AsyncMock(return_value=worker)
        schema = {"q": {"type": "noul", "instructions": "x"}}

        await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(model_id="test/model", items=[_schema_extract_item(schema)])
        )

        (request,) = worker.submit_extract_preformed_batch.await_args.args[0]
        assert [p.cost for p in request.prepared_items] == [1000]
        assert adapter.hook_calls == [
            {"labels": None, "output_schema": schema, "instruction": None, "options": request.options}
        ]

    @pytest.mark.asyncio
    async def test_default_cost_hook_keeps_character_count(self) -> None:
        reg = _make_registry()
        reg.get.return_value = _PlainExtractAdapter()
        worker = _extract_worker(ExtractOutput(entities=[[]]))
        reg.start_worker = AsyncMock(return_value=worker)

        await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(model_id="test/model", items=[_extract_item()])
        )

        (request,) = worker.submit_extract_preformed_batch.await_args.args[0]
        assert [p.cost for p in request.prepared_items] == [len("Alice works at Acme.")]

    @pytest.mark.asyncio
    async def test_item_over_the_text_cap_is_invalid_input_before_any_cost_estimate(self) -> None:
        """Text and ``metadata.state`` count toward one per-item bound. An item over
        it fails alone with INVALID_INPUT and no units, before the adapter's cost
        hook or the worker sees it; an item at the bound still runs.
        """
        reg = _make_registry()
        adapter = _RowCostAdapter()
        reg.get.return_value = adapter
        worker = _extract_worker(ExtractOutput(entities=[[]]))
        reg.start_worker = AsyncMock(return_value=worker)
        at_cap = _extract_item(wiid="req-1.0", item_index=0)
        at_cap.item = {"text": "x" * MAX_ITEM_TEXT_BYTES}
        long_text = _extract_item(wiid="req-1.1", item_index=1)
        long_text.item = {"text": "x" * (MAX_ITEM_TEXT_BYTES + 1)}
        long_state = _extract_item(wiid="req-1.2", item_index=2)
        long_state.item = {"metadata": {"state": {"turns": ["x" * (MAX_ITEM_TEXT_BYTES // 2)] * 2}}}

        outcome = await QueueExecutor(reg).process_extract_batch(
            ProcessExtractBatchRequest(model_id="test/model", items=[at_cap, long_text, long_state])
        )

        by_id = {o.work_item_id: o for o in outcome.outcomes}
        assert by_id["req-1.0"].disposition == "publish_and_ack"
        for wiid, message in (
            ("req-1.1", f"Field 'items[1]' must hold at most {MAX_ITEM_TEXT_BYTES} bytes of UTF-8 text"),
            (
                "req-1.2",
                f"Field 'items[2]' must hold at most {MAX_ITEM_TEXT_BYTES} bytes of UTF-8 text and metadata",
            ),
        ):
            assert by_id[wiid].disposition == "publish_error_and_ack"
            assert by_id[wiid].error_code == "INVALID_INPUT"
            assert by_id[wiid].error == message
            assert by_id[wiid].units is None
            assert by_id[wiid].result_msgpack is None
        assert len(adapter.hook_calls) == 1
        (request,) = worker.submit_extract_preformed_batch.await_args.args[0]
        assert len(request.items[0].text) == MAX_ITEM_TEXT_BYTES

    @pytest.mark.asyncio
    async def test_laya_request_error_publishes_invalid_input(self) -> None:
        """A caller mistake raised as InvalidInputError (here a Laya question error) is INVALID_INPUT, not a 500."""
        schema = {"q": {"type": "rank", "instructions": "x"}}
        with pytest.raises(InvalidInputError) as excinfo:
            LayaAdapter("convaiinnovations/laya")._resolve_questions(None, schema, None)
        outcomes = []
        for exc in (excinfo.value, ValueError("internal fault")):
            reg = _make_registry()
            fut: asyncio.Future[WorkerResult] = asyncio.Future()
            fut.set_exception(exc)
            worker = AsyncMock()
            worker.submit_extract_preformed_batch = AsyncMock(return_value=[fut])
            reg.start_worker = AsyncMock(return_value=worker)
            outcome = await QueueExecutor(reg).process_extract_batch(
                ProcessExtractBatchRequest(model_id="test/model", items=[_schema_extract_item(schema)])
            )
            outcomes.append(outcome.outcomes[0])

        invalid, internal = outcomes
        assert invalid.disposition == "publish_error_and_ack"
        assert invalid.error_code == "INVALID_INPUT"
        assert invalid.error == "question 'q': unknown type 'rank'; use one of ['choice', 'noul', 'score']"
        assert internal.error_code == "inference_error"


class _PlainExtractAdapter(BaseAdapter):
    """An extract adapter that keeps ModelAdapter's default (no per-item cost hook)."""

    spec: ClassVar[AdapterSpec] = AdapterSpec(inputs=("text",), outputs=("json",))

    def load(self, device: str) -> None:
        pass

    def extract(self, items: list[Item], **kwargs: Any) -> ExtractOutput:
        return ExtractOutput(entities=[[] for _ in items])


class _RowCostAdapter(_PlainExtractAdapter):
    """Reports its own per-item costs, like an adapter that runs several model rows per item."""

    def __init__(self) -> None:
        self.hook_calls: list[dict[str, Any]] = []

    def extract_item_costs(
        self,
        items: list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> list[int] | None:
        self.hook_calls.append(
            {"labels": labels, "output_schema": output_schema, "instruction": instruction, "options": options}
        )
        return [1000 + 10 * i for i in range(len(items))]


def _extract_worker(output: ExtractOutput) -> AsyncMock:
    worker = AsyncMock()
    fut: asyncio.Future[WorkerResult] = asyncio.Future()
    fut.set_result(WorkerResult(output=output, timing=RequestTiming()))
    worker.submit_extract_preformed_batch = AsyncMock(return_value=[fut])
    return worker


def _schema_extract_item(output_schema: dict[str, Any]) -> ExtractBatchItem:
    return ExtractBatchItem(
        work_item_id="req-1.0",
        request_id="req-1",
        item_index=0,
        total_items=1,
        timestamp=time.time(),
        item={"text": "Alice works at Acme."},
        output_schema=output_schema,
    )


# -----------------------------------------------------------------------------
# _wrap_encode_output: queue path MUST match HTTP wire shape for every
# output_type the SDK understands. Otherwise HTTP and queue consumers
# see different encodings for the same model.
# -----------------------------------------------------------------------------


class TestWrapEncodeOutput:
    @staticmethod
    def _config(
        *,
        dense_dim: int | None = None,
        sparse_dim: int | None = None,
        multivector_dim: int | None = None,
    ) -> MagicMock:
        encode_task = MagicMock()
        encode_task.dense = MagicMock(dim=dense_dim) if dense_dim is not None else None
        encode_task.sparse = MagicMock(dim=sparse_dim) if sparse_dim is not None else None
        encode_task.multivector = MagicMock(dim=multivector_dim) if multivector_dim is not None else None
        cfg = MagicMock()
        cfg.tasks = MagicMock(encode=encode_task)
        return cfg

    def test_dense_float32_wraps_with_dims_and_dtype(self) -> None:
        from sie_server.queue_executor import _wrap_encode_output

        arr = np.zeros(768, dtype=np.float32)
        wrapped = _wrap_encode_output({"dense": arr}, self._config(dense_dim=768))
        assert wrapped["dense"]["dims"] == 768
        assert wrapped["dense"]["dtype"] == "float32"
        assert np.array_equal(wrapped["dense"]["values"], arr)

    def test_sparse_wraps_like_http_format_sparse(self) -> None:
        from sie_server.queue_executor import _wrap_encode_output

        indices = np.array([1, 7, 42], dtype=np.int64)
        values = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        wrapped = _wrap_encode_output(
            {"sparse": {"indices": indices, "values": values}},
            self._config(sparse_dim=30522),
        )
        sp = wrapped["sparse"]
        assert sp["dims"] == 30522
        assert sp["dtype"] == "float32"
        assert np.array_equal(sp["indices"], indices)
        assert np.array_equal(sp["values"], values)

    def test_multivector_wraps_with_token_dims_and_num_tokens(self) -> None:
        from sie_server.queue_executor import _wrap_encode_output

        arr = np.zeros((12, 128), dtype=np.float32)
        wrapped = _wrap_encode_output({"multivector": arr}, self._config(multivector_dim=128))
        mv = wrapped["multivector"]
        assert mv["token_dims"] == 128
        assert mv["num_tokens"] == 12
        assert mv["dtype"] == "float32"
        assert np.array_equal(mv["values"], arr)

    def test_binary_multivector_sets_dtype_binary(self) -> None:
        from sie_server.queue_executor import _wrap_encode_output

        arr = np.zeros((7, 16), dtype=np.uint8)  # 128-dim packed into 16 bytes/token
        wrapped = _wrap_encode_output({"multivector": arr}, self._config(multivector_dim=128))
        mv = wrapped["multivector"]
        assert mv["token_dims"] == 128
        assert mv["num_tokens"] == 7
        assert mv["dtype"] == "binary"

    def test_full_width_uint8_dense_stays_uint8(self) -> None:
        """A full-width uint8 dense vector (NOT bit-packed) must keep the
        ``uint8`` label — only the shape-based binary check may emit ``binary``,
        else the SDK would bit-unpack values that were never packed.
        """
        from sie_server.queue_executor import _wrap_encode_output

        arr = np.zeros(128, dtype=np.uint8)  # full width == dense_dim, not packed
        wrapped = _wrap_encode_output({"dense": arr}, self._config(dense_dim=128))
        assert wrapped["dense"]["dims"] == 128
        assert wrapped["dense"]["dtype"] == "uint8"

    def test_full_width_uint8_multivector_stays_uint8(self) -> None:
        """A full-width uint8 multivector (shape[1] == mv_dim) is not bit-packed,
        so it must keep the ``uint8`` label rather than fall through to binary.
        """
        from sie_server.queue_executor import _wrap_encode_output

        arr = np.zeros((5, 128), dtype=np.uint8)  # full width == mv_dim, not packed
        wrapped = _wrap_encode_output({"multivector": arr}, self._config(multivector_dim=128))
        mv = wrapped["multivector"]
        assert mv["token_dims"] == 128
        assert mv["num_tokens"] == 5
        assert mv["dtype"] == "uint8"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["encode", "score", "extract"])
@pytest.mark.parametrize(
    "options",
    [
        {"lora_adapter": "request-lora", "lora": "other"},
        {"lora_adapter": None, "lora_id": "request-lora"},
        {"lora_adapter": False},
        {"lora_id": []},
    ],
)
async def test_invalid_lora_aliases_are_caller_errors_before_queue_forward(kind: str, options: dict) -> None:
    reg = _make_registry()
    worker = AsyncMock()
    reg.start_worker = AsyncMock(return_value=worker)
    request_type, item = {
        "encode": (ProcessEncodeBatchRequest, _encode_item),
        "score": (ProcessScoreBatchRequest, _score_item),
        "extract": (ProcessExtractBatchRequest, _extract_item),
    }[kind]
    with patch("sie_server.queue_executor.EncodePipeline.run_encode", new_callable=AsyncMock) as encode:
        outcome = await getattr(QueueExecutor(reg), f"process_{kind}_batch")(
            request_type(model_id="test/model", items=[item(options=options)])
        )
    assert len(outcome.outcomes) == 1
    assert outcome.outcomes[0].disposition == "publish_error_and_ack"
    assert outcome.outcomes[0].error_code == "invalid_request"
    encode.assert_not_called()
    worker.submit_score_preformed_batch.assert_not_called()
    worker.submit_extract_preformed_batch.assert_not_called()
    reg.ensure_lora_loaded_async.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["encode", "score", "extract"])
@pytest.mark.parametrize("field", [None, "lora_adapter", "lora", "lora_id"])
async def test_profile_selection_does_not_authorize_sibling_source_before_queue_forward(kind: str, field) -> None:
    reg = _make_registry()
    data = _runtime_profile_config().model_dump()
    data["profiles"]["default"]["adapter_options"]["runtime"]["lora"] = "org/other"
    data["profiles"]["tuned"]["adapter_options"] = {"loadtime": {"lora_paths": ["org/other"]}}
    reg.get_config.return_value = ModelConfig.model_validate(data)
    worker = AsyncMock()
    reg.start_worker = AsyncMock(return_value=worker)
    request_type, item = {
        "encode": (ProcessEncodeBatchRequest, _encode_item),
        "score": (ProcessScoreBatchRequest, _score_item),
        "extract": (ProcessExtractBatchRequest, _extract_item),
    }[kind]
    options = {} if field is None else {field: "org/other"}
    with patch("sie_server.queue_executor.EncodePipeline.run_encode", new_callable=AsyncMock) as encode:
        outcome = await getattr(QueueExecutor(reg), f"process_{kind}_batch")(
            request_type(model_id="test/model", items=[item(options=options)])
        )
    assert len(outcome.outcomes) == 1
    assert outcome.outcomes[0].error_code == "invalid_request"
    assert "declar" in outcome.outcomes[0].error
    encode.assert_not_called()
    worker.submit_score_preformed_batch.assert_not_called()
    worker.submit_extract_preformed_batch.assert_not_called()
    reg.ensure_lora_loaded_async.assert_not_called()
