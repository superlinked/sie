import asyncio
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import numpy as np
import pytest
from sie_server.config.model import EmbeddingDim, EncodeTask, ModelConfig, ProfileConfig, Tasks
from sie_server.core.inference_output import EncodeOutput
from sie_server.core.memory import MemoryConfig, MemoryStats
from sie_server.core.prepared import make_text_item
from sie_server.core.registry import ModelRegistry
from sie_server.core.residency import EvictionResult
from sie_server.types.inputs import Item


def _make_config(
    name: str = "test",
    hf_id: str | None = "org/test",
    dense_dim: int = 768,
    max_sequence_length: int | None = None,
) -> ModelConfig:
    return ModelConfig(
        sie_id=name,
        hf_id=hf_id,
        tasks=Tasks(encode=EncodeTask(dense=EmbeddingDim(dim=dense_dim))),
        profiles={
            "default": ProfileConfig(
                adapter_path="sie_server.adapters.sentence_transformer:SentenceTransformerDenseAdapter",
                max_batch_tokens=8192,
            )
        },
        max_sequence_length=max_sequence_length,
    )


@pytest.fixture(autouse=True)
def patch_ensure_model_cached():
    """Patch ensure_model_cached to avoid actual HF downloads in tests."""
    with patch("sie_sdk.cache.ensure_model_cached") as mock:
        mock.return_value = Path("/fake/cache/models--org--test")
        yield mock


async def _drain_background_tasks(registry: ModelRegistry) -> None:
    """Await the registry's background tasks (pinned eager-load reconciles and the
    model-load tasks they spawn), so a test can observe the eventual effect.

    Fails loudly rather than hiding a regression: surfaces any task exception and
    asserts the set settles within the bounded retries (the spawned tasks are all
    fast/mocked in these tests, so a non-settling set means a real bug).
    """
    for _ in range(10):
        pending = [task for task in list(registry._background_tasks) if not task.done()]
        if not pending:
            return
        results = await asyncio.gather(*pending, return_exceptions=True)
        errors = [r for r in results if isinstance(r, BaseException)]
        assert not errors, f"background task(s) failed: {errors!r}"
    still_pending = [task for task in list(registry._background_tasks) if not task.done()]
    assert not still_pending, f"background tasks did not settle: {len(still_pending)} pending"


def _record_unload(adapter: MagicMock) -> threading.Event:
    """Return an event that is set once ``adapter.unload`` has been called and counted.

    A mock sets ``called`` before it increments ``call_count``, so a test that polls
    ``called`` from another thread can see an unload whose count is still zero. The
    side effect runs only after the mock has recorded the call.
    """
    unloaded = threading.Event()
    adapter.unload.side_effect = lambda *_args, **_kwargs: unloaded.set()
    return unloaded


async def _wait_until(condition: Callable[[], bool], message: str, timeout_s: float = 5.0) -> None:
    """Wait, bounded, until ``condition`` holds, however slowly the monitor runs."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not condition():
        assert loop.time() < deadline, message
        await asyncio.sleep(0.01)


@pytest.mark.parametrize("mutation", ["add", "remove", "replace"])
async def test_pinned_executions_delay_config_mutation_without_serializing_readers(mutation: str) -> None:
    registry = ModelRegistry()
    registry.add_config(_make_config())
    release = asyncio.Event()
    both_entered = asyncio.Event()
    entered = 0

    async def inference() -> None:
        nonlocal entered
        async with registry.execution_lease():
            entered += 1
            if entered == 2:
                both_entered.set()
            await release.wait()
            assert registry.get_config("test").tasks.encode.dense.dim == 768

    readers = [asyncio.create_task(inference()) for _ in range(2)]
    await asyncio.wait_for(both_entered.wait(), 1)
    changed = _make_config(dense_dim=384)
    operation = (
        registry.add_config_async(changed)
        if mutation == "add"
        else registry.remove_config_async("test")
        if mutation == "remove"
        else registry.replace_configs_async([changed])
    )
    writer = asyncio.create_task(operation)
    await asyncio.sleep(0)
    assert not writer.done()
    with pytest.raises(RuntimeError, match="configuration is in use"):
        registry.add_config(changed)
    with pytest.raises(RuntimeError, match="configuration is in use"):
        registry.rescan_configs()
    release.set()
    await asyncio.wait_for(asyncio.gather(*readers, writer), 1)
    assert (
        not registry.has_model("test")
        if mutation == "remove"
        else registry.get_config("test").tasks.encode.dense.dim == 384
    )


async def test_a_waiting_config_writer_does_not_deadlock_a_reader_lazy_load() -> None:
    registry = ModelRegistry()
    registry.add_config(_make_config())
    adapter = MagicMock()
    adapter.memory_footprint.return_value = 1000
    async with registry.execution_lease():
        writer = asyncio.create_task(registry.add_config_async(_make_config(dense_dim=384)))
        await asyncio.sleep(0)
        with patch("sie_server.core.model_loader.load_adapter", return_value=adapter):
            assert await asyncio.wait_for(registry.load_async("test", "cpu"), 1) is adapter
        assert not writer.done()
    await asyncio.wait_for(writer, 1)
    assert registry.get_config("test").tasks.encode.dense.dim == 384


async def test_an_unchanged_snapshot_does_not_make_requests_wait_for_a_running_load() -> None:
    registry = ModelRegistry()
    registry.add_config(_make_config())
    async with asyncio.timeout(1), registry._get_load_admission_lock():
        assert await registry.replace_configs_async([_make_config()]) == set()
        async with registry.execution_lease():
            pass


async def test_a_changed_snapshot_still_waits_for_a_running_load() -> None:
    registry = ModelRegistry()
    registry.add_config(_make_config())
    async with registry._get_load_admission_lock():
        replace = asyncio.create_task(registry.replace_configs_async([_make_config(dense_dim=384)]))
        await asyncio.sleep(0.05)
        assert not replace.done()
        assert registry.get_config("test").tasks.encode.dense.dim == 768
    assert await asyncio.wait_for(replace, 1) == {"test"}
    assert registry.get_config("test").tasks.encode.dense.dim == 384


async def test_a_slow_load_is_logged_with_its_duration_and_no_guessed_cause(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    registry = ModelRegistry()
    registry.add_config(_make_config())
    now = [1000.0]
    monkeypatch.setattr("sie_server.core.registry.time", SimpleNamespace(monotonic=lambda: now[0]))
    adapter = MagicMock()
    adapter.memory_footprint.return_value = 1000
    adapter.load.side_effect = lambda device: now.__setitem__(0, now[0] + 583)

    with (
        caplog.at_level("WARNING", logger="sie_server.core.registry"),
        patch("sie_server.core.model_loader.load_adapter", return_value=adapter),
    ):
        await registry.load_async("test", "cpu")

    slow = [message for message in caplog.messages if "583s" in message]
    assert slow == ["Model 'test' loaded, but took 583s (>300s)"]


async def test_cancelled_config_writer_reopens_reader_admission() -> None:
    registry = ModelRegistry()
    registry.add_config(_make_config())
    async with registry.execution_lease():
        writer = asyncio.create_task(registry.remove_config_async("test"))
        await asyncio.sleep(0)
        writer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await writer
        async with asyncio.timeout(1), registry.execution_lease():
            assert registry.has_model("test")


async def test_config_writer_timeout_reopens_readers_without_changing_pinned_config() -> None:
    registry = ModelRegistry(drain_timeout_s=0.01)
    registry.add_config(_make_config())
    async with registry.execution_lease():
        writer = asyncio.create_task(registry.add_config_async(_make_config(dense_dim=384)))
        with pytest.raises(TimeoutError, match="configuration is in use"):
            await asyncio.wait_for(writer, 1)
        async with asyncio.timeout(1), registry.execution_lease():
            assert registry.get_config("test").tasks.encode.dense.dim == 768
    await registry.add_config_async(_make_config(dense_dim=384))
    assert registry.get_config("test").tasks.encode.dense.dim == 384


@pytest.mark.parametrize("mutation", ["add", "replace"])
async def test_async_routing_validation_keeps_lifecycle_loop_responsive(
    monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    registry = ModelRegistry()
    registry.add_config(_make_config())
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def validate(*_args, **_kwargs) -> None:
        entered.set()
        release.wait(2)
        finished.set()

    monkeypatch.setattr("sie_server.core.registry.validate_model_routing", validate)
    changed = _make_config(dense_dim=384)
    task = asyncio.create_task(
        registry.add_config_async(changed) if mutation == "add" else registry.replace_configs_async([changed])
    )
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        assert not finished.is_set()
        assert registry.get_config("test").tasks.encode.dense.dim == 768
    finally:
        release.set()
        await asyncio.wait_for(task, 1)
    assert registry.get_config("test").tasks.encode.dense.dim == 384


async def test_cancelled_execution_releases_config_writer_and_foreign_sync_writes_refuse() -> None:
    registry = ModelRegistry()
    registry.add_config(_make_config())
    entered = asyncio.Event()

    async def inference() -> None:
        async with registry.execution_lease():
            entered.set()
            await asyncio.Event().wait()

    reader = asyncio.create_task(inference())
    await entered.wait()
    with pytest.raises(RuntimeError, match="lifecycle loop"):
        await asyncio.to_thread(registry.add_config, _make_config(dense_dim=384))
    writer = asyncio.create_task(registry.remove_config_async("test"))
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    await asyncio.wait_for(writer, 1)
    assert not registry.has_model("test")


async def test_config_writer_runs_before_new_executions() -> None:
    registry = ModelRegistry()
    registry.add_config(_make_config())
    order: list[str] = []

    async def mutate() -> None:
        await registry.add_config_async(_make_config(dense_dim=384))
        order.append("writer")

    async def infer() -> None:
        async with registry.execution_lease():
            assert registry.get_config("test").tasks.encode.dense.dim == 384
            order.append("reader")

    async with registry.execution_lease():
        writer = asyncio.create_task(mutate())
        await asyncio.sleep(0)
        reader = asyncio.create_task(infer())
        await asyncio.sleep(0)
        assert order == []
    await asyncio.wait_for(asyncio.gather(writer, reader), 1)
    assert order == ["writer", "reader"]


@pytest.mark.parametrize("mutation", ["add", "rescan"])
@pytest.mark.parametrize("state", ["loaded", "loading", "unloading"])
async def test_sync_configuration_cannot_leave_an_adapter_bound_to_old_options(mutation: str, state: str) -> None:
    registry = ModelRegistry()
    registry.add_config(_make_config())
    if state == "loaded":
        registry._loaded["test"] = MagicMock()
    else:
        getattr(registry, f"_{state}").add("test")
    changed = _make_config(dense_dim=384)
    with pytest.raises(RuntimeError, match="resident model configuration would change"):
        if mutation == "add":
            registry.add_config(changed)
        else:
            registry._models_dir = "/fake/models"
            with patch("sie_server.core.registry.load_model_configs", return_value={"test": changed}):
                registry.rescan_configs()
    assert registry.get_config("test").tasks.encode.dense.dim == 768
    # An unchanged resident config and unrelated additions remain safe.
    registry.add_config(_make_config())
    registry.add_config(_make_config(name="unrelated"))
    assert registry.has_model("unrelated")


class TestAsyncLoading:
    """Tests for async model loading."""

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        """Create a mock adapter."""
        mock = MagicMock()
        mock.capabilities.outputs = ["dense"]
        mock.memory_footprint.return_value = 1_000_000
        return mock

    @pytest.fixture
    def registry_with_model(self, mock_adapter: MagicMock) -> ModelRegistry:
        """Create registry with a model config ready to load."""
        registry = ModelRegistry()
        config = _make_config(name="test-model", hf_id="org/test")
        registry.add_config(config)
        return registry

    async def test_replace_configs_invalidates_when_model_dir_changes(self, tmp_path: Path) -> None:
        """Same config with a new model_dir must update adapter resolution state."""
        registry = ModelRegistry()
        config = _make_config(name="test-model", hf_id="org/test")
        old_dir = tmp_path / "old"
        new_dir = tmp_path / "new"

        await registry.replace_configs_async([config], model_dir=old_dir)
        registry._loaded["test-model"] = MagicMock()
        registry._do_unload = AsyncMock()

        invalidated = await registry.replace_configs_async(
            [_make_config(name="test-model", hf_id="org/test")],
            model_dir=new_dir,
        )

        assert invalidated == {"test-model"}
        assert registry._model_dirs["test-model"] == new_dir
        registry._do_unload.assert_awaited_once_with("test-model", reason="config_change")

    async def test_load_async_basic(self, registry_with_model: ModelRegistry) -> None:
        """Test basic async loading."""
        with patch("sie_server.core.model_loader.load_adapter") as mock_load:
            mock_adapter = MagicMock()
            mock_adapter.memory_footprint.return_value = 1000
            mock_load.return_value = mock_adapter

            adapter = await registry_with_model.load_async("test-model", "cpu")

            assert adapter is mock_adapter
            assert registry_with_model.is_loaded("test-model")
            mock_adapter.load.assert_called_once_with("cpu")

    async def test_load_async_records_managed_duration_outcome(self, registry_with_model: ModelRegistry) -> None:
        telemetry = MagicMock()
        with (
            patch("sie_server.core.model_loader.load_adapter") as mock_load,
            patch("sie_server.core.registry.worker_telemetry", return_value=telemetry),
        ):
            mock_adapter = MagicMock()
            mock_adapter.memory_footprint.return_value = 1000
            mock_load.return_value = mock_adapter

            await registry_with_model.load_async("test-model", "cpu")

        telemetry.model_load_completed.assert_called_once()
        kwargs = telemetry.model_load_completed.call_args.kwargs
        assert kwargs["model"] == "test-model"
        assert kwargs["duration_s"] >= 0
        assert kwargs["outcome"] == "success"
        assert kwargs["stage"] == "total"

    async def test_failed_load_records_managed_error_outcome(self, registry_with_model: ModelRegistry) -> None:
        telemetry = MagicMock()
        with (
            patch("sie_server.core.model_loader.load_adapter", side_effect=RuntimeError("load failed")),
            patch("sie_server.core.registry.worker_telemetry", return_value=telemetry),
            pytest.raises(RuntimeError, match="load failed"),
        ):
            await registry_with_model.load_async("test-model", "cpu")

        telemetry.model_load_completed.assert_called_once()
        kwargs = telemetry.model_load_completed.call_args.kwargs
        assert kwargs["model"] == "test-model"
        assert kwargs["duration_s"] >= 0
        assert kwargs["outcome"] == "error"
        assert kwargs["stage"] == "total"

    async def test_lazy_load_and_registry_eviction_publish_managed_residency(
        self,
        registry_with_model: ModelRegistry,
    ) -> None:
        """The shared loader transition seam covers lazy load and every eviction.

        All async eviction paths funnel through ``_do_unload`` and then
        ``ModelLoader.unregister``, so this exercises the same authoritative
        loaded/memory transitions used by idle, pressure and OOM eviction.
        """
        telemetry = MagicMock()
        with (
            patch("sie_server.core.model_loader.load_adapter") as mock_load,
            patch("sie_server.core.model_loader.worker_telemetry", return_value=telemetry),
        ):
            mock_adapter = MagicMock()
            mock_adapter.memory_footprint.return_value = 1000
            del mock_adapter.aclose_client
            mock_load.return_value = mock_adapter

            await registry_with_model.load_async("test-model", "cpu")
            await registry_with_model._do_unload("test-model")

        assert telemetry.model_residency_changed.call_args_list == [
            call(model="test-model", loaded=True, memory_bytes=1000),
            call(model="test-model", loaded=False, memory_bytes=0),
        ]

    async def test_load_async_returns_existing_if_loaded(self, registry_with_model: ModelRegistry) -> None:
        """Second call to load_async returns existing model without reloading."""
        with patch("sie_server.core.model_loader.load_adapter") as mock_load:
            mock_adapter = MagicMock()
            mock_adapter.memory_footprint.return_value = 1000
            mock_load.return_value = mock_adapter

            # First load
            adapter1 = await registry_with_model.load_async("test-model", "cpu")
            # Second load should return same adapter without reloading
            adapter2 = await registry_with_model.load_async("test-model", "cpu")

            assert adapter1 is adapter2
            # load_adapter should only be called once
            mock_load.assert_called_once()

    async def test_load_async_concurrent_same_model(self, registry_with_model: ModelRegistry) -> None:
        """Two concurrent loads for same model only load once."""
        import asyncio

        load_count = 0
        load_event = asyncio.Event()

        def slow_load(device: str) -> None:
            nonlocal load_count
            load_count += 1
            # Signal that load started
            load_event.set()

        with patch("sie_server.core.model_loader.load_adapter") as mock_load:
            mock_adapter = MagicMock()
            mock_adapter.memory_footprint.return_value = 1000
            mock_adapter.load = slow_load
            mock_load.return_value = mock_adapter

            # Start two concurrent loads
            task1 = asyncio.create_task(registry_with_model.load_async("test-model", "cpu"))
            task2 = asyncio.create_task(registry_with_model.load_async("test-model", "cpu"))

            adapter1, adapter2 = await asyncio.gather(task1, task2)

            # Both should return the same adapter
            assert adapter1 is adapter2
            # Load should only happen once
            assert load_count == 1

    async def test_is_unloading_flag(self, registry_with_model: ModelRegistry) -> None:
        """is_unloading returns correct state."""
        assert not registry_with_model.is_unloading("test-model")

    async def test_is_loading_flag_initial_state(self, registry_with_model: ModelRegistry) -> None:
        """is_loading returns False before load starts."""
        # Model is configured but not loading yet
        assert not registry_with_model.is_loading("test-model")

    async def test_is_loading_flag_cleared_after_load(self, registry_with_model: ModelRegistry) -> None:
        """is_loading returns False after load completes."""
        with patch("sie_server.core.model_loader.load_adapter") as mock_load:
            mock_adapter = MagicMock()
            mock_adapter.memory_footprint.return_value = 1000
            mock_load.return_value = mock_adapter

            await registry_with_model.load_async("test-model", "cpu")

            # After load completes, is_loading should be False
            assert not registry_with_model.is_loading("test-model")
            assert registry_with_model.is_loaded("test-model")

    async def test_is_loading_flag_cleared_on_failure(self, registry_with_model: ModelRegistry) -> None:
        """is_loading is cleared even when load fails."""
        with patch("sie_server.core.model_loader.load_adapter") as mock_load:
            mock_load.side_effect = RuntimeError("Load failed")

            with pytest.raises(RuntimeError, match="Load failed"):
                await registry_with_model.load_async("test-model", "cpu")

            # After failure, is_loading should still be False
            assert not registry_with_model.is_loading("test-model")
            assert not registry_with_model.is_loaded("test-model")

    async def test_unload_async_drains_worker(self, registry_with_model: ModelRegistry) -> None:
        """unload_async stops worker before unloading adapter."""
        with patch("sie_server.core.model_loader.load_adapter") as mock_load:
            mock_adapter = MagicMock()
            mock_adapter.memory_footprint.return_value = 1000
            mock_load.return_value = mock_adapter

            await registry_with_model.load_async("test-model", "cpu")

            # Get the worker
            worker = registry_with_model.get_worker("test-model")
            assert worker is not None

            # Start the worker
            await registry_with_model.start_worker("test-model")

            # Now unload
            await registry_with_model.unload_async("test-model")

            assert not registry_with_model.is_loaded("test-model")
            mock_adapter.unload.assert_called_once()

    async def test_unload_async_closes_client_before_adapter_unload(self, registry_with_model: ModelRegistry) -> None:
        """H5: ``aclose_client`` (HTTP client close) is awaited BEFORE
        ``unload()`` (which terminates the SGLang subprocess). Closing the
        client against a still-live subprocess avoids leaked fds / a wedged
        half-open socket.
        """
        from unittest.mock import AsyncMock

        order: list[str] = []

        with patch("sie_server.core.model_loader.load_adapter") as mock_load:
            mock_adapter = MagicMock()
            mock_adapter.memory_footprint.return_value = 1000

            async def _aclose_client() -> None:
                order.append("aclose_client")

            def _unload() -> None:
                order.append("unload")

            mock_adapter.aclose_client = AsyncMock(side_effect=_aclose_client)
            mock_adapter.unload = MagicMock(side_effect=_unload)
            mock_load.return_value = mock_adapter

            await registry_with_model.load_async("test-model", "cpu")
            await registry_with_model.unload_async("test-model")

        mock_adapter.aclose_client.assert_awaited_once()
        mock_adapter.unload.assert_called_once()
        # Client close strictly precedes subprocess teardown.
        assert order == ["aclose_client", "unload"]

    async def test_unload_async_without_aclose_client_still_unloads(self, registry_with_model: ModelRegistry) -> None:
        """Adapters without ``aclose_client`` (e.g. embedding adapters) still
        unload cleanly — the new close path is opt-in via getattr.
        """
        with patch("sie_server.core.model_loader.load_adapter") as mock_load:
            mock_adapter = MagicMock()
            mock_adapter.capabilities.outputs = ["dense"]
            mock_adapter.memory_footprint.return_value = 1000
            # Simulate an adapter that does NOT expose ``aclose_client``
            # (e.g. an embedding adapter). ``getattr(..., None)`` must
            # short-circuit and unload still runs.
            del mock_adapter.aclose_client
            mock_load.return_value = mock_adapter

            await registry_with_model.load_async("test-model", "cpu")
            await registry_with_model.unload_async("test-model")

            mock_adapter.unload.assert_called_once()
            assert not registry_with_model.is_loaded("test-model")

    async def test_unload_all_async(self, registry_with_model: ModelRegistry) -> None:
        """unload_all_async unloads all models."""
        # Add another model
        config2 = _make_config(name="model-2", hf_id="org/test2")
        registry_with_model.add_config(config2)

        with patch("sie_server.core.model_loader.load_adapter") as mock_load:
            mock_adapter = MagicMock()
            mock_adapter.memory_footprint.return_value = 1000
            mock_load.return_value = mock_adapter

            await registry_with_model.load_async("test-model", "cpu")
            await registry_with_model.load_async("model-2", "cpu")

            assert len(registry_with_model.loaded_model_names) == 2

            await registry_with_model.unload_all_async()

            assert len(registry_with_model.loaded_model_names) == 0

    async def test_load_async_model_not_found_raises(self) -> None:
        """load_async raises KeyError for unknown model."""
        registry = ModelRegistry()

        with pytest.raises(KeyError, match="not found"):
            await registry.load_async("unknown-model", "cpu")

    async def test_load_async_while_unloading_raises(self, registry_with_model: ModelRegistry) -> None:
        """load_async raises RuntimeError if model is being unloaded."""
        # Manually set unloading flag
        registry_with_model._unloading.add("test-model")

        with pytest.raises(RuntimeError, match="currently being unloaded"):
            await registry_with_model.load_async("test-model", "cpu")


class TestMultiDevicePlacement:
    """Tests for whole-model placement across multiple configured devices."""

    @pytest.fixture
    def registry_with_three_models(self) -> Iterator[ModelRegistry]:
        with ExitStack() as stack:
            registry = ModelRegistry(device="cuda", devices=["cuda:0", "cuda:1"])
            for name in ["model-a", "model-b", "model-c"]:
                registry.add_config(_make_config(name=name, hf_id=f"org/{name}"))
            for manager in registry.memory_managers.values():
                stack.enter_context(patch.object(manager, "check_pressure", return_value=False))
            yield registry

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_load_async_places_models_across_devices(
        self,
        mock_load_adapter: MagicMock,
        registry_with_three_models: ModelRegistry,
    ) -> None:
        """Lazy loads distribute whole models across configured devices."""
        adapters = [MagicMock() for _ in range(3)]
        for adapter in adapters:
            adapter.capabilities.outputs = ["dense"]
            adapter.memory_footprint.return_value = 1000
        mock_load_adapter.side_effect = adapters

        await registry_with_three_models.load_async("model-a", "cuda")
        await registry_with_three_models.load_async("model-b", "cuda")
        await registry_with_three_models.load_async("model-c", "cuda")

        assert registry_with_three_models._loaded["model-a"].device == "cuda:0"
        assert registry_with_three_models._loaded["model-b"].device == "cuda:1"
        assert registry_with_three_models._loaded["model-c"].device == "cuda:0"
        adapters[0].load.assert_called_once_with("cuda:0")
        adapters[1].load.assert_called_once_with("cuda:1")
        adapters[2].load.assert_called_once_with("cuda:0")

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_family_request_only_scores_matching_devices(self, mock_load_adapter: MagicMock) -> None:
        """A cuda family request must not select another configured device family."""
        registry = ModelRegistry(device="cuda", devices=["cuda:0", "mps:0"])
        registry.add_config(_make_config(name="model-a", hf_id="org/model-a"))
        for manager in registry.memory_managers.values():
            manager.check_pressure = MagicMock(return_value=False)  # type: ignore[method-assign]
        registry.memory_managers["cuda:0"].register_model("already-loaded")

        adapter = MagicMock()
        adapter.capabilities.outputs = ["dense"]
        adapter.memory_footprint.return_value = 1000
        mock_load_adapter.return_value = adapter

        await registry.load_async("model-a", "cuda")

        assert registry._loaded["model-a"].device == "cuda:0"
        adapter.load.assert_called_once_with("cuda:0")

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_oom_recovery_evicts_only_same_device_siblings(
        self,
        mock_load_adapter: MagicMock,
        registry_with_three_models: ModelRegistry,
    ) -> None:
        """Worker OOM recovery frees memory on the caller's device only."""
        adapters = [MagicMock() for _ in range(3)]
        for adapter in adapters:
            adapter.capabilities.outputs = ["dense"]
            adapter.memory_footprint.return_value = 1000
        mock_load_adapter.side_effect = adapters

        await registry_with_three_models.load_async("model-a", "cuda:0")
        await registry_with_three_models.load_async("model-b", "cuda:1")

        assert (
            await registry_with_three_models.evict_lru_excluding("model-b", timeout_s=1.0)
            == EvictionResult.NO_CANDIDATE
        )
        assert registry_with_three_models.is_loaded("model-a")
        assert registry_with_three_models.is_loaded("model-b")

        await registry_with_three_models.load_async("model-c", "cuda:1")
        assert await registry_with_three_models.evict_lru_excluding("model-b", timeout_s=1.0) == EvictionResult.EVICTED
        assert registry_with_three_models.is_loaded("model-a")
        assert registry_with_three_models.is_loaded("model-b")
        assert not registry_with_three_models.is_loaded("model-c")

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_lru_touch_uses_loaded_model_device_manager(
        self,
        mock_load_adapter: MagicMock,
        registry_with_three_models: ModelRegistry,
    ) -> None:
        """Hot-path LRU touches update the concrete device a model loaded on."""
        adapters = [MagicMock() for _ in range(2)]
        for adapter in adapters:
            adapter.capabilities.outputs = ["dense"]
            adapter.memory_footprint.return_value = 1000
        mock_load_adapter.side_effect = adapters

        await registry_with_three_models.load_async("model-a", "cuda:1")
        await registry_with_three_models.load_async("model-b", "cuda:1")
        manager = registry_with_three_models.memory_managers["cuda:1"]
        assert manager.get_lru_model() == "model-a"

        worker = MagicMock()
        worker.is_running = True
        worker.start = AsyncMock()
        registry_with_three_models._loaded["model-a"].worker = worker
        assert await registry_with_three_models.start_worker("model-a") is worker
        worker.start.assert_not_awaited()
        assert manager.get_lru_model() == "model-b"

        registry_with_three_models.touch_lru("model-b")
        assert manager.get_lru_model() == "model-a"

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_replace_configs_unloads_from_concrete_device_manager(
        self,
        mock_load_adapter: MagicMock,
        registry_with_three_models: ModelRegistry,
    ) -> None:
        """Authoritative config replacement cleans up the loaded model's device LRU."""
        adapter = MagicMock()
        adapter.aclose_client = None
        adapter.capabilities.outputs = ["dense"]
        adapter.memory_footprint.return_value = 1000
        adapter.requires_main_thread = False
        mock_load_adapter.return_value = adapter

        await registry_with_three_models.load_async("model-a", "cuda:1")
        assert registry_with_three_models.memory_managers["cuda:1"].loaded_models == ["model-a"]

        current_configs = registry_with_three_models.get_configs_snapshot()
        invalidated = await registry_with_three_models.replace_configs_async(
            [
                _make_config(name="model-a", hf_id="org/model-a", dense_dim=1024),
                current_configs["model-b"],
                current_configs["model-c"],
            ]
        )

        assert invalidated == {"model-a"}
        assert not registry_with_three_models.is_loaded("model-a")
        assert registry_with_three_models.memory_managers["cuda:1"].loaded_models == []


class TestProactiveEviction:
    """Tests for proactive memory eviction (pre-load and background monitor)."""

    @pytest.fixture
    def mock_adapter_factory(self) -> Callable[[], MagicMock]:
        """Create a factory that returns fresh mock adapters."""

        def make_mock() -> MagicMock:
            mock = MagicMock()
            mock.capabilities.outputs = ["dense"]
            mock.memory_footprint.return_value = 1000
            return mock

        return make_mock

    @pytest.fixture
    def registry_with_models(self, mock_adapter_factory: Callable[[], MagicMock]) -> ModelRegistry:
        """Create registry with 3 model configs."""
        from sie_server.core.memory import MemoryConfig

        registry = ModelRegistry(
            memory_config=MemoryConfig(pressure_threshold=0.85),
        )

        for name in ["model-a", "model-b", "model-c"]:
            config = _make_config(name=name, hf_id=f"org/{name}")
            registry.add_config(config)

        return registry

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_pre_load_eviction_triggers_when_above_threshold(
        self,
        mock_load_adapter: MagicMock,
        registry_with_models: ModelRegistry,
        mock_adapter_factory: Callable[[], MagicMock],
    ) -> None:
        """Pre-load eviction evicts LRU when memory is above threshold."""
        adapters = [mock_adapter_factory() for _ in range(3)]
        mock_load_adapter.side_effect = adapters

        # Load first two models
        await registry_with_models.load_async("model-a", "cpu")
        await registry_with_models.load_async("model-b", "cpu")

        assert registry_with_models.is_loaded("model-a")
        assert registry_with_models.is_loaded("model-b")

        # Mock memory pressure (90% usage, threshold is 85%)
        with patch.object(registry_with_models._memory_manager, "check_pressure", side_effect=[True, False]):
            # Load third model - should trigger eviction of model-a (LRU)
            await registry_with_models.load_async("model-c", "cpu")

        # model-a should be evicted, model-b and model-c loaded
        assert not registry_with_models.is_loaded("model-a")
        assert registry_with_models.is_loaded("model-b")
        assert registry_with_models.is_loaded("model-c")

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_pre_load_eviction_loop_evicts_multiple(
        self,
        mock_load_adapter: MagicMock,
        registry_with_models: ModelRegistry,
        mock_adapter_factory: Callable[[], MagicMock],
    ) -> None:
        """Pre-load eviction can evict multiple models until below threshold."""
        adapters = [mock_adapter_factory() for _ in range(3)]
        mock_load_adapter.side_effect = adapters

        # Load first two models
        await registry_with_models.load_async("model-a", "cpu")
        await registry_with_models.load_async("model-b", "cpu")

        # Mock memory pressure that requires evicting both models
        # check_pressure: True, True, False (evict a, evict b, then ok)
        with patch.object(registry_with_models._memory_manager, "check_pressure", side_effect=[True, True, False]):
            await registry_with_models.load_async("model-c", "cpu")

        # Both model-a and model-b should be evicted
        assert not registry_with_models.is_loaded("model-a")
        assert not registry_with_models.is_loaded("model-b")
        assert registry_with_models.is_loaded("model-c")

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_pre_load_eviction_uses_adapter_load_headroom(
        self, mock_load_adapter: MagicMock, mock_adapter_factory: MagicMock
    ) -> None:
        """Load evicts for adapter-owned headroom, not only current pressure."""
        gb = 1024**3
        registry = ModelRegistry(device="cuda:0")
        registry.add_config(_make_config(name="model-a", hf_id="org/model-a"))
        registry.add_config(_make_config(name="model-c", hf_id="org/model-c"))
        model_a_adapter = mock_adapter_factory()
        model_c_adapter = mock_adapter_factory()
        required_bytes = 9 * gb
        model_c_adapter.load_required_memory_bytes.return_value = required_bytes
        mock_load_adapter.side_effect = [model_a_adapter, model_c_adapter]

        with patch.object(registry._memory_manager, "should_evict_for_load", return_value=False):
            await registry.load_async("model-a", "cuda:0")

        stats = MemoryStats(used_bytes=2 * gb, total_bytes=10 * gb, device_type="cuda")
        with (
            patch.object(registry._memory_manager, "get_stats", return_value=stats),
            patch.object(registry._memory_manager, "should_evict_for_load", side_effect=[True, False]) as should_evict,
        ):
            await registry.load_async("model-c", "cuda:0")

        model_c_adapter.load_required_memory_bytes.assert_called_once_with(
            device_type="cuda",
            device_total_bytes=10 * gb,
        )
        assert should_evict.call_args_list[0].args == (required_bytes,)
        assert not registry.is_loaded("model-a")
        assert registry.is_loaded("model-c")

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_pre_load_eviction_ignores_adapter_load_headroom_exception(
        self, mock_load_adapter: MagicMock, mock_adapter_factory: MagicMock
    ) -> None:
        """A bad adapter headroom hook falls back to pressure-only eviction."""
        gb = 1024**3
        registry = ModelRegistry(device="cuda:0")
        registry.add_config(_make_config(name="model-a", hf_id="org/model-a"))
        adapter = mock_adapter_factory()
        adapter.load_required_memory_bytes.side_effect = RuntimeError("boom")
        mock_load_adapter.return_value = adapter

        stats = MemoryStats(used_bytes=2 * gb, total_bytes=10 * gb, device_type="cuda")
        with (
            patch.object(registry._memory_manager, "get_stats", return_value=stats),
            patch.object(registry._memory_manager, "should_evict_for_load", return_value=False) as should_evict,
        ):
            await registry.load_async("model-a", "cuda:0")

        adapter.load_required_memory_bytes.assert_called_once_with(
            device_type="cuda",
            device_total_bytes=10 * gb,
        )
        should_evict.assert_called_once_with(None)
        assert registry.is_loaded("model-a")

    async def test_background_monitor_loop_runs(self) -> None:
        """Background monitor loop runs and checks pressure periodically."""
        from sie_server.core.memory import MemoryConfig

        # Create registry with short check interval for testing
        registry = ModelRegistry(
            memory_config=MemoryConfig(
                pressure_threshold=0.85,
                memory_check_interval_s=0.005,  # 5ms for fast testing
            ),
        )

        # Track how many times check_pressure is called
        check_count = 0

        def counting_check() -> bool:
            nonlocal check_count
            check_count += 1
            return False  # No pressure, so no eviction needed

        with patch.object(registry._memory_manager, "check_pressure", side_effect=counting_check):
            await registry.start_memory_monitor()
            try:
                await _wait_until(lambda: check_count >= 2, "the monitor checked pressure fewer than twice")
            finally:
                await registry.stop_memory_monitor()

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_memory_monitor_does_not_evict_only_loaded_model(
        self, mock_load_adapter: MagicMock, mock_adapter_factory: MagicMock
    ) -> None:
        """Pressure monitor keeps a sole resident model to avoid reload loops."""
        registry = ModelRegistry(
            memory_config=MemoryConfig(
                pressure_threshold=0.95,
                memory_check_interval_s=0.005,
            ),
        )
        registry.add_config(_make_config(name="model-a", hf_id="org/model-a"))
        mock_adapter = mock_adapter_factory()
        mock_load_adapter.return_value = mock_adapter

        await registry.load_async("model-a", "cpu")
        check_pressure = registry._memory_manager.check_pressure = MagicMock(return_value=True)

        await registry.start_memory_monitor()
        try:
            # A pass checks pressure at most three times before it skips the
            # sole model, so ten checks span several complete passes.
            await _wait_until(lambda: check_pressure.call_count >= 10, "the monitor never completed a pass")
        finally:
            await registry.stop_memory_monitor()

        assert registry.is_loaded("model-a")
        mock_adapter.unload.assert_not_called()

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_memory_monitor_skips_pinned_lru_model(
        self, mock_load_adapter: MagicMock, mock_adapter_factory: MagicMock
    ) -> None:
        """Pressure monitor evicts the oldest non-pinned model, never a pinned LRU."""
        registry = ModelRegistry(
            pinned_models=["model-pinned"],
            memory_config=MemoryConfig(
                pressure_threshold=0.95,
                memory_check_interval_s=0.005,
            ),
        )
        registry.add_config(_make_config(name="model-pinned", hf_id="org/model-pinned"))
        registry.add_config(_make_config(name="model-other", hf_id="org/model-other"))
        adapter_pinned = mock_adapter_factory()
        adapter_other = mock_adapter_factory()
        mock_load_adapter.side_effect = [adapter_pinned, adapter_other]
        other_unloaded = _record_unload(adapter_other)

        await registry.load_async("model-pinned", "cpu")
        await registry.load_async("model-other", "cpu")
        registry._memory_manager.check_pressure = MagicMock(return_value=True)

        await registry.start_memory_monitor()
        try:
            # Eviction drops the model from the registry before its adapter's
            # unload runs on a worker thread: wait, bounded, for the unload.
            deadline = asyncio.get_running_loop().time() + 5
            while not other_unloaded.is_set():
                assert asyncio.get_running_loop().time() < deadline, "the LRU model was never unloaded"
                await asyncio.sleep(0.01)
        finally:
            await registry.stop_memory_monitor()

        assert registry.is_loaded("model-pinned")
        assert not registry.is_loaded("model-other")
        adapter_pinned.unload.assert_not_called()
        adapter_other.unload.assert_called_once()

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_memory_monitor_releases_optional_memory_before_eviction(
        self,
        mock_load_adapter: MagicMock,
        mock_adapter_factory: Callable[[], MagicMock],
    ) -> None:
        """Under pressure, optional memory is released LRU-first before any unload."""
        registry = ModelRegistry(
            memory_config=MemoryConfig(
                pressure_threshold=0.95,
                memory_check_interval_s=0.005,
            ),
        )
        names = ("model-a", "model-b", "model-c")
        for name in names:
            registry.add_config(_make_config(name=name, hf_id=f"org/{name}"))

        order: list[tuple[str, str, str]] = []
        adapters: list[MagicMock] = []
        for name in names:
            adapter = mock_adapter_factory()

            def release(model_name: str = name) -> int:
                order.append(("release", model_name, threading.current_thread().name))
                return 4096

            def unload(model_name: str = name) -> None:
                order.append(("unload", model_name, threading.current_thread().name))

            adapter.release_optional_memory.side_effect = release
            adapter.unload.side_effect = unload
            adapters.append(adapter)
        mock_load_adapter.side_effect = adapters

        registry._memory_manager.check_pressure = MagicMock(return_value=False)
        for name in names:
            await registry.load_async(name, "cpu")
        registry._memory_manager.check_pressure = MagicMock(return_value=True)

        await registry.start_memory_monitor()
        try:
            deadline = asyncio.get_running_loop().time() + 2
            while not any(event[0] == "unload" for event in order):
                if asyncio.get_running_loop().time() > deadline:
                    break
                await asyncio.sleep(0.01)
        finally:
            await registry.stop_memory_monitor()

        first_unload = next(index for index, event in enumerate(order) if event[0] == "unload")
        released = [event for event in order[:first_unload] if event[0] == "release"]
        assert [event[1] for event in released] == list(names)
        assert all("inference" in event[2] for event in released)
        assert order[first_unload][1] == "model-a"

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_memory_monitor_does_not_evict_when_release_clears_pressure(
        self,
        mock_load_adapter: MagicMock,
        mock_adapter_factory: Callable[[], MagicMock],
    ) -> None:
        """A release that clears pressure leaves every model loaded."""
        registry = ModelRegistry(
            memory_config=MemoryConfig(
                pressure_threshold=0.95,
                memory_check_interval_s=0.005,
            ),
        )
        for name in ("model-a", "model-b"):
            registry.add_config(_make_config(name=name, hf_id=f"org/{name}"))

        pressure = False
        events: list[str] = []

        def check_pressure() -> bool:
            return pressure

        def release() -> int:
            nonlocal pressure
            pressure = False
            events.append("release")
            return 4096

        def unload() -> None:
            events.append("unload")

        adapters = [mock_adapter_factory(), mock_adapter_factory()]
        for adapter in adapters:
            adapter.has_releasable_memory.return_value = True
            adapter.release_optional_memory.side_effect = release
            adapter.unload.side_effect = unload
        mock_load_adapter.side_effect = adapters

        registry._memory_manager.check_pressure = MagicMock(side_effect=check_pressure)
        await registry.load_async("model-a", "cpu")
        await registry.load_async("model-b", "cpu")
        pressure = True

        await registry.start_memory_monitor()
        try:
            deadline = asyncio.get_running_loop().time() + 1
            while events != ["release"]:
                if asyncio.get_running_loop().time() > deadline:
                    break
                await asyncio.sleep(0.01)
        finally:
            await registry.stop_memory_monitor()

        assert events == ["release"]
        assert registry.is_loaded("model-a")
        assert registry.is_loaded("model-b")

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_memory_monitor_does_not_lock_a_noop_adapter(
        self,
        mock_load_adapter: MagicMock,
        mock_adapter_factory: Callable[[], MagicMock],
    ) -> None:
        """A no-op adapter is not locked, even while its inference lock is held."""
        registry = ModelRegistry(
            memory_config=MemoryConfig(
                pressure_threshold=0.95,
                memory_check_interval_s=0.005,
            ),
        )
        for name in ("model-a", "model-b"):
            registry.add_config(_make_config(name=name, hf_id=f"org/{name}"))

        adapters = [mock_adapter_factory(), mock_adapter_factory()]
        for adapter in adapters:
            adapter.has_releasable_memory.return_value = False
            adapter.release_optional_memory.side_effect = AssertionError("noop adapter was released")
        mock_load_adapter.side_effect = adapters

        registry._memory_manager.check_pressure = MagicMock(return_value=False)
        await registry.load_async("model-a", "cpu")
        await registry.load_async("model-b", "cpu")
        registry._memory_manager.check_pressure = MagicMock(return_value=True)

        worker = registry._loaded["model-a"].worker
        assert worker is not None
        await worker._adapter_dispatch_lock.acquire()
        try:
            await registry.start_memory_monitor()
            try:
                deadline = asyncio.get_running_loop().time() + 1
                while registry.is_loaded("model-a"):
                    if asyncio.get_running_loop().time() > deadline:
                        break
                    await asyncio.sleep(0.01)
            finally:
                await registry.stop_memory_monitor()
            waiters = worker._adapter_dispatch_lock._waiters
            assert waiters is None or all(waiter.cancelled() for waiter in waiters)
        finally:
            worker._adapter_dispatch_lock.release()

        assert not registry.is_loaded("model-a")
        assert registry.is_loaded("model-b")
        for adapter in adapters:
            adapter.release_optional_memory.assert_not_called()

    @patch("sie_server.core.registry._OPTIONAL_MEMORY_RELEASE_TIMEOUT_S", 0.05)
    @patch("sie_server.core.model_loader.load_adapter")
    async def test_memory_monitor_timeout_does_not_block_or_unload_for_the_timeout(
        self,
        mock_load_adapter: MagicMock,
        mock_adapter_factory: Callable[[], MagicMock],
    ) -> None:
        """A stuck release is abandoned and is not itself a reason to unload."""
        registry = ModelRegistry(
            memory_config=MemoryConfig(
                pressure_threshold=0.95,
                memory_check_interval_s=0.005,
            ),
        )
        for name in ("model-a", "model-b"):
            registry.add_config(_make_config(name=name, hf_id=f"org/{name}"))

        release_gate = threading.Event()
        started = threading.Event()

        def release_a() -> int:
            started.set()
            release_gate.wait()
            return 4096

        def release_b() -> int:
            return 0

        adapter_a = mock_adapter_factory()
        adapter_b = mock_adapter_factory()
        adapter_a.has_releasable_memory.return_value = True
        adapter_b.has_releasable_memory.return_value = True
        adapter_a.release_optional_memory.side_effect = release_a
        adapter_b.release_optional_memory.side_effect = release_b
        mock_load_adapter.side_effect = [adapter_a, adapter_b]
        b_unloaded = _record_unload(adapter_b)

        registry._memory_manager.check_pressure = MagicMock(return_value=False)
        await registry.load_async("model-a", "cpu")
        await registry.load_async("model-b", "cpu")
        registry._memory_manager.check_pressure = MagicMock(return_value=True)

        await registry.start_memory_monitor()
        try:
            # The stuck release must not hold up the eviction: model-b leaves the
            # registry within a second. Its adapter's unload then runs on a
            # worker thread, so wait for that separately, bounded.
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 1
            while registry.is_loaded("model-b"):
                assert loop.time() < deadline, "model-b was not evicted within a second"
                await asyncio.sleep(0.01)
            deadline = loop.time() + 5
            while not b_unloaded.is_set():
                assert loop.time() < deadline, "model-b was never unloaded"
                await asyncio.sleep(0.01)
            assert started.is_set()
            assert registry.is_loaded("model-a")
            assert not registry.is_loaded("model-b")
            adapter_a.unload.assert_not_called()
            adapter_b.unload.assert_called_once()
        finally:
            await registry.stop_memory_monitor()
            release_gate.set()
            pending = [task for task in registry._optional_release_tasks.values() if not task.done()]
            if pending:
                await asyncio.wait_for(asyncio.gather(*pending), 1)

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_memory_monitor_skips_a_busy_model_without_blocking(
        self,
        mock_load_adapter: MagicMock,
        mock_adapter_factory: Callable[[], MagicMock],
    ) -> None:
        """A model whose inference lock is held is skipped, not drained."""
        registry = ModelRegistry(
            memory_config=MemoryConfig(
                pressure_threshold=0.95,
                memory_check_interval_s=0.005,
            ),
        )
        for name in ("model-a", "model-b"):
            registry.add_config(_make_config(name=name, hf_id=f"org/{name}"))

        adapter_a = mock_adapter_factory()
        adapter_b = mock_adapter_factory()
        adapter_a.has_releasable_memory.return_value = True
        adapter_b.has_releasable_memory.return_value = True
        adapter_a.release_optional_memory.side_effect = AssertionError("busy adapter was released")
        adapter_b.release_optional_memory.return_value = 0
        mock_load_adapter.side_effect = [adapter_a, adapter_b]

        registry._memory_manager.check_pressure = MagicMock(return_value=False)
        await registry.load_async("model-a", "cpu")
        await registry.load_async("model-b", "cpu")
        registry._memory_manager.check_pressure = MagicMock(return_value=True)

        worker = registry._loaded["model-a"].worker
        assert worker is not None
        await worker._adapter_dispatch_lock.acquire()
        try:
            await registry.start_memory_monitor()
            try:
                deadline = asyncio.get_running_loop().time() + 1
                while registry.is_loaded("model-a"):
                    if asyncio.get_running_loop().time() > deadline:
                        break
                    await asyncio.sleep(0.01)
            finally:
                await registry.stop_memory_monitor()
        finally:
            worker._adapter_dispatch_lock.release()
            worker._inference_executor.shutdown(wait=False, cancel_futures=True)

        assert not registry.is_loaded("model-a")
        assert registry.is_loaded("model-b")
        adapter_a.release_optional_memory.assert_not_called()

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_memory_monitor_lets_a_batch_recover_from_running_out_of_memory(
        self,
        mock_load_adapter: MagicMock,
        mock_adapter_factory: Callable[[], MagicMock],
    ) -> None:
        """Under pressure, a model is evicted after its batch has recovered, not in the middle of it."""
        registry = ModelRegistry(
            pinned_models=["model-pinned"],
            memory_config=MemoryConfig(pressure_threshold=0.95, memory_check_interval_s=0.005),
        )
        for name in ("model-pinned", "model-busy"):
            registry.add_config(_make_config(name=name, hf_id=f"org/{name}"))
        check_pressure = registry._memory_manager.check_pressure = MagicMock(return_value=False)
        batch_sizes: list[int] = []

        def encode(items: list[Item], *_args: object, **_kwargs: object) -> EncodeOutput:
            batch_sizes.append(len(items))
            # The monitor completes a pass during every forward, also the failing ones.
            seen, deadline = check_pressure.call_count, time.monotonic() + 5
            while check_pressure.call_count < seen + 10 and time.monotonic() < deadline:
                time.sleep(0.001)
            if len(items) > 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return EncodeOutput(dense=np.zeros((1, 3), dtype=np.float32), batch_size=1)

        adapter_busy = mock_adapter_factory()
        adapter_busy.max_concurrent_dispatch.return_value = 1
        adapter_busy.encode.side_effect = encode
        mock_load_adapter.side_effect = [mock_adapter_factory(), adapter_busy]
        unloaded = _record_unload(adapter_busy)
        await registry.load_async("model-pinned", "cpu")
        await registry.load_async("model-busy", "cpu")
        worker = await registry.start_worker("model-busy")
        check_pressure.return_value = True

        batch = asyncio.create_task(
            worker.submit_preformed(
                [make_text_item([1], 0), make_text_item([2], 1)],
                [Item(text="a"), Item(text="b")],
                ["dense"],
            )
        )
        await _wait_until(lambda: worker.has_batch_in_flight, "the batch never started")
        await registry.start_memory_monitor()
        try:
            result = (await asyncio.wait_for(batch, 60)).result()
            await _wait_until(unloaded.is_set, "the idle model was never evicted")
        finally:
            await registry.stop_memory_monitor()

        assert result.output.batch_size == 2
        assert batch_sizes[-2:] == [1, 1]
        assert registry.is_loaded("model-pinned")

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_memory_monitor_waits_for_the_batch_of_the_lru_model(
        self,
        mock_load_adapter: MagicMock,
        mock_adapter_factory: Callable[[], MagicMock],
    ) -> None:
        """No model that was used later is evicted in its place."""
        registry = ModelRegistry(
            memory_config=MemoryConfig(pressure_threshold=0.95, memory_check_interval_s=0.005),
        )
        for name in ("model-busy", "model-recent"):
            registry.add_config(_make_config(name=name, hf_id=f"org/{name}"))
        adapter_busy, adapter_recent = mock_adapter_factory(), mock_adapter_factory()
        mock_load_adapter.side_effect = [adapter_busy, adapter_recent]
        await registry.load_async("model-busy", "cpu")
        await registry.load_async("model-recent", "cpu")
        worker = MagicMock(has_batch_in_flight=True, stop=AsyncMock())
        registry._loaded["model-busy"].worker = worker
        check_pressure = registry._memory_manager.check_pressure = MagicMock(return_value=True)
        unloaded = _record_unload(adapter_busy)

        await registry.start_memory_monitor()
        try:
            await _wait_until(lambda: check_pressure.call_count >= 12, "the monitor never completed a pass")
            assert registry.is_loaded("model-busy")
            assert registry.is_loaded("model-recent")
            worker.has_batch_in_flight = False
            await _wait_until(unloaded.is_set, "the LRU model was never evicted")
        finally:
            await registry.stop_memory_monitor()

        assert registry.is_loaded("model-recent")

    async def test_nonblocking_release_does_not_wait_behind_a_lock_waiter(self) -> None:
        """Release returns when a waiter already owns the next turn of the lock."""
        from sie_server.core.worker import ModelWorker

        adapter = MagicMock()
        adapter.has_releasable_memory.return_value = True
        adapter.release_optional_memory.side_effect = AssertionError("release ran behind a waiter")
        worker = ModelWorker(adapter, model_name="busy")
        await worker._adapter_dispatch_lock.acquire()
        release_waiter = asyncio.Event()
        entered = asyncio.Event()

        async def waiter() -> None:
            entered.set()
            async with worker._adapter_dispatch_lock:
                await release_waiter.wait()

        queued = asyncio.create_task(waiter())
        await entered.wait()
        await asyncio.sleep(0)

        async def release_after_unlock() -> int:
            # Drop the lock without yielding, so ``locked()`` is false while the
            # waiter is still queued. Acquiring would sit behind that waiter.
            worker._adapter_dispatch_lock.release()
            return await worker.release_optional_memory()

        try:
            released = await asyncio.wait_for(release_after_unlock(), 0.5)
            assert released == 0
            adapter.release_optional_memory.assert_not_called()
        finally:
            release_waiter.set()
            await asyncio.wait_for(queued, 1)
            worker._inference_executor.shutdown(wait=False, cancel_futures=True)

    async def test_nonblocking_release_skips_a_worker_with_a_busy_slot(self) -> None:
        """Concurrent dispatch does not collect every slot when one batch is in flight."""
        from sie_server.core.worker import ModelWorker

        class _Wide:
            def max_concurrent_dispatch(self) -> int:
                return 2

            def supports_lora(self) -> bool:
                return False

            def has_releasable_memory(self) -> bool:
                return True

            def release_optional_memory(self) -> int:
                raise AssertionError("release ran while a slot was held")

            def set_active_lora(self, _lora: object) -> None:
                return None

        adapter = _Wide()
        worker = ModelWorker(adapter, model_name="wide")
        await worker._dispatch_slots.acquire()
        try:
            released = await asyncio.wait_for(worker.release_optional_memory(), 0.5)
        finally:
            worker._dispatch_slots.release()
            worker._inference_executor.shutdown(wait=False, cancel_futures=True)

        assert released == 0

    async def test_idle_multi_slot_worker_releases_optional_memory(self) -> None:
        """A wide worker drops optional memory once every dispatch slot is free."""
        from sie_server.core.worker import ModelWorker

        held_during_release: list[int] = []

        class _Wide:
            def max_concurrent_dispatch(self) -> int:
                return 2

            def supports_lora(self) -> bool:
                return False

            def has_releasable_memory(self) -> bool:
                return True

            def release_optional_memory(self) -> int:
                held_during_release.append(worker._dispatch_slots._value)
                return 4096

            def set_active_lora(self, _lora: object) -> None:
                return None

        adapter = _Wide()
        worker = ModelWorker(adapter, model_name="wide")
        try:
            released = await asyncio.wait_for(worker.release_optional_memory(), 0.5)
        finally:
            worker._inference_executor.shutdown(wait=False, cancel_futures=True)

        assert worker._dispatch_width == 2
        assert released == 4096
        assert held_during_release == [0]
        assert worker._dispatch_slots._value == 2

    async def test_release_optional_memory_does_not_count_a_bool_as_bytes(self) -> None:
        """``True`` is an ``int`` subclass and must not count as one released byte."""
        from sie_server.core.worker import ModelWorker

        class _BoolRelease:
            def has_releasable_memory(self) -> bool:
                return True

            def release_optional_memory(self) -> bool:
                return True

            def set_active_lora(self, _lora: object) -> None:
                return None

        worker = ModelWorker(_BoolRelease(), model_name="bool-release")
        try:
            released = await asyncio.wait_for(worker.release_optional_memory(), 0.5)
        finally:
            worker._inference_executor.shutdown(wait=False, cancel_futures=True)

        assert released == 0

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_inflight_release_that_finishes_in_time_returns_its_bytes(
        self,
        mock_load_adapter: MagicMock,
        mock_adapter_factory: Callable[[], MagicMock],
    ) -> None:
        """Joining a release that is already running returns its bytes.

        Eviction skips a model only while that release is still running. A
        join that finishes inside the timeout must leave the model evictable,
        and must not start a second release.
        """
        registry = ModelRegistry()
        registry.add_config(_make_config(name="sibling", hf_id="org/sibling"))
        registry.add_config(_make_config(name="caller", hf_id="org/caller"))
        started = threading.Event()
        release_gate = threading.Event()

        def release_sibling() -> int:
            started.set()
            release_gate.wait(timeout=2)
            return 4096

        sibling = mock_adapter_factory()
        caller = mock_adapter_factory()
        sibling.has_releasable_memory.return_value = True
        caller.has_releasable_memory.return_value = False
        sibling.release_optional_memory.side_effect = release_sibling
        mock_load_adapter.side_effect = [sibling, caller]
        await registry.load_async("sibling", "cpu")
        await registry.load_async("caller", "cpu")
        loaded = registry._loaded["sibling"]
        monitor: asyncio.Task[int] | None = None
        joined_task: asyncio.Task[int] | None = None
        original_unload = registry._do_unload
        try:
            monitor = asyncio.create_task(registry._release_loaded_optional_memory("sibling", loaded))
            deadline = asyncio.get_running_loop().time() + 2
            while not started.is_set():
                if asyncio.get_running_loop().time() > deadline:
                    raise AssertionError("release did not start")
                await asyncio.sleep(0.01)
            joined_task = asyncio.create_task(registry._release_loaded_optional_memory("sibling", loaded))
            await asyncio.sleep(0)
            assert sibling.release_optional_memory.call_count == 1
            assert not registry._optional_release_tasks["sibling"].done()
            release_gate.set()
            joined = await asyncio.wait_for(joined_task, 2)
            first = await asyncio.wait_for(monitor, 2)
            assert joined == 4096
            assert first == 4096
            assert sibling.release_optional_memory.call_count == 1
            assert "sibling" not in registry._optional_release_inflight()
            registry._do_unload = AsyncMock()
            assert await registry.evict_lru_excluding("caller") is EvictionResult.EVICTED
            registry._do_unload.assert_awaited_once_with("sibling", reason="oom_recovery")
        finally:
            release_gate.set()
            registry._do_unload = original_unload
            pending = [task for task in registry._optional_release_tasks.values() if not task.done()]
            for waiter in (monitor, joined_task):
                if waiter is not None and not waiter.done():
                    pending.append(waiter)
            if pending:
                await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), 2)
            await registry.unload_all_async()

    @patch("sie_server.core.registry._OPTIONAL_MEMORY_RELEASE_TIMEOUT_S", 0.05)
    @patch("sie_server.core.model_loader.load_adapter")
    async def test_stuck_inflight_release_stays_excluded_from_eviction(
        self,
        mock_load_adapter: MagicMock,
        mock_adapter_factory: Callable[[], MagicMock],
    ) -> None:
        """A release still running after the join timeout is not evicted.

        Waiting does not cancel the in-flight task. The LRU sibling stays
        excluded, and a later sibling can still be evicted.
        """
        registry = ModelRegistry()
        for name in ("sibling", "free", "caller"):
            registry.add_config(_make_config(name=name, hf_id=f"org/{name}"))
        started = threading.Event()
        release_gate = threading.Event()

        def release_sibling() -> int:
            started.set()
            release_gate.wait(timeout=2)
            return 4096

        sibling = mock_adapter_factory()
        free = mock_adapter_factory()
        caller = mock_adapter_factory()
        sibling.has_releasable_memory.return_value = True
        sibling.release_optional_memory.side_effect = release_sibling
        mock_load_adapter.side_effect = [sibling, free, caller]
        await registry.load_async("sibling", "cpu")
        await registry.load_async("free", "cpu")
        await registry.load_async("caller", "cpu")
        loaded = registry._loaded["sibling"]
        monitor: asyncio.Task[int] | None = None
        original_unload = registry._do_unload
        try:
            monitor = asyncio.create_task(registry._release_loaded_optional_memory("sibling", loaded))
            deadline = asyncio.get_running_loop().time() + 2
            while not started.is_set():
                if asyncio.get_running_loop().time() > deadline:
                    raise AssertionError("release did not start")
                await asyncio.sleep(0.01)
            joined = await registry._release_loaded_optional_memory("sibling", loaded)
            assert joined == 0
            assert sibling.release_optional_memory.call_count == 1
            assert "sibling" in registry._optional_release_inflight()
            registry._do_unload = AsyncMock()
            assert await registry.evict_lru_excluding("caller") is EvictionResult.EVICTED
            registry._do_unload.assert_awaited_once_with("free", reason="oom_recovery")
        finally:
            release_gate.set()
            registry._do_unload = original_unload
            pending = [task for task in registry._optional_release_tasks.values() if not task.done()]
            if monitor is not None and not monitor.done():
                pending.append(monitor)
            if pending:
                await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), 2)
            await registry.unload_all_async()

    async def test_memory_monitor_starts_and_stops(self) -> None:
        """Memory monitor can be started and stopped cleanly."""
        from sie_server.core.memory import MemoryConfig

        registry = ModelRegistry(
            memory_config=MemoryConfig(memory_check_interval_s=0.1),
        )

        assert registry._monitor_task is None
        assert not registry._monitor_running

        await registry.start_memory_monitor()

        assert registry._monitor_task is not None
        assert registry._monitor_running

        await registry.stop_memory_monitor()

        assert registry._monitor_task is None
        assert not registry._monitor_running

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_adapter_unload_called_on_unload(
        self, mock_load_adapter: MagicMock, registry_with_models: ModelRegistry, mock_adapter_factory: MagicMock
    ) -> None:
        """Adapter.unload() is called when model is unloaded.

        Memory cleanup (gc.collect + empty_cache) is the adapter's responsibility.
        See the memory management contract in ModelAdapter docstring (base.py).
        """
        mock_adapter = mock_adapter_factory()
        mock_load_adapter.return_value = mock_adapter

        await registry_with_models.load_async("model-a", "cuda:0")
        await registry_with_models.unload_async("model-a")

        mock_adapter.unload.assert_called_once()


class TestSetPinnedModels:
    """Tests for the runtime pinned-set mutator (gateway -> worker bridge)."""

    def _registry(self, pinned: list[str] | None = None) -> ModelRegistry:
        registry = ModelRegistry(pinned_models=pinned)
        registry.add_config(_make_config(name="model-a", hf_id="org/model-a"))
        registry.add_config(_make_config(name="model-b", hf_id="org/model-b"))
        # Spy on eager-load so tests assert intent without driving real loads.
        registry.start_load_async = AsyncMock(return_value=True)  # type: ignore[method-assign]
        return registry

    async def test_sets_pinned_and_eager_loads_new(self) -> None:
        registry = self._registry()
        result = await registry.set_pinned_models(["model-a"])

        assert result == frozenset({"model-a"})
        assert registry._pinned_models == frozenset({"model-a"})
        registry.start_load_async.assert_awaited_once_with("model-a", "cpu")

    async def test_replaces_set_and_demotes_removed(self) -> None:
        registry = self._registry(pinned=["model-a"])
        registry.start_load_async.reset_mock()

        await registry.set_pinned_models(["model-b"])

        # model-a is no longer pinned (demoted to evictable); model-b is now pinned.
        assert registry._pinned_models == frozenset({"model-b"})
        assert not registry._is_pinned("model-a")
        registry.start_load_async.assert_awaited_once_with("model-b", "cpu")

    async def test_empty_set_unpins_all(self) -> None:
        registry = self._registry(pinned=["model-a"])
        registry.start_load_async.reset_mock()

        await registry.set_pinned_models([])

        assert registry._pinned_models == frozenset()
        registry.start_load_async.assert_not_awaited()

    async def test_idempotent_noop_when_unchanged(self) -> None:
        registry = self._registry(pinned=["model-a"])
        registry.start_load_async.reset_mock()

        await registry.set_pinned_models(["model-a"])

        # Already loaded-or-pinned: unchanged set must not re-trigger eager-load.
        registry.start_load_async.assert_not_awaited()

    async def test_profile_variant_pin_loads_and_protects_the_variant(self) -> None:
        # A non-default profile is a first-class config entry keyed by the full
        # "base:profile" id; pinning it must load/protect the VARIANT, not the base.
        registry = ModelRegistry()
        registry.add_config(_make_config(name="Org/Model-A", hf_id="org/model-a"))
        registry.add_config(_make_config(name="Org/Model-A:fp8", hf_id="org/model-a"))
        registry.start_load_async = AsyncMock(return_value=True)  # type: ignore[method-assign]

        await registry.set_pinned_models(["Org/Model-A:FP8"])

        # Stored as the lowercased profile-qualified id; eager-load targets the variant.
        assert registry._pinned_models == frozenset({"org/model-a:fp8"})
        registry.start_load_async.assert_awaited_once_with("Org/Model-A:fp8", "cpu")
        # The variant is protected from eviction; the base (never pinned) is not.
        assert registry._is_pinned("Org/Model-A:fp8")
        assert not registry._is_pinned("Org/Model-A")

    async def test_default_profile_folds_to_base(self) -> None:
        registry = ModelRegistry()
        registry.add_config(_make_config(name="org/model-a", hf_id="org/model-a"))
        registry.start_load_async = AsyncMock(return_value=True)  # type: ignore[method-assign]

        await registry.set_pinned_models(["org/model-a:default"])

        assert registry._pinned_models == frozenset({"org/model-a"})
        registry.start_load_async.assert_awaited_once_with("org/model-a", "cpu")

    async def test_unknown_config_is_pinned_but_not_loaded(self) -> None:
        registry = self._registry()

        await registry.set_pinned_models(["missing/model"])

        # Pinned (protected if it ever loads) but not eager-loaded (no local config).
        assert registry._pinned_models == frozenset({"missing/model"})
        registry.start_load_async.assert_not_awaited()

    async def test_already_loaded_pinned_not_reloaded(self) -> None:
        registry = self._registry()
        registry._loaded["model-a"] = MagicMock()  # simulate already resident

        await registry.set_pinned_models(["model-a"])

        assert registry._pinned_models == frozenset({"model-a"})
        registry.start_load_async.assert_not_awaited()

    async def test_add_config_eager_loads_already_pinned_model(self) -> None:
        # P1b: a pin recorded before its config arrives must load once the config
        # is added at runtime (default Helm workers receive configs via the sidecar).
        registry = ModelRegistry(pinned_models=["late/model"])
        registry.start_load_async = AsyncMock(return_value=True)  # type: ignore[method-assign]

        # No config yet: nothing to load.
        await registry._eager_load_pinned()
        registry.start_load_async.assert_not_awaited()

        # Config arrives -> add_config schedules a background eager-load reconcile.
        registry.add_config(_make_config(name="late/model", hf_id="late/hf"))
        await _drain_background_tasks(registry)

        registry.start_load_async.assert_any_await("late/model", "cpu")

    async def test_add_config_ignores_non_pinned_model(self) -> None:
        registry = ModelRegistry(pinned_models=["pinned/model"])
        registry.start_load_async = AsyncMock(return_value=True)  # type: ignore[method-assign]

        registry.add_config(_make_config(name="other/model", hf_id="other/hf"))
        await _drain_background_tasks(registry)

        registry.start_load_async.assert_not_awaited()

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_replace_configs_reloads_changed_pinned_model(
        self, mock_load_adapter: MagicMock, mock_adapter_factory: MagicMock
    ) -> None:
        # P1b: replace_configs_async unloads a changed pinned model; it must reload it.
        mock_load_adapter.side_effect = [mock_adapter_factory(), mock_adapter_factory()]
        registry = ModelRegistry(pinned_models=["org/model"])
        registry.add_config(_make_config(name="org/model", hf_id="org/model-hf"))
        await registry.load_async("org/model", "cpu")
        assert registry.is_loaded("org/model")

        # Replace with a semantically-changed config (different dim) -> unload + reload.
        await registry.replace_configs_async([_make_config(name="org/model", hf_id="org/model-hf", dense_dim=512)])
        await _drain_background_tasks(registry)

        assert registry.is_loaded("org/model")

    @patch("sie_server.core.model_loader.load_adapter")
    async def test_replace_configs_loads_newly_known_pinned_model(
        self, mock_load_adapter: MagicMock, mock_adapter_factory: MagicMock
    ) -> None:
        # P1b: a pin whose config first appears via replace_configs must load.
        mock_load_adapter.return_value = mock_adapter_factory()
        registry = ModelRegistry(pinned_models=["org/model"])

        await registry.replace_configs_async([_make_config(name="org/model", hf_id="org/model-hf")])
        await _drain_background_tasks(registry)

        assert registry.is_loaded("org/model")

    @pytest.fixture
    def mock_adapter_factory(self) -> MagicMock:
        def make_mock():
            mock = MagicMock()
            mock.capabilities.outputs = ["dense"]
            mock.memory_footprint.return_value = 1_000_000
            return mock

        return make_mock


# ---- weight downloads run outside the registry load lock ---------------------


class _BlockingDownload:
    """``ensure_model_cached`` stand-in that parks one repo until released."""

    def __init__(self, slow_repo: str) -> None:
        import threading

        self.slow_repo = slow_repo
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, model_id: str, *_args: object, **_kwargs: object) -> Path:
        if model_id == self.slow_repo:
            self.entered.set()
            assert self.release.wait(timeout=10), "download was never released"
        return Path(f"/fake/cache/models--{model_id.replace('/', '--')}")


def _two_model_registry() -> ModelRegistry:
    registry = ModelRegistry()
    registry.add_config(_make_config(name="slow", hf_id="org/slow"))
    registry.add_config(_make_config(name="fast", hf_id="org/fast"))
    return registry


def _adapter_factory() -> Callable[..., MagicMock]:
    def make(*_args: object, **_kwargs: object) -> MagicMock:
        adapter = MagicMock()
        adapter.memory_footprint.return_value = 1000
        return adapter

    return make


async def test_download_of_one_model_does_not_block_another_load(patch_ensure_model_cached: MagicMock) -> None:
    """A cold model's fetch must not serialize a model whose weights are on disk."""
    download = _BlockingDownload("org/slow")
    patch_ensure_model_cached.side_effect = download
    registry = _two_model_registry()
    with patch("sie_server.core.model_loader.load_adapter", side_effect=_adapter_factory()):
        slow = asyncio.create_task(registry.load_async("slow", "cpu"))
        await asyncio.to_thread(download.entered.wait, 5)
        assert registry.is_loading("slow")

        # With the fetch holding the registry lock this would wait on ``slow``.
        await asyncio.wait_for(registry.load_async("fast", "cpu"), timeout=5)
        assert registry.is_loaded("fast")
        assert not registry.is_loaded("slow")

        download.release.set()
        await asyncio.wait_for(slow, timeout=5)
        assert registry.is_loaded("slow")


async def test_download_does_not_block_unload_or_eviction(patch_ensure_model_cached: MagicMock) -> None:
    download = _BlockingDownload("org/slow")
    patch_ensure_model_cached.side_effect = download
    registry = _two_model_registry()
    with patch("sie_server.core.model_loader.load_adapter", side_effect=_adapter_factory()):
        await registry.load_async("fast", "cpu")
        slow = asyncio.create_task(registry.load_async("slow", "cpu"))
        await asyncio.to_thread(download.entered.wait, 5)

        await asyncio.wait_for(registry.unload_async("fast"), timeout=5)
        assert not registry.is_loaded("fast")

        download.release.set()
        await asyncio.wait_for(slow, timeout=5)


async def test_concurrent_loads_of_one_model_fetch_once(patch_ensure_model_cached: MagicMock) -> None:
    download = _BlockingDownload("org/slow")
    patch_ensure_model_cached.side_effect = download
    registry = _two_model_registry()
    with patch("sie_server.core.model_loader.load_adapter", side_effect=_adapter_factory()):
        first = asyncio.create_task(registry.load_async("slow", "cpu"))
        second = asyncio.create_task(registry.load_async("slow", "cpu"))
        await asyncio.to_thread(download.entered.wait, 5)
        download.release.set()
        adapters = await asyncio.wait_for(asyncio.gather(first, second), timeout=5)
        assert adapters[0] is adapters[1]
        slow_fetches = [c for c in patch_ensure_model_cached.call_args_list if c.args and c.args[0] == "org/slow"]
        assert len(slow_fetches) == 1


async def test_config_replaced_during_download_is_not_registered(
    patch_ensure_model_cached: MagicMock, tmp_path: Path
) -> None:
    """A config swapped out under a parked download never gets an adapter registered from the old one."""
    download = _BlockingDownload("org/slow")
    patch_ensure_model_cached.side_effect = download
    registry = _two_model_registry()
    with patch("sie_server.core.model_loader.load_adapter", side_effect=_adapter_factory()):
        slow = asyncio.create_task(registry.load_async("slow", "cpu"))
        await asyncio.to_thread(download.entered.wait, 5)

        # Same name, different config: what hot reload does under the load lock.
        await registry.replace_configs_async(
            [_make_config(name="slow", hf_id="org/slow", max_sequence_length=4096)],
            model_dir=tmp_path,
        )
        download.release.set()
        with pytest.raises(RuntimeError, match="changed"):
            await asyncio.wait_for(slow, timeout=5)
        assert not registry.is_loaded("slow")
        assert not registry.is_loading("slow")


@pytest.mark.parametrize("removed", [False, True])
async def test_stale_background_download_does_not_poison_future_loads(
    patch_ensure_model_cached: MagicMock, removed: bool
) -> None:
    download = _BlockingDownload("org/slow")
    patch_ensure_model_cached.side_effect = download
    registry = _two_model_registry()
    replacement = _make_config(name="slow", hf_id="org/slow", max_sequence_length=4096)
    with patch("sie_server.core.model_loader.load_adapter", side_effect=_adapter_factory()) as load_adapter:
        assert await registry.start_load_async("slow", "cpu")
        try:
            assert await asyncio.to_thread(download.entered.wait, 5)
            await registry.replace_configs_async([] if removed else [replacement])
        finally:
            download.release.set()
        await asyncio.wait_for(_drain_background_tasks(registry), timeout=5)

        assert not registry.is_loaded("slow")
        assert not registry.is_loading("slow")
        assert registry.get_failure("slow") is None
        load_adapter.assert_not_called()

        if removed:
            await registry.add_config_async(replacement)
        assert await registry.start_load_async("slow", "cpu")
        await asyncio.wait_for(_drain_background_tasks(registry), timeout=5)
        assert registry.is_loaded("slow")
        assert registry.get_failure("slow") is None
        load_adapter.assert_called_once()


async def test_identical_config_reapplied_during_download_still_loads(patch_ensure_model_cached: MagicMock) -> None:
    """Re-applying an unchanged config replaces the object but must not fail the load."""
    download = _BlockingDownload("org/slow")
    patch_ensure_model_cached.side_effect = download
    registry = _two_model_registry()
    with patch("sie_server.core.model_loader.load_adapter", side_effect=_adapter_factory()):
        slow = asyncio.create_task(registry.load_async("slow", "cpu"))
        await asyncio.to_thread(download.entered.wait, 5)

        await registry.add_config_async(_make_config(name="slow", hf_id="org/slow"))
        download.release.set()
        await asyncio.wait_for(slow, timeout=5)
        assert registry.is_loaded("slow")


def test_loader_shutdown_closes_the_download_executor() -> None:
    from sie_server.core.model_loader import ModelLoader

    loader = ModelLoader(preprocessor_registry=MagicMock(), postprocessor_registry=MagicMock(), all_configs={})
    loader.shutdown()
    with pytest.raises(RuntimeError):
        loader._download_executor.submit(lambda: None)
