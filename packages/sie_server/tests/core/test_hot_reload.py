"""Tests for HotReloader and hot reload logic.

These tests are designed to be fast by:
- Testing internal methods directly
- Mocking the FileWatcher to avoid real file system watching
- Using mock.patch for asyncio.sleep to make it instant
- No time.sleep() or asyncio.sleep() calls in actual test code
"""

import sys
import tempfile
from collections.abc import Generator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from sie_server.core.hot_reload import (
    HotReloadConfig,
    HotReloader,
    ReloadResult,
    ReloadStatus,
)
from sie_server.core.loader import load_model_config
from sie_server.core.registry import ModelRegistry
from sie_server.core.watcher import ChangeType, ModelChange


class TestReloadResult:
    """Tests for ReloadResult dataclass."""

    def test_success_result(self) -> None:
        """Test successful reload result."""
        result = ReloadResult(
            model_name="test-model",
            status=ReloadStatus.SUCCESS,
            change_type=ChangeType.MODIFIED,
        )

        assert result.model_name == "test-model"
        assert result.status == ReloadStatus.SUCCESS
        assert result.change_type == ChangeType.MODIFIED
        assert result.error is None

    def test_failed_result(self) -> None:
        """Test failed reload result."""
        result = ReloadResult(
            model_name="test-model",
            status=ReloadStatus.FAILED,
            change_type=ChangeType.MODIFIED,
            error="Something went wrong",
        )

        assert result.status == ReloadStatus.FAILED
        assert result.error == "Something went wrong"


class TestHotReloadConfig:
    """Tests for HotReloadConfig."""

    def test_defaults(self) -> None:
        """Test default configuration values."""
        config = HotReloadConfig()

        assert config.debounce_seconds == 1.0
        assert config.drain_timeout_seconds == 30.0
        assert config.enabled is True

    def test_custom_values(self) -> None:
        """Test custom configuration values."""
        config = HotReloadConfig(
            debounce_seconds=0.5,
            drain_timeout_seconds=10.0,
            enabled=False,
        )

        assert config.debounce_seconds == 0.5
        assert config.drain_timeout_seconds == 10.0
        assert config.enabled is False


class TestHotReloader:
    """Tests for HotReloader - unit tests using mocks."""

    @pytest.fixture
    def temp_models_dir(self) -> Generator[Path, None, None]:
        """Create a temporary models directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()
            yield models_dir

    @pytest.fixture
    def mock_registry(self) -> MagicMock:
        """Create a mock ModelRegistry."""
        registry = MagicMock(spec=ModelRegistry)
        registry.is_loaded.return_value = False
        registry.has_model.return_value = False
        registry.get_worker.return_value = None
        registry._configs = {}
        registry._model_dirs = {}
        registry.add_config_async = AsyncMock()  # type: ignore[method-assign]
        registry.load_async = AsyncMock()  # type: ignore[method-assign]
        registry.unload_async = AsyncMock()  # type: ignore[method-assign]
        registry.remove_config_async = AsyncMock(return_value=set())  # type: ignore[method-assign]
        return registry

    @pytest.fixture
    def reloader(self, temp_models_dir: Path, mock_registry: MagicMock) -> HotReloader:
        """Create a HotReloader for testing."""
        config = HotReloadConfig(debounce_seconds=0.1)
        return HotReloader(
            registry=mock_registry,
            models_dir=temp_models_dir,
            device="cpu",
            config=config,
        )

    def test_init(self, temp_models_dir: Path, mock_registry: MagicMock) -> None:
        """Test initialization."""
        reloader = HotReloader(mock_registry, temp_models_dir)

        assert reloader.models_dir.resolve() == temp_models_dir.resolve()
        assert not reloader.is_running

    @pytest.mark.asyncio
    async def test_start_stop(self, reloader: HotReloader) -> None:
        """Test starting and stopping the reloader."""
        assert not reloader.is_running

        # Mock the watcher to avoid real file system watching
        with patch.object(reloader._watcher, "start"), patch.object(reloader._watcher, "stop"):
            await reloader.start()
            assert reloader.is_running

            await reloader.stop()
            assert not reloader.is_running

    @pytest.mark.asyncio
    async def test_start_disabled(self, temp_models_dir: Path, mock_registry: MagicMock) -> None:
        """Test that disabled reloader doesn't start."""
        config = HotReloadConfig(enabled=False)
        reloader = HotReloader(mock_registry, temp_models_dir, config=config)

        await reloader.start()

        # Should not be running when disabled
        assert not reloader.is_running

    @pytest.mark.asyncio
    async def test_start_idempotent(self, reloader: HotReloader) -> None:
        """Test starting twice is a no-op."""
        with patch.object(reloader._watcher, "start"), patch.object(reloader._watcher, "stop"):
            await reloader.start()
            await reloader.start()  # Should not raise

            assert reloader.is_running
            await reloader.stop()

    @pytest.mark.asyncio
    async def test_stop_idempotent(self, reloader: HotReloader) -> None:
        """Test stopping when not running is a no-op."""
        await reloader.stop()  # Should not raise
        assert not reloader.is_running

    def test_is_model_reloading(self, reloader: HotReloader) -> None:
        """Test checking if model is being reloaded."""
        assert not reloader.is_model_reloading("test-model")

        reloader._reloading.add("test-model")
        assert reloader.is_model_reloading("test-model")

        reloader._reloading.discard("test-model")
        assert not reloader.is_model_reloading("test-model")


class TestHotReloaderHandlers:
    """Tests for HotReloader change handlers - direct method testing."""

    @pytest.fixture
    def temp_models_dir(self) -> Generator[Path, None, None]:
        """Create a temporary models directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()
            yield models_dir

    @pytest.fixture
    def mock_registry(self) -> MagicMock:
        """Create a mock ModelRegistry."""
        registry = MagicMock(spec=ModelRegistry)
        registry.is_loaded.return_value = False
        registry.has_model.return_value = False
        registry.get_worker.return_value = None
        registry._configs = {}
        registry._model_dirs = {}
        registry.add_config_async = AsyncMock()  # type: ignore[method-assign]
        registry.load_async = AsyncMock()  # type: ignore[method-assign]
        registry.unload_async = AsyncMock()  # type: ignore[method-assign]
        registry.remove_config_async = AsyncMock(return_value=set())  # type: ignore[method-assign]
        return registry

    @pytest.mark.asyncio
    async def test_handle_model_added(self, temp_models_dir: Path, mock_registry: MagicMock) -> None:
        """Test _handle_added registers new model config."""
        # Create flat YAML config file
        config_file = temp_models_dir / "new-model.yaml"
        config_file.write_text(
            "sie_id: new-model\n"
            "hf_id: BAAI/bge-m3\n"
            "inputs:\n"
            "  text: true\n"
            "tasks:\n"
            "  encode:\n"
            "    dense:\n"
            "      dim: 1024\n"
            "max_sequence_length: 512\n"
            "profiles:\n"
            "  default:\n"
            "    max_batch_tokens: 16384\n"
            "    adapter_path: sie_server.adapters.bge_m3:BGEM3Adapter\n"
            "    adapter_options:\n"
            "      loadtime: {}\n"
            "      runtime: {}\n"
        )

        config = HotReloadConfig(debounce_seconds=0)
        reloader = HotReloader(mock_registry, temp_models_dir, config=config)

        change = ModelChange(
            model_name="new-model",
            change_type=ChangeType.ADDED,
            path=config_file,
        )

        # Call handler directly
        result = await reloader._handle_model_added(change)

        assert result.status == ReloadStatus.SUCCESS
        mock_registry.add_config_async.assert_awaited_once()
        call_args = mock_registry.add_config_async.call_args
        assert call_args[0][0].name == "new-model"

    @pytest.mark.asyncio
    async def test_handle_model_modified_not_loaded(self, temp_models_dir: Path, mock_registry: MagicMock) -> None:
        """Test _handle_modified when model is not loaded."""
        # Create flat YAML config file
        config_file = temp_models_dir / "existing-model.yaml"
        config_file.write_text(
            "sie_id: existing-model\n"
            "hf_id: BAAI/bge-m3\n"
            "inputs:\n"
            "  text: true\n"
            "tasks:\n"
            "  encode:\n"
            "    dense:\n"
            "      dim: 1024\n"
            "max_sequence_length: 512\n"
            "profiles:\n"
            "  default:\n"
            "    max_batch_tokens: 16384\n"
            "    adapter_path: sie_server.adapters.bge_m3:BGEM3Adapter\n"
            "    adapter_options:\n"
            "      loadtime: {}\n"
            "      runtime: {}\n"
        )

        mock_registry.is_loaded.return_value = False
        mock_registry.has_model.return_value = True

        config = HotReloadConfig(debounce_seconds=0)
        reloader = HotReloader(mock_registry, temp_models_dir, config=config)

        change = ModelChange(
            model_name="existing-model",
            change_type=ChangeType.MODIFIED,
            path=config_file,
        )

        result = await reloader._handle_model_modified(change)

        assert result.status == ReloadStatus.SUCCESS
        # Should not unload (wasn't loaded)
        mock_registry.unload_async.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_handle_model_modified_was_loaded(self, temp_models_dir: Path, mock_registry: MagicMock) -> None:
        """Test _handle_modified when model is loaded - triggers reload."""
        # Create flat YAML config file
        config_file = temp_models_dir / "loaded-model.yaml"
        config_file.write_text(
            "sie_id: loaded-model\n"
            "hf_id: BAAI/bge-m3\n"
            "inputs:\n"
            "  text: true\n"
            "tasks:\n"
            "  encode:\n"
            "    dense:\n"
            "      dim: 1024\n"
            "max_sequence_length: 512\n"
            "profiles:\n"
            "  default:\n"
            "    max_batch_tokens: 16384\n"
            "    adapter_path: sie_server.adapters.bge_m3:BGEM3Adapter\n"
            "    adapter_options:\n"
            "      loadtime: {}\n"
            "      runtime: {}\n"
        )

        mock_registry.is_loaded.return_value = True
        mock_registry.has_model.return_value = True

        # Mock worker with no pending requests
        mock_worker = MagicMock()
        mock_worker.is_running = True
        mock_worker.pending_count = 0
        mock_registry.get_worker.return_value = mock_worker

        config = HotReloadConfig(debounce_seconds=0)
        reloader = HotReloader(mock_registry, temp_models_dir, device="cpu", config=config)

        change = ModelChange(
            model_name="loaded-model",
            change_type=ChangeType.MODIFIED,
            path=config_file,
        )

        result = await reloader._handle_model_modified(change)

        assert result.status == ReloadStatus.SUCCESS
        mock_registry.unload_async.assert_awaited_once_with("loaded-model")
        mock_registry.load_async.assert_awaited_once_with("loaded-model", "cpu")

    @pytest.mark.asyncio
    async def test_handle_model_deleted(self, temp_models_dir: Path, mock_registry: MagicMock) -> None:
        """Test _handle_deleted unloads and removes model."""
        # Mock that model is registered and loaded
        mock_registry.has_model.return_value = True
        mock_registry.is_loaded.return_value = True
        mock_registry.remove_config_async.return_value = {"delete-model"}

        # Mock worker with no pending requests
        mock_worker = MagicMock()
        mock_worker.is_running = True
        mock_worker.pending_count = 0
        mock_registry.get_worker.return_value = mock_worker

        # Setup _configs dict for deletion
        mock_registry._configs = {"delete-model": MagicMock()}
        mock_registry._model_dirs = {"delete-model": temp_models_dir / "delete-model"}

        config = HotReloadConfig(debounce_seconds=0)
        reloader = HotReloader(mock_registry, temp_models_dir, config=config)

        change = ModelChange(
            model_name="delete-model",
            change_type=ChangeType.DELETED,
            path=temp_models_dir / "delete-model.yaml",
        )

        result = await reloader._handle_model_deleted(change)

        assert result.status == ReloadStatus.SUCCESS
        mock_registry.remove_config_async.assert_awaited_once_with("delete-model")
        mock_registry.unload_async.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_drain_requests(self, temp_models_dir: Path, mock_registry: MagicMock) -> None:
        """Test _drain_requests waits for pending requests to complete."""
        # Mock worker with pending requests that drain over time
        pending_counts = [3, 2, 1, 0]

        mock_worker = MagicMock()
        mock_worker.is_running = True

        def get_pending() -> int:
            if pending_counts:
                return pending_counts.pop(0)
            return 0

        type(mock_worker).pending_count = property(lambda self: get_pending())
        mock_registry.get_worker.return_value = mock_worker

        config = HotReloadConfig(debounce_seconds=0, drain_timeout_seconds=1.0)
        reloader = HotReloader(mock_registry, temp_models_dir, config=config)

        # Patch asyncio.sleep to be instant
        with patch("sie_server.core.hot_reload.asyncio.sleep", new_callable=AsyncMock):
            await reloader._drain_requests("test-model")

        # All pending counts should have been consumed (drain polled until 0)
        assert len(pending_counts) == 0

    @pytest.mark.asyncio
    async def test_drain_requests_timeout(self, temp_models_dir: Path, mock_registry: MagicMock) -> None:
        """Test _drain_requests handles timeout when requests don't drain."""
        # Mock worker that never drains
        mock_worker = MagicMock()
        mock_worker.is_running = True
        mock_worker.pending_count = 5  # Always has pending

        mock_registry.get_worker.return_value = mock_worker

        config = HotReloadConfig(debounce_seconds=0, drain_timeout_seconds=0.01)
        reloader = HotReloader(mock_registry, temp_models_dir, config=config)

        # Mock sleep to be instant so test completes quickly
        with patch("sie_server.core.hot_reload.asyncio.sleep", new_callable=AsyncMock):
            await reloader._drain_requests("test-model")

        # Should complete without hanging (timeout reached)


class TestSlashInModelName:
    """A real registry and real files, for the names the catalog uses."""

    @staticmethod
    def _write(models_dir: Path, model_id: str, max_sequence_length: int, *profiles: str) -> Path:
        path = models_dir / f"{model_id.replace('/', '__')}.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "sie_id": model_id,
                    "package_backed": True,
                    "tasks": {"extract": {}},
                    "max_sequence_length": max_sequence_length,
                    "profiles": {
                        profile: {
                            "max_batch_tokens": 1024,
                            "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter",
                        }
                        for profile in profiles or ("default",)
                    },
                }
            )
        )
        return path

    @staticmethod
    def _reloader(
        models_dir: Path, model_filter: list[str] | None = None, pool_name: str | None = None
    ) -> tuple[HotReloader, ModelRegistry]:
        registry = ModelRegistry(models_dir=models_dir, device="cpu", model_filter=model_filter, pool_name=pool_name)
        return HotReloader(registry, models_dir), registry

    @staticmethod
    async def _change(reloader: HotReloader, path: Path, change_type: ChangeType) -> ReloadResult:
        name = reloader._watcher._extract_model_name(path)
        assert name is not None
        return await reloader._process_reload(ModelChange(model_name=name, change_type=change_type, path=path))

    @pytest.mark.asyncio
    async def test_an_edited_config_is_applied(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, "org/model", 128)
        reloader, registry = self._reloader(tmp_path)
        self._write(tmp_path, "org/model", 256)

        result = await self._change(reloader, path, ChangeType.MODIFIED)

        assert (result.status, result.model_name) == (ReloadStatus.SUCCESS, "org/model")
        assert registry.get_config("org/model").max_sequence_length == 256

    @pytest.mark.asyncio
    async def test_a_loaded_model_is_loaded_again(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, "org/model", 128)
        reloader, registry = self._reloader(tmp_path)
        before = await registry.load_async("org/model", "cpu")
        self._write(tmp_path, "org/model", 256)

        result = await self._change(reloader, path, ChangeType.MODIFIED)

        assert result.status == ReloadStatus.SUCCESS
        assert registry.is_loaded("org/model")
        assert registry.get("org/model") is not before
        await registry.unload_async("org/model")

    @pytest.mark.asyncio
    async def test_a_config_without_a_default_profile_is_applied(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, "org/model", 128, "fast")
        reloader, registry = self._reloader(tmp_path)
        self._write(tmp_path, "org/model", 256, "fast")

        result = await self._change(reloader, path, ChangeType.MODIFIED)

        assert result.status == ReloadStatus.SUCCESS
        assert registry.get_config("org/model:fast").max_sequence_length == 256

    @pytest.mark.asyncio
    async def test_a_deleted_config_is_removed(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, "org/model", 128)
        reloader, registry = self._reloader(tmp_path)
        path.unlink()

        result = await self._change(reloader, path, ChangeType.DELETED)

        assert (result.status, result.model_name) == (ReloadStatus.SUCCESS, "org/model")
        assert registry.model_names == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("change_type", [ChangeType.ADDED, ChangeType.DELETED])
    async def test_a_save_that_replaces_the_file_is_an_edit(self, tmp_path: Path, change_type: ChangeType) -> None:
        path = self._write(tmp_path, "org/model", 128)
        reloader, registry = self._reloader(tmp_path)
        await registry.load_async("org/model", "cpu")
        self._write(tmp_path, "org/model", 256)

        result = await self._change(reloader, path, change_type)

        assert (result.status, result.change_type) == (ReloadStatus.SUCCESS, ChangeType.MODIFIED)
        assert registry.get_config("org/model").max_sequence_length == 256
        assert registry.is_loaded("org/model")
        await registry.unload_async("org/model")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("file_name", ["adapter.py", "notes.yaml"])
    async def test_a_model_stays_when_only_a_file_in_its_folder_is_deleted(
        self, tmp_path: Path, file_name: str
    ) -> None:
        self._write(tmp_path, "org/model", 128)
        reloader, registry = self._reloader(tmp_path)

        await self._change(reloader, tmp_path / "org__model" / file_name, ChangeType.DELETED)

        assert registry.model_names == ["org/model"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("change_type", [ChangeType.ADDED, ChangeType.MODIFIED])
    async def test_an_updated_config_map_is_applied(self, tmp_path: Path, change_type: ChangeType) -> None:
        for revision, length in (("..first", 128), ("..second", 256)):
            (tmp_path / revision).mkdir()
            self._write(tmp_path / revision, "org/model", length)
        data = tmp_path / "..data"
        data.symlink_to("..first")
        (tmp_path / "org__model.yaml").symlink_to("..data/org__model.yaml")
        reloader, registry = self._reloader(tmp_path)
        await registry.load_async("org/model", "cpu")
        data.unlink()
        data.symlink_to("..second")

        result = await self._change(reloader, tmp_path / "..second" / "org__model.yaml", change_type)

        assert (result.status, result.model_name) == (ReloadStatus.SUCCESS, "org/model")
        assert registry.get_config("org/model").max_sequence_length == 256
        assert registry.is_loaded("org/model")
        await registry.unload_async("org/model")

    @pytest.mark.asyncio
    async def test_a_new_model_is_served_when_its_events_end_with_the_adapter(self, tmp_path: Path) -> None:
        reloader, registry = self._reloader(tmp_path)
        self._write(tmp_path, "org/new", 128)
        adapter = tmp_path / "org__new" / "adapter.py"
        adapter.parent.mkdir()
        adapter.write_text("")

        result = await self._change(reloader, adapter, ChangeType.ADDED)

        assert (result.status, result.model_name) == (ReloadStatus.SUCCESS, "org/new")
        assert registry.model_names == ["org/new"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_filter", [None, ["org/model"]])
    async def test_a_model_moved_to_another_pool_can_come_back(
        self, tmp_path: Path, model_filter: list[str] | None
    ) -> None:
        path = self._write(tmp_path, "org/model", 128)
        reloader, registry = self._reloader(tmp_path, model_filter, pool_name="default")
        original = path.read_text()
        path.write_text(original + "pool: elsewhere\n")
        await self._change(reloader, path, ChangeType.MODIFIED)
        assert registry.model_names == []
        path.write_text(original)

        result = await self._change(reloader, path, ChangeType.MODIFIED)

        assert result.status == ReloadStatus.SUCCESS
        assert registry.model_names == ["org/model"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("change_type", [ChangeType.ADDED, ChangeType.MODIFIED])
    async def test_an_edit_does_not_serve_a_model_that_was_filtered_out(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, change_type: ChangeType
    ) -> None:
        self._write(tmp_path, "org/model", 128)
        path = self._write(tmp_path, "org/other", 128)
        reloader, registry = self._reloader(tmp_path, ["org/model"])
        self._write(tmp_path, "org/other", 256, "default", "new")
        # The lease would hold up requests, and nothing changes here.
        registry._config_mutation_lease = MagicMock(side_effect=AssertionError)  # type: ignore[method-assign]

        with caplog.at_level("INFO", logger="sie_server.core.hot_reload"):
            result = await self._change(reloader, path, change_type)
            reloader._log_reload_result(result)

        assert result.status == ReloadStatus.SKIPPED
        assert registry.model_names == ["org/model"]
        assert f"Reload skipped: {change_type.value} org/other - this server does not serve the model" in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("change_type", [ChangeType.ADDED, ChangeType.MODIFIED])
    @pytest.mark.parametrize("model_id", ["model", "org/model"])
    @pytest.mark.parametrize("profile", ["", ":fast"])
    async def test_an_edit_does_not_serve_a_profile_that_was_filtered_out(
        self, tmp_path: Path, change_type: ChangeType, model_id: str, profile: str
    ) -> None:
        served = f"{model_id}{profile}"
        path = self._write(tmp_path, model_id, 128, "default", "fast", "slow")
        reloader, registry = self._reloader(tmp_path, [served])
        self._write(tmp_path, model_id, 256, "default", "fast", "slow", "new")

        result = await self._change(reloader, path, change_type)

        assert result.status == ReloadStatus.SUCCESS
        assert set(registry.model_names) == {served, f"{model_id}:new"}
        assert registry.get_config(served).max_sequence_length == 256

    @pytest.mark.asyncio
    async def test_a_filter_name_without_a_model_at_startup_admits_only_that_name(self, tmp_path: Path) -> None:
        # Without a default profile the file has no ``org/model``, so the filter matches nothing.
        path = self._write(tmp_path, "org/model", 128, "fast")
        reloader, registry = self._reloader(tmp_path, ["org/model"])
        assert registry.model_names == []

        self._write(tmp_path, "org/model", 128, "fast", "slow")
        result = await self._change(reloader, path, ChangeType.MODIFIED)
        assert result.status == ReloadStatus.SKIPPED
        assert registry.model_names == []

        self._write(tmp_path, "org/model", 128, "default", "fast", "slow")
        await self._change(reloader, path, ChangeType.MODIFIED)
        assert registry.model_names == ["org/model"]

        path.unlink()
        await self._change(reloader, path, ChangeType.DELETED)
        assert registry.model_names == []
        self._write(tmp_path, "org/model", 128, "default", "fast", "slow")
        await self._change(reloader, path, ChangeType.ADDED)
        assert registry.model_names == ["org/model"]

    @pytest.mark.asyncio
    async def test_a_renamed_profile_is_served_under_its_new_name(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, "org/model", 128, "default", "fast")
        reloader, registry = self._reloader(tmp_path, ["org/model:fast"])
        self._write(tmp_path, "org/model", 128, "default", "renamed")

        await self._change(reloader, path, ChangeType.MODIFIED)

        assert registry.model_names == ["org/model:renamed"]

    @pytest.mark.asyncio
    async def test_a_model_added_while_running_can_be_deleted_and_written_again(self, tmp_path: Path) -> None:
        self._write(tmp_path, "org/model", 128)
        reloader, registry = self._reloader(tmp_path, ["org/model"])
        path = self._write(tmp_path, "org/new", 128)
        await self._change(reloader, path, ChangeType.ADDED)
        registry.rescan_configs()
        path.unlink()
        await self._change(reloader, path, ChangeType.DELETED)
        assert registry.model_names == ["org/model"]
        self._write(tmp_path, "org/new", 128)

        await self._change(reloader, path, ChangeType.ADDED)

        assert set(registry.model_names) == {"org/model", "org/new"}

    @pytest.mark.asyncio
    async def test_without_a_filter_an_edit_adds_a_new_profile(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, "org/model", 128)
        reloader, registry = self._reloader(tmp_path)
        self._write(tmp_path, "org/model", 128, "default", "new")

        await self._change(reloader, path, ChangeType.MODIFIED)

        assert set(registry.model_names) == {"org/model", "org/model:new"}

    @pytest.mark.asyncio
    async def test_an_edit_keeps_a_profile_that_was_added_while_running(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, "org/model", 128, "default", "fast")
        reloader, registry = self._reloader(tmp_path, ["org/model"])
        await registry.add_config_async(load_model_config(path))
        assert set(registry.model_names) == {"org/model", "org/model:fast"}
        self._write(tmp_path, "org/model", 256, "default", "fast")

        await self._change(reloader, path, ChangeType.MODIFIED)

        assert set(registry.model_names) == {"org/model", "org/model:fast"}
        assert registry.get_config("org/model:fast").max_sequence_length == 256

    @pytest.mark.asyncio
    async def test_a_new_file_is_served_when_its_events_end_in_an_edit(self, tmp_path: Path) -> None:
        self._write(tmp_path, "org/model", 128)
        reloader, registry = self._reloader(tmp_path, ["org/model"])
        path = self._write(tmp_path, "org/new", 128)

        result = await self._change(reloader, path, ChangeType.MODIFIED)

        assert result.status == ReloadStatus.SUCCESS
        assert set(registry.model_names) == {"org/model", "org/new"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("change_type", [ChangeType.ADDED, ChangeType.MODIFIED])
    async def test_a_custom_adapter_is_found_after_a_reload(self, tmp_path: Path, change_type: ChangeType) -> None:
        path = self._write(tmp_path, "org/model", 128)
        reloader, registry = self._reloader(tmp_path)

        await self._change(reloader, path, change_type)

        assert registry._model_dirs["org/model"] == reloader.models_dir


class TestModuleCacheClearing:
    """Tests for module cache clearing."""

    @pytest.fixture
    def temp_models_dir(self) -> Generator[Path, None, None]:
        """Create a temporary models directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()
            yield models_dir

    @pytest.fixture
    def mock_registry(self) -> MagicMock:
        """Create a mock ModelRegistry."""
        registry = MagicMock(spec=ModelRegistry)
        registry.is_loaded.return_value = False
        registry.has_model.return_value = False
        registry.get_worker.return_value = None
        registry._configs = {}
        registry._model_dirs = {}
        return registry

    def test_clear_custom_adapter_cache(self, temp_models_dir: Path, mock_registry: MagicMock) -> None:
        """Test that custom adapter modules are cleared from cache."""
        # Create model with adapter
        model_dir = temp_models_dir / "custom-model"
        model_dir.mkdir()
        adapter_file = model_dir / "adapter.py"
        adapter_file.write_text("class CustomAdapter: pass")

        reloader = HotReloader(mock_registry, temp_models_dir)

        # Manually add a fake module to sys.modules
        fake_module = MagicMock()
        fake_module.__file__ = str(adapter_file)
        module_name = f"sie_custom_adapters.adapter_{id(adapter_file)}"
        sys.modules[module_name] = fake_module

        try:
            # Clear the cache
            reloader._clear_custom_adapter_cache("custom-model")

            # Module should be removed
            assert module_name not in sys.modules
        finally:
            # Cleanup in case test fails
            sys.modules.pop(module_name, None)


class TestFileChangeCallback:
    """Tests for the file change callback integration."""

    @pytest.fixture
    def temp_models_dir(self) -> Generator[Path, None, None]:
        """Create a temporary models directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()
            yield models_dir

    @pytest.fixture
    def mock_registry(self) -> MagicMock:
        """Create a mock ModelRegistry."""
        registry = MagicMock(spec=ModelRegistry)
        registry.is_loaded.return_value = False
        registry.has_model.return_value = False
        registry.get_worker.return_value = None
        registry._configs = {}
        registry._model_dirs = {}
        return registry

    def test_on_file_change_queues_change(self, temp_models_dir: Path, mock_registry: MagicMock) -> None:
        """Test that _on_file_change queues changes for processing."""
        config = HotReloadConfig(debounce_seconds=0)
        reloader = HotReloader(mock_registry, temp_models_dir, config=config)

        change = ModelChange(
            model_name="test-model",
            change_type=ChangeType.MODIFIED,
            path=temp_models_dir / "test-model.yaml",
        )

        # Call the callback directly
        reloader._on_file_change(change)

        # Should be queued
        assert not reloader._reload_queue.empty()
        queued_change = reloader._reload_queue.get_nowait()
        assert queued_change.model_name == "test-model"
