"""Tests for model weight caching hierarchy."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from huggingface_hub import try_to_load_from_cache
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)
from sie_sdk.cache import (
    HF_IGNORE_PATTERNS,
    HF_LEGACY_WEIGHT_PATTERNS,
    HF_TOKENIZER_ASSET_PATTERNS,
    CacheConfig,
    _download_directory,
    bind_default_ref,
    ensure_model_cached,
    get_cache_config,
    is_model_cached,
    populate_cluster_cache,
)
from sie_sdk.exceptions import GatedModelError
from sie_sdk.storage import OSSBackend


def _hub_error(error_type: type[HfHubHTTPError], message: str, status_code: int) -> HfHubHTTPError:
    """Build a huggingface_hub HTTP error the way the installed hub requires.

    huggingface_hub 1.x makes ``response`` a required keyword argument of
    ``HfHubHTTPError`` and its subclasses, so ``HfHubHTTPError("...")`` raises
    ``TypeError`` before the code under test sees the error.
    """
    request = httpx.Request("GET", "https://huggingface.co/api/models/org/model")
    return error_type(message, response=httpx.Response(status_code, request=request))


@pytest.fixture(autouse=True)
def offline_hf_metadata():
    with patch("huggingface_hub.file_exists", return_value=False) as metadata:
        yield metadata


class FakeOSSCacheBucket:
    """Small hierarchical OSS fake backed by realistic HF cache objects."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def list_objects_v2(
        self,
        *,
        prefix: str,
        delimiter: str,
        continuation_token: str,
        max_keys: int,
    ) -> SimpleNamespace:
        assert continuation_token == ""
        matching = [key for key in sorted(self.objects) if key.startswith(prefix)]
        object_keys: list[str] = []
        prefix_keys: set[str] = set()
        for key in matching:
            relative = key[len(prefix) :]
            if delimiter and delimiter in relative:
                prefix_keys.add(f"{prefix}{relative.split(delimiter, maxsplit=1)[0]}{delimiter}")
            else:
                object_keys.append(key)
        return SimpleNamespace(
            object_list=[SimpleNamespace(key=key) for key in object_keys[:max_keys]],
            prefix_list=sorted(prefix_keys)[:max_keys],
            is_truncated=False,
            next_continuation_token="",
        )

    def get_object_to_file(self, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[key])


class TestDownloadContainment:
    @pytest.mark.parametrize("kind", ["file", "directory"])
    @pytest.mark.parametrize(
        "name", ["", ".", "..", "../escape", "nested/file", "nested\\file", "C:escape", "bad\x00name"]
    )
    def test_backend_child_must_be_a_basename(self, tmp_path: Path, kind: str, name: str) -> None:
        destination = tmp_path / "repository"
        destination.mkdir()
        backend = MagicMock()
        backend.list_files.side_effect = [[name] if kind == "file" else [], []]
        backend.list_dirs.side_effect = [[name] if kind == "directory" else [], []]

        with pytest.raises(ValueError, match="cache"):
            _download_directory(backend, "source", destination)

        backend.download_file.assert_not_called()
        assert list(destination.iterdir()) == []

    @pytest.mark.parametrize("kind", ["file", "directory"])
    def test_absolute_backend_child_is_refused(self, tmp_path: Path, kind: str) -> None:
        destination = tmp_path / "repository"
        destination.mkdir()
        outside = tmp_path / "outside"
        outside.write_bytes(b"protected")
        backend = MagicMock()
        backend.list_files.return_value = [str(outside)] if kind == "file" else []
        backend.list_dirs.return_value = [str(outside)] if kind == "directory" else []

        with pytest.raises(ValueError, match="cache"):
            _download_directory(backend, "source", destination)

        backend.download_file.assert_not_called()
        assert outside.read_bytes() == b"protected"

    def test_existing_file_link_cannot_write_outside_repository(self, tmp_path: Path) -> None:
        destination = tmp_path / "repository"
        destination.mkdir()
        outside = tmp_path / "outside"
        outside.write_bytes(b"protected")
        (destination / "weights").symlink_to(outside)
        backend = MagicMock()
        backend.list_files.return_value = ["weights"]
        backend.list_dirs.return_value = []
        backend.download_file.side_effect = lambda _source, target: target.write_bytes(b"replacement")

        with pytest.raises(ValueError, match="cache"):
            _download_directory(backend, "source", destination)

        backend.download_file.assert_not_called()
        assert outside.read_bytes() == b"protected"

    @pytest.mark.parametrize("outside_root", [True, False])
    def test_descendant_directory_links_are_refused(self, tmp_path: Path, outside_root: bool) -> None:
        destination = tmp_path / "repository"
        destination.mkdir()
        target = (tmp_path if outside_root else destination) / "target"
        target.mkdir()
        (target / "weights").write_bytes(b"protected")
        (destination / "snapshot").symlink_to(target, target_is_directory=True)
        backend = MagicMock()
        backend.list_files.side_effect = lambda path: ["weights"] if path == "source/snapshot" else []
        backend.list_dirs.side_effect = lambda path: ["snapshot"] if path == "source" else []
        backend.download_file.side_effect = lambda _source, path: path.write_bytes(b"replacement")

        with pytest.raises(ValueError, match="cache"):
            _download_directory(backend, "source", destination)

        backend.download_file.assert_not_called()
        assert (target / "weights").read_bytes() == b"protected"

    def test_explicit_directory_root_may_be_a_symlink(self, tmp_path: Path) -> None:
        actual = tmp_path / "actual"
        actual.mkdir()
        destination = tmp_path / "selected-root"
        destination.symlink_to(actual, target_is_directory=True)
        backend = MagicMock()
        backend.list_files.return_value = ["weights"]
        backend.list_dirs.return_value = []
        backend.download_file.side_effect = lambda _source, path: path.write_bytes(b"new")

        _download_directory(backend, "source", destination)

        assert destination.is_symlink()
        assert (actual / "weights").read_bytes() == b"new"

    def test_atomic_file_replacement_does_not_overwrite_an_existing_hardlink(self, tmp_path: Path) -> None:
        destination = tmp_path / "repository"
        destination.mkdir()
        outside = tmp_path / "outside"
        outside.write_bytes(b"protected")
        (destination / "weights").hardlink_to(outside)
        backend = MagicMock()
        backend.list_files.return_value = ["weights"]
        backend.list_dirs.return_value = []
        backend.download_file.side_effect = lambda _source, path: path.write_bytes(b"new")

        _download_directory(backend, "source", destination)

        assert outside.read_bytes() == b"protected"
        assert (destination / "weights").read_bytes() == b"new"
        assert not (destination / "weights").samefile(outside)

    def test_contained_huggingface_file_link_is_replaced_without_changing_blob(self, tmp_path: Path) -> None:
        destination = tmp_path / "repository"
        snapshot = destination / "snapshots" / "commit"
        snapshot.mkdir(parents=True)
        blob = destination / "blobs" / "digest"
        blob.parent.mkdir()
        blob.write_bytes(b"old")
        (snapshot / "weights").symlink_to("../../blobs/digest")
        backend = MagicMock()
        backend.list_dirs.side_effect = lambda path: {"source": ["snapshots"], "source/snapshots": ["commit"]}.get(
            path, []
        )
        backend.list_files.side_effect = lambda path: ["weights"] if path == "source/snapshots/commit" else []
        backend.download_file.side_effect = lambda _source, path: path.write_bytes(b"new")

        _download_directory(backend, "source", destination)

        assert blob.read_bytes() == b"old"
        assert (snapshot / "weights").read_bytes() == b"new"
        assert not (snapshot / "weights").is_symlink()

    def test_failed_download_preserves_existing_file_and_cleans_temporary_data(self, tmp_path: Path) -> None:
        destination = tmp_path / "repository"
        destination.mkdir()
        (destination / "weights").write_bytes(b"old")
        backend = MagicMock()
        backend.list_files.return_value = ["weights"]
        backend.list_dirs.return_value = []

        def fail(_source: str, path: Path) -> None:
            path.write_bytes(b"partial")
            raise OSError("controlled download failure")

        backend.download_file.side_effect = fail
        with pytest.raises(OSError, match="controlled download failure"):
            _download_directory(backend, "source", destination)

        assert (destination / "weights").read_bytes() == b"old"
        assert [path.name for path in destination.iterdir()] == ["weights"]

    def test_destination_is_rechecked_after_download(self, tmp_path: Path) -> None:
        destination = tmp_path / "repository"
        destination.mkdir()
        outside = tmp_path / "outside"
        outside.write_bytes(b"protected")
        backend = MagicMock()
        backend.list_files.return_value = ["weights"]
        backend.list_dirs.return_value = []

        def substitute_destination(_source: str, staged: Path) -> None:
            (destination / "weights").symlink_to(outside)
            staged.write_bytes(b"replacement")

        backend.download_file.side_effect = substitute_destination
        with pytest.raises(ValueError, match="cache"):
            _download_directory(backend, "source", destination)

        assert outside.read_bytes() == b"protected"
        assert [path.name for path in destination.iterdir()] == ["weights"]

    def test_parent_directory_is_rechecked_after_download(self, tmp_path: Path) -> None:
        destination = tmp_path / "repository"
        snapshot = destination / "snapshot"
        snapshot.mkdir(parents=True)
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "weights").write_bytes(b"protected")
        backend = MagicMock()
        backend.list_dirs.side_effect = lambda path: ["snapshot"] if path == "source" else []
        backend.list_files.side_effect = lambda path: ["weights"] if path == "source/snapshot" else []

        def substitute_parent(_source: str, staged: Path) -> None:
            snapshot.rmdir()
            snapshot.symlink_to(outside, target_is_directory=True)
            staged.write_bytes(b"replacement")

        backend.download_file.side_effect = substitute_parent
        with pytest.raises(ValueError, match="cache"):
            _download_directory(backend, "source", destination)

        assert (outside / "weights").read_bytes() == b"protected"
        assert [path.name for path in destination.iterdir()] == ["snapshot"]

    def test_derived_repository_root_cannot_alias_another_repository(self, tmp_path: Path) -> None:
        local = tmp_path / "local"
        local.mkdir()
        other = local / "models--tenant-b--adapter"
        other.mkdir()
        (local / "models--tenant-a--adapter").symlink_to(other, target_is_directory=True)
        backend = MagicMock()
        backend.has_children.return_value = True
        backend.list_files.return_value = ["injected"]
        backend.list_dirs.return_value = []
        backend.download_file.side_effect = lambda _source, path: path.write_bytes(b"injected")
        config = CacheConfig(local_cache=local, cluster_cache="s3://bucket/cache", hf_fallback=False)

        with (
            patch("sie_sdk.cache.get_storage_backend", return_value=backend),
            pytest.raises(ValueError, match="cache"),
        ):
            ensure_model_cached("tenant-a/adapter", config)

        backend.download_file.assert_not_called()
        assert list(other.iterdir()) == []

    def test_configured_cache_root_symlink_supports_cluster_download(self, tmp_path: Path) -> None:
        actual = tmp_path / "actual"
        actual.mkdir()
        selected = tmp_path / "selected"
        selected.symlink_to(actual, target_is_directory=True)
        config = CacheConfig(local_cache=selected, cluster_cache="oss://bucket/cache", hf_fallback=False)
        backend = OSSBackend.__new__(OSSBackend)
        backend._buckets = {
            "bucket": FakeOSSCacheBucket({"cache/models--org--model/snapshots/commit/weights": b"cached"})
        }

        with patch("sie_sdk.cache.get_storage_backend", return_value=backend):
            result = ensure_model_cached("org/model", config, revision="commit")

        assert result == selected / "models--org--model"
        assert (actual / "models--org--model/snapshots/commit/weights").read_bytes() == b"cached"
        assert selected.is_symlink()


class TestGetCacheConfig:
    """Tests for get_cache_config()."""

    def test_default_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default config uses HF_HOME and enables fallback."""
        monkeypatch.delenv("SIE_LOCAL_CACHE", raising=False)
        monkeypatch.delenv("SIE_CLUSTER_CACHE", raising=False)
        monkeypatch.delenv("SIE_HF_FALLBACK", raising=False)
        monkeypatch.delenv("HF_HOME", raising=False)

        config = get_cache_config()

        assert config.local_cache == Path.home() / ".cache" / "huggingface" / "hub"
        assert config.cluster_cache is None
        assert config.hf_fallback is True

    def test_explicit_local_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """SIE_LOCAL_CACHE takes precedence."""
        monkeypatch.setenv("SIE_LOCAL_CACHE", "/custom/cache")
        monkeypatch.delenv("HF_HOME", raising=False)

        config = get_cache_config()

        assert config.local_cache == Path("/custom/cache")

    def test_hf_home_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """HF_HOME used if SIE_LOCAL_CACHE not set."""
        monkeypatch.delenv("SIE_LOCAL_CACHE", raising=False)
        monkeypatch.setenv("HF_HOME", "/hf/home")

        config = get_cache_config()

        assert config.local_cache == Path("/hf/home/hub")

    def test_cluster_cache_s3(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """S3 cluster cache URL parsed correctly."""
        monkeypatch.setenv("SIE_CLUSTER_CACHE", "s3://my-bucket/models")

        config = get_cache_config()

        assert config.cluster_cache == "s3://my-bucket/models"

    def test_cluster_cache_gcs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """GCS cluster cache URL parsed correctly."""
        monkeypatch.setenv("SIE_CLUSTER_CACHE", "gs://my-bucket/models")

        config = get_cache_config()

        assert config.cluster_cache == "gs://my-bucket/models"

    def test_cluster_cache_azure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Azure cluster cache URL parsed correctly."""
        monkeypatch.setenv("SIE_CLUSTER_CACHE", "abfs://models@sieacct.dfs.core.windows.net/models")

        config = get_cache_config()

        assert config.cluster_cache == "abfs://models@sieacct.dfs.core.windows.net/models"

    def test_cluster_cache_oss(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SIE_CLUSTER_CACHE", "oss://my-bucket/models")

        config = get_cache_config()

        assert config.cluster_cache == "oss://my-bucket/models"

    def test_hf_fallback_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """SIE_HF_FALLBACK=false disables HF fallback."""
        monkeypatch.setenv("SIE_HF_FALLBACK", "false")

        config = get_cache_config()

        assert config.hf_fallback is False

    def test_hf_fallback_disabled_variants(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Various false values work."""
        for value in ["false", "0", "no", "FALSE", "No"]:
            monkeypatch.setenv("SIE_HF_FALLBACK", value)
            config = get_cache_config()
            assert config.hf_fallback is False, f"Failed for value: {value}"


class TestIsModelCached:
    """Tests for is_model_cached()."""

    def test_model_not_cached(self, tmp_path: Path) -> None:
        """Returns False for non-existent model."""
        config = CacheConfig(local_cache=tmp_path)

        assert is_model_cached("BAAI/bge-m3", config) is False

    def test_model_cached_with_snapshot(self, tmp_path: Path) -> None:
        """Returns True for model with snapshot directory."""
        # Create HF-style cache structure
        model_dir = tmp_path / "models--BAAI--bge-m3" / "snapshots" / "abc123"
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text("{}")

        config = CacheConfig(local_cache=tmp_path)

        assert is_model_cached("BAAI/bge-m3", config) is True

    def test_model_cached_requires_exact_revision_when_pinned(self, tmp_path: Path) -> None:
        revision = "a" * 40
        model_dir = tmp_path / "models--BAAI--bge-m3" / "snapshots" / revision
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text("{}")

        config = CacheConfig(local_cache=tmp_path)

        assert is_model_cached("BAAI/bge-m3", config, revision=revision) is True
        assert is_model_cached("BAAI/bge-m3", config, revision="b" * 40) is False
        assert is_model_cached("BAAI/bge-m3", config, revision="../outside") is False
        assert is_model_cached("BAAI/bge-m3", config, revision="") is False
        assert is_model_cached("BAAI/bge-m3", config, revision=".") is False

    def test_model_cached_empty_snapshot(self, tmp_path: Path) -> None:
        """Returns False for model with empty snapshot directory."""
        model_dir = tmp_path / "models--BAAI--bge-m3" / "snapshots" / "abc123"
        model_dir.mkdir(parents=True)
        # Empty snapshot directory

        config = CacheConfig(local_cache=tmp_path)

        assert is_model_cached("BAAI/bge-m3", config) is False

    def test_model_dir_no_snapshots(self, tmp_path: Path) -> None:
        """Returns False for model dir without snapshots."""
        model_dir = tmp_path / "models--BAAI--bge-m3"
        model_dir.mkdir(parents=True)
        # No snapshots subdirectory

        config = CacheConfig(local_cache=tmp_path)

        assert is_model_cached("BAAI/bge-m3", config) is False


class TestEnsureModelCached:
    """Tests for ensure_model_cached()."""

    def test_model_in_local_cache(self, tmp_path: Path) -> None:
        """Returns path if model in local cache."""
        # Create cached model
        model_dir = tmp_path / "models--BAAI--bge-m3" / "snapshots" / "abc123"
        model_dir.mkdir(parents=True)
        (model_dir / "model.bin").write_text("weights")

        config = CacheConfig(local_cache=tmp_path)

        result = ensure_model_cached("BAAI/bge-m3", config)

        assert result is not None
        assert result == tmp_path / "models--BAAI--bge-m3"

    def test_model_not_cached_no_cluster(self, tmp_path: Path) -> None:
        """Raises error if not cached, no cluster cache, and HF fallback disabled."""
        config = CacheConfig(local_cache=tmp_path, cluster_cache=None, hf_fallback=False)

        with pytest.raises(RuntimeError, match="not found in local or cluster cache"):
            ensure_model_cached("BAAI/bge-m3", config)

    def test_model_from_cluster_cache(self, tmp_path: Path) -> None:
        """Downloads from cluster cache if configured."""
        local_cache = tmp_path / "local"
        local_cache.mkdir()

        config = CacheConfig(
            local_cache=local_cache,
            cluster_cache="s3://my-bucket/cache",
            hf_fallback=False,
        )

        # Mock the storage backend
        with patch("sie_sdk.cache.get_storage_backend") as mock_get_backend:
            mock_backend = MagicMock()
            mock_get_backend.return_value = mock_backend

            # Simulate model exists in cluster cache (snapshots prefix non-empty)
            mock_backend.has_children.return_value = True

            cluster_root = "s3://my-bucket/cache/models--BAAI--bge-m3"
            directories = {cluster_root: ["snapshots"], f"{cluster_root}/snapshots": ["abc123"]}
            mock_backend.list_dirs.side_effect = lambda path: directories.get(path, [])
            mock_backend.list_files.side_effect = lambda path: ["model.bin"] if path.endswith("/abc123") else []
            mock_backend.download_file.side_effect = lambda _source, destination: destination.write_bytes(b"weights")

            result = ensure_model_cached("BAAI/bge-m3", config)

            assert result == local_cache / "models--BAAI--bge-m3"
            assert is_model_cached("BAAI/bge-m3", config)
            mock_backend.has_children.assert_called()

    def test_model_not_in_cluster_cache(self, tmp_path: Path) -> None:
        """Raises error if model not in cluster cache and HF fallback disabled."""
        config = CacheConfig(
            local_cache=tmp_path,
            cluster_cache="s3://my-bucket/cache",
            hf_fallback=False,
        )

        with patch("sie_sdk.cache.get_storage_backend") as mock_get_backend:
            mock_backend = MagicMock()
            mock_get_backend.return_value = mock_backend
            mock_backend.has_children.return_value = False

            with pytest.raises(RuntimeError, match="not found in local or cluster cache"):
                ensure_model_cached("BAAI/bge-m3", config)

    def test_realistic_hf_snapshot_tree_downloads_from_oss(self, tmp_path: Path) -> None:
        model_root = "models/models--openai--clip-vit-base-patch32"
        snapshot = "0123456789abcdef"
        objects = {
            f"{model_root}/refs/main": snapshot.encode(),
            f"{model_root}/blobs/config-hash": b"{}",
            f"{model_root}/snapshots/{snapshot}/config.json": b'{"model_type":"clip"}',
            f"{model_root}/snapshots/{snapshot}/model.safetensors": b"weights",
        }
        backend = OSSBackend()
        backend._buckets["model-cache"] = FakeOSSCacheBucket(objects)
        config = CacheConfig(
            local_cache=tmp_path,
            cluster_cache="oss://model-cache/models",
            hf_fallback=False,
        )

        with patch("sie_sdk.cache.get_storage_backend", return_value=backend):
            result = ensure_model_cached("openai/clip-vit-base-patch32", config)

        assert result == tmp_path / "models--openai--clip-vit-base-patch32"
        assert (result / "refs" / "main").read_text() == snapshot
        assert (result / "snapshots" / snapshot / "config.json").read_text() == '{"model_type":"clip"}'
        assert (result / "snapshots" / snapshot / "model.safetensors").read_bytes() == b"weights"


class TestCacheHierarchy:
    """Integration tests for the full caching hierarchy."""

    def test_local_cache_first(self, tmp_path: Path) -> None:
        """Local cache is checked before cluster cache."""
        # Create local cached model
        model_dir = tmp_path / "models--org--model" / "snapshots" / "abc"
        model_dir.mkdir(parents=True)
        (model_dir / "weights.bin").write_text("local")

        config = CacheConfig(
            local_cache=tmp_path,
            cluster_cache="s3://bucket/cache",  # Should not be accessed
        )

        with patch("sie_sdk.cache.get_storage_backend") as mock_get:
            result = ensure_model_cached("org/model", config)

            # Should not even try to access cluster cache
            mock_get.assert_not_called()
            assert result is not None

    def test_cluster_cache_fallback(self, tmp_path: Path) -> None:
        """Cluster cache used if local cache empty, raises if not found and no HF fallback."""
        config = CacheConfig(
            local_cache=tmp_path,
            cluster_cache="s3://bucket/cache",
            hf_fallback=False,
        )

        with patch("sie_sdk.cache.get_storage_backend") as mock_get:
            mock_backend = MagicMock()
            mock_get.return_value = mock_backend
            mock_backend.has_children.return_value = False  # Not in cluster either

            with pytest.raises(RuntimeError, match="not found in local or cluster cache"):
                ensure_model_cached("org/model", config)

            # Should have tried cluster cache
            mock_get.assert_called_once()


class TestPopulateClusterCache:
    """Tests for populate_cluster_cache()."""

    @staticmethod
    def _cached_model(local_cache: Path, model_id: str = "BAAI/bge-m3") -> Path:
        """Create an HF-style cached model directory and return its root."""
        model_dir = local_cache / f"models--{model_id.replace('/', '--')}"
        snapshot = model_dir / "snapshots" / "abc123"
        snapshot.mkdir(parents=True)
        (snapshot / "model.safetensors").write_text("weights")
        (snapshot / "config.json").write_text("{}")
        return model_dir

    def test_no_cluster_cache_configured(self, tmp_path: Path) -> None:
        """Returns False without touching storage when cluster cache is unset."""
        self._cached_model(tmp_path)
        config = CacheConfig(local_cache=tmp_path, cluster_cache=None)

        with patch("sie_sdk.cache.get_storage_backend") as mock_get:
            assert populate_cluster_cache("BAAI/bge-m3", config) is False
            mock_get.assert_not_called()

    def test_model_not_in_local_cache(self, tmp_path: Path) -> None:
        """Returns False without touching storage when the model is not cached."""
        config = CacheConfig(local_cache=tmp_path, cluster_cache="s3://bucket/cache")

        with patch("sie_sdk.cache.get_storage_backend") as mock_get:
            assert populate_cluster_cache("BAAI/bge-m3", config) is False
            mock_get.assert_not_called()

    def test_uploads_model_directory(self, tmp_path: Path) -> None:
        """Happy path: uploads the model dir to the mirrored cluster path."""
        model_dir = self._cached_model(tmp_path)
        config = CacheConfig(local_cache=tmp_path, cluster_cache="s3://bucket/cache")

        with patch("sie_sdk.cache.get_storage_backend") as mock_get:
            mock_backend = MagicMock()
            mock_backend.upload_directory.return_value = 2
            mock_get.return_value = mock_backend

            assert populate_cluster_cache("BAAI/bge-m3", config) is True

            mock_get.assert_called_once_with("s3://bucket/cache")
            mock_backend.upload_directory.assert_called_once_with(
                model_dir,
                "s3://bucket/cache/models--BAAI--bge-m3",
            )

    def test_zero_files_uploaded_returns_false(self, tmp_path: Path) -> None:
        """Backend reporting zero uploaded files is surfaced as failure."""
        self._cached_model(tmp_path)
        config = CacheConfig(local_cache=tmp_path, cluster_cache="s3://bucket/cache")

        with patch("sie_sdk.cache.get_storage_backend") as mock_get:
            mock_backend = MagicMock()
            mock_backend.upload_directory.return_value = 0
            mock_get.return_value = mock_backend

            assert populate_cluster_cache("BAAI/bge-m3", config) is False

    def test_reads_config_from_environment(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """config=None resolves via get_cache_config() (env variables)."""
        self._cached_model(tmp_path)
        monkeypatch.setenv("SIE_LOCAL_CACHE", str(tmp_path))
        monkeypatch.setenv("SIE_CLUSTER_CACHE", "s3://env-bucket/cache")

        with patch("sie_sdk.cache.get_storage_backend") as mock_get:
            mock_backend = MagicMock()
            mock_backend.upload_directory.return_value = 1
            mock_get.return_value = mock_backend

            assert populate_cluster_cache("BAAI/bge-m3") is True
            mock_get.assert_called_once_with("s3://env-bucket/cache")

    def test_roundtrip_with_local_backend(self, tmp_path: Path) -> None:
        """Uploading via the real LocalBackend mirrors the HF cache layout."""
        local_cache = tmp_path / "local"
        local_cache.mkdir()
        self._cached_model(local_cache)
        cluster = tmp_path / "cluster"
        cluster.mkdir()

        config = CacheConfig(local_cache=local_cache, cluster_cache=str(cluster))

        assert populate_cluster_cache("BAAI/bge-m3", config) is True
        uploaded = cluster / "models--BAAI--bge-m3" / "snapshots" / "abc123"
        assert (uploaded / "model.safetensors").read_text() == "weights"
        assert (uploaded / "config.json").read_text() == "{}"


class TestGatedModelErrorHandling:
    """Tests for gated model error handling in HuggingFace downloads."""

    def test_gated_repo_error_raises_gated_model_error(self, tmp_path: Path) -> None:
        """GatedRepoError from HF Hub is converted to GatedModelError."""
        config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

        with patch("huggingface_hub.snapshot_download") as mock_download:
            mock_download.side_effect = _hub_error(GatedRepoError, "Access denied", 403)

            with pytest.raises(GatedModelError) as exc_info:
                ensure_model_cached("meta-llama/Llama-2-7b", config)

            assert exc_info.value.model_id == "meta-llama/Llama-2-7b"
            assert "Access denied" in str(exc_info.value.original_error)

    def test_http_401_raises_gated_model_error(self, tmp_path: Path) -> None:
        """HTTP 401 errors are converted to GatedModelError."""
        config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

        mock_error = _hub_error(HfHubHTTPError, "Unauthorized", 401)

        with patch("huggingface_hub.snapshot_download") as mock_download:
            mock_download.side_effect = mock_error

            with pytest.raises(GatedModelError) as exc_info:
                ensure_model_cached("org/gated-model", config)

            assert exc_info.value.model_id == "org/gated-model"

    def test_http_403_raises_gated_model_error(self, tmp_path: Path) -> None:
        """HTTP 403 errors are converted to GatedModelError."""
        config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

        mock_error = _hub_error(HfHubHTTPError, "Forbidden", 403)

        with patch("huggingface_hub.snapshot_download") as mock_download:
            mock_download.side_effect = mock_error

            with pytest.raises(GatedModelError) as exc_info:
                ensure_model_cached("org/gated-model", config)

            assert exc_info.value.model_id == "org/gated-model"

    def test_repo_not_found_without_token_suggests_gated(self, tmp_path: Path) -> None:
        """RepositoryNotFoundError without token suggests it might be gated."""
        config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

        with patch("huggingface_hub.snapshot_download") as mock_download:
            mock_download.side_effect = _hub_error(RepositoryNotFoundError, "Not found", 404)

            with patch("os.environ.get", return_value=None):
                with pytest.raises(RuntimeError) as exc_info:
                    ensure_model_cached("org/maybe-gated", config)

                error_msg = str(exc_info.value)
                assert "org/maybe-gated" in error_msg
                assert "gated" in error_msg.lower()
                assert "HF_TOKEN" in error_msg

    def test_repo_not_found_with_token_reraises(self, tmp_path: Path) -> None:
        """RepositoryNotFoundError with token is re-raised (actually not found)."""
        config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

        with (
            patch("huggingface_hub.snapshot_download") as mock_download,
            patch("huggingface_hub.file_exists", return_value=False),
        ):
            mock_download.side_effect = _hub_error(RepositoryNotFoundError, "Not found", 404)

            with patch("os.environ.get", return_value="hf_token123"):
                with pytest.raises(RepositoryNotFoundError):
                    ensure_model_cached("org/nonexistent", config)

    def test_hf_token_passed_to_snapshot_download(self, tmp_path: Path) -> None:
        """HF_TOKEN from environment is passed to snapshot_download."""
        config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

        # Create a minimal model structure to satisfy is_model_cached check
        model_dir = tmp_path / "models--org--model" / "snapshots" / "abc"
        model_dir.mkdir(parents=True)
        (model_dir / "model.bin").write_text("weights")

        with (
            patch("huggingface_hub.snapshot_download") as mock_download,
            patch("huggingface_hub.file_exists", return_value=False),
        ):
            mock_download.return_value = str(tmp_path / "models--org--model")

            with patch("os.environ.get", return_value="hf_mytoken"):
                # First call will find model cached, so create scenario where it's not
                (tmp_path / "models--org--newmodel").mkdir(parents=True, exist_ok=True)
                ensure_model_cached("org/newmodel", config)

                # Verify token was passed
                mock_download.assert_called_once()
                call_kwargs = mock_download.call_args[1]
                assert call_kwargs["token"] == "hf_mytoken"  # noqa: S105 — test fixture token assertion

    def test_cache_dir_uses_local_cache_path(self, tmp_path: Path) -> None:
        """snapshot_download uses correct cache_dir (HF_HOME/hub)."""
        config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

        with (
            patch("huggingface_hub.snapshot_download") as mock_download,
            patch("huggingface_hub.file_exists", return_value=False),
        ):
            mock_download.return_value = str(tmp_path / "models--org--model")

            # Ensure model is not cached to trigger download
            ensure_model_cached("org/model", config)

            # Verify cache_dir points to HF_HOME/hub (which is tmp_path in test)
            mock_download.assert_called_once()
            call_kwargs = mock_download.call_args[1]
            assert call_kwargs["cache_dir"] == str(tmp_path)


@pytest.mark.parametrize("allow_patterns", [None, ["adapter_config.json", "adapter_model.safetensors"]])
def test_hub_download_pattern_filter_is_optional_and_forwarded(
    tmp_path: Path, allow_patterns: list[str] | None
) -> None:
    config = CacheConfig(local_cache=tmp_path, hf_fallback=True)
    revision = "a" * 40
    with patch("huggingface_hub.snapshot_download") as download:
        if allow_patterns is None:
            result = ensure_model_cached("org/model", config, revision=revision)
        else:
            result = ensure_model_cached("org/model", config, revision=revision, allow_patterns=allow_patterns)
    assert result == tmp_path / "models--org--model"
    download.assert_called_once()
    assert download.call_args.args == ("org/model",)
    assert download.call_args.kwargs["revision"] == revision
    assert download.call_args.kwargs["cache_dir"] == str(tmp_path)
    assert download.call_args.kwargs.get("allow_patterns") == allow_patterns


@pytest.mark.parametrize(
    ("has_safetensors", "expected"),
    [(False, HF_IGNORE_PATTERNS), (True, HF_IGNORE_PATTERNS + HF_LEGACY_WEIGHT_PATTERNS)],
)
def test_hub_download_uses_default_ignore_patterns(
    tmp_path: Path, offline_hf_metadata: MagicMock, has_safetensors: bool, expected: list[str]
) -> None:
    offline_hf_metadata.return_value = has_safetensors
    with patch("huggingface_hub.snapshot_download") as download:
        ensure_model_cached("org/model", CacheConfig(local_cache=tmp_path), revision="a" * 40)
    assert download.call_args.kwargs["ignore_patterns"] == expected


@pytest.mark.parametrize("ignore_patterns", [[], ["*.bin"], ["docs/*", "*.md"]])
def test_hub_download_ignore_patterns_replace_the_default_list(
    tmp_path: Path, offline_hf_metadata: MagicMock, ignore_patterns: list[str]
) -> None:
    offline_hf_metadata.return_value = True
    with patch("huggingface_hub.snapshot_download") as download:
        ensure_model_cached(
            "org/model", CacheConfig(local_cache=tmp_path), revision="a" * 40, ignore_patterns=ignore_patterns
        )
    assert download.call_args.kwargs["ignore_patterns"] == ignore_patterns
    offline_hf_metadata.assert_not_called()


@pytest.mark.parametrize("revision", [None, "a" * 40])
@pytest.mark.parametrize("required_files", [None, [], ["adapter_config.json"], ["adapter_model.safetensors"]])
def test_opt_in_cache_completeness_keeps_ordinary_semantics(
    tmp_path: Path, revision: str | None, required_files: list[str] | None
) -> None:
    directory = tmp_path / "models--org--model" / "snapshots" / ("a" * 40)
    directory.mkdir(parents=True)
    (directory / "adapter_config.json").write_bytes(b"{}")
    config = CacheConfig(local_cache=tmp_path, hf_fallback=False)

    assert is_model_cached("org/model", config, revision=revision) is True
    assert is_model_cached("org/model", config, revision=revision, required_files=required_files) is (
        required_files != ["adapter_model.safetensors"]
    )


@pytest.mark.parametrize("lookup", [is_model_cached, ensure_model_cached])
@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        "/absolute",
        "../weights",
        "nested/../../weights",
        "nested//weights",
        "nested\\weights",
        "C:weights",
        "file:stream",
        "bad\x00name",
        "./weights",
    ],
)
def test_required_cache_files_refuse_unsafe_relative_names(tmp_path: Path, lookup, name: str) -> None:
    config = CacheConfig(local_cache=tmp_path, cluster_cache="s3://must-not-contact", hf_fallback=True)
    with (
        patch("sie_sdk.cache.get_storage_backend", side_effect=AssertionError("storage must not be contacted")),
        patch("huggingface_hub.snapshot_download", side_effect=AssertionError("Hub must not be contacted")),
        pytest.raises(ValueError, match="safe relative paths"),
    ):
        lookup("org/model", config, required_files=[name])


def test_required_cache_files_support_safe_nested_files(tmp_path: Path) -> None:
    directory = tmp_path / "models--org--model" / "snapshots" / ("a" * 40)
    (directory / "nested").mkdir(parents=True)
    (directory / "nested" / "config.json").write_bytes(b"{}")
    assert is_model_cached("org/model", CacheConfig(local_cache=tmp_path), required_files=["nested/config.json"])


DEPENDENCY_REVISION = "c" * 40


def _snapshot(root: Path, files: dict[str, bytes], revision: str = DEPENDENCY_REVISION) -> Path:
    snapshot = root / "models--org--model" / "snapshots" / revision
    for name, content in files.items():
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / name).write_bytes(content)
    return snapshot


ASSETS = {"config.json": b"{}", "tokenizer_config.json": b"{}", "spm.model": b"sp"}


@pytest.mark.parametrize("revision", [None, DEPENDENCY_REVISION])
def test_whole_repository_request_completes_a_tokenizer_asset_snapshot(tmp_path: Path, revision: str | None) -> None:
    _snapshot(tmp_path, ASSETS)
    config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

    with patch("huggingface_hub.snapshot_download") as download:
        result = ensure_model_cached("org/model", config, revision=revision)

    assert result == tmp_path / "models--org--model"
    download.assert_called_once()
    assert download.call_args.kwargs["revision"] == revision
    assert download.call_args.kwargs.get("allow_patterns") is None


@pytest.mark.parametrize(
    "request_filter",
    [{"allow_patterns": HF_TOKENIZER_ASSET_PATTERNS}, {"required_files": ["config.json"]}],
)
def test_filtered_request_accepts_a_tokenizer_asset_snapshot(tmp_path: Path, request_filter: dict) -> None:
    _snapshot(tmp_path, ASSETS)
    config = CacheConfig(local_cache=tmp_path, cluster_cache="s3://must-not-contact", hf_fallback=True)

    with (
        patch("sie_sdk.cache.get_storage_backend", side_effect=AssertionError("storage must not be contacted")),
        patch("huggingface_hub.snapshot_download", side_effect=AssertionError("Hub must not be contacted")),
    ):
        result = ensure_model_cached("org/model", config, revision=DEPENDENCY_REVISION, **request_filter)

    assert result == tmp_path / "models--org--model"


@pytest.mark.parametrize(
    "files",
    [
        {"tokenizer_config.json": b"{}", "spm.model": b"sp"},
        {"config.json": b"{}", "tokenizer_config.json": b"{}"},
        {"config.json": b"{}", "vocab.json": b"{}"},
    ],
    ids=["no-config", "no-vocabulary", "bpe-without-merges"],
)
def test_asset_request_completes_an_interrupted_asset_snapshot(tmp_path: Path, files: dict[str, bytes]) -> None:
    _snapshot(tmp_path, files)
    config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

    with patch("huggingface_hub.snapshot_download") as download:
        result = ensure_model_cached(
            "org/model", config, revision=DEPENDENCY_REVISION, allow_patterns=HF_TOKENIZER_ASSET_PATTERNS
        )

    assert result == tmp_path / "models--org--model"
    download.assert_called_once()
    assert download.call_args.kwargs["allow_patterns"] == HF_TOKENIZER_ASSET_PATTERNS


@pytest.mark.parametrize(
    "vocabulary",
    [{"spm.model": b"sp"}, {"vocab.txt": b"a"}, {"tokenizer.json": b"{}"}, {"vocab.json": b"{}", "merges.txt": b"a"}],
)
def test_asset_request_accepts_a_snapshot_with_config_and_vocabulary(
    tmp_path: Path, vocabulary: dict[str, bytes]
) -> None:
    _snapshot(tmp_path, {"config.json": b"{}", **vocabulary})
    config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

    with patch("huggingface_hub.snapshot_download", side_effect=AssertionError("Hub must not be contacted")):
        result = ensure_model_cached(
            "org/model", config, revision=DEPENDENCY_REVISION, allow_patterns=HF_TOKENIZER_ASSET_PATTERNS
        )

    assert result == tmp_path / "models--org--model"


def test_interrupted_asset_snapshot_is_used_with_a_warning_when_offline(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _snapshot(tmp_path, {"config.json": b"{}"})
    config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

    with patch("huggingface_hub.snapshot_download", side_effect=OSError("offline")), caplog.at_level("WARNING"):
        result = ensure_model_cached(
            "org/model", config, revision=DEPENDENCY_REVISION, allow_patterns=HF_TOKENIZER_ASSET_PATTERNS
        )

    assert result == tmp_path / "models--org--model"
    assert "org/model" in caplog.text


@pytest.mark.parametrize("extra", ["model.safetensors", "gliner_config.json", "1_Pooling/config.json"])
def test_snapshot_with_any_other_file_is_a_whole_repository_hit(tmp_path: Path, extra: str) -> None:
    _snapshot(tmp_path, {**ASSETS, extra: b"x"})
    config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

    with patch("huggingface_hub.snapshot_download", side_effect=AssertionError("Hub must not be contacted")):
        assert ensure_model_cached("org/model", config, revision=DEPENDENCY_REVISION) == tmp_path / "models--org--model"


def test_tokenizer_asset_snapshot_is_not_a_whole_repository_hit_from_the_cluster_cache(tmp_path: Path) -> None:
    model_root = "models/models--org--model"
    objects = {f"{model_root}/snapshots/{DEPENDENCY_REVISION}/{name}": content for name, content in ASSETS.items()}
    backend = OSSBackend()
    backend._buckets["model-cache"] = FakeOSSCacheBucket(objects)
    config = CacheConfig(local_cache=tmp_path, cluster_cache="oss://model-cache/models", hf_fallback=True)

    with (
        patch("sie_sdk.cache.get_storage_backend", return_value=backend),
        patch("huggingface_hub.snapshot_download") as download,
    ):
        ensure_model_cached("org/model", config, revision=DEPENDENCY_REVISION)

    download.assert_called_once()
    assert (tmp_path / "models--org--model" / "snapshots" / DEPENDENCY_REVISION / "spm.model").read_bytes() == b"sp"


def test_tokenizer_asset_snapshot_is_used_when_no_tier_can_complete_it(tmp_path: Path) -> None:
    _snapshot(tmp_path, ASSETS)
    config = CacheConfig(local_cache=tmp_path, hf_fallback=False)

    assert ensure_model_cached("org/model", config, revision=DEPENDENCY_REVISION) == tmp_path / "models--org--model"


def test_tokenizer_asset_snapshot_is_used_when_the_hub_download_fails(tmp_path: Path) -> None:
    _snapshot(tmp_path, ASSETS)
    config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

    with patch("huggingface_hub.snapshot_download", side_effect=OSError("offline")):
        assert ensure_model_cached("org/model", config, revision=DEPENDENCY_REVISION) == tmp_path / "models--org--model"


def test_tokenizer_asset_snapshot_is_used_when_the_cluster_cache_fails(tmp_path: Path) -> None:
    _snapshot(tmp_path, ASSETS)
    config = CacheConfig(local_cache=tmp_path, cluster_cache="s3://unreachable/models", hf_fallback=False)

    with patch("sie_sdk.cache.get_storage_backend", side_effect=ConnectionError("unreachable")):
        assert ensure_model_cached("org/model", config, revision=DEPENDENCY_REVISION) == tmp_path / "models--org--model"


def test_cluster_cache_failure_without_a_cached_snapshot_still_raises(tmp_path: Path) -> None:
    config = CacheConfig(local_cache=tmp_path, cluster_cache="s3://unreachable/models", hf_fallback=False)

    with (
        patch("sie_sdk.cache.get_storage_backend", side_effect=ConnectionError("unreachable")),
        pytest.raises(ConnectionError, match="unreachable"),
    ):
        ensure_model_cached("org/model", config, revision=DEPENDENCY_REVISION)


def test_gated_hub_failure_is_not_hidden_by_a_tokenizer_asset_snapshot(tmp_path: Path) -> None:
    _snapshot(tmp_path, ASSETS)
    config = CacheConfig(local_cache=tmp_path, hf_fallback=True)
    gated = GatedModelError("org/model", OSError("401"))

    with patch("sie_sdk.cache._download_from_huggingface", side_effect=gated), pytest.raises(GatedModelError):
        ensure_model_cached("org/model", config, revision=DEPENDENCY_REVISION)


def test_hub_failure_without_a_cached_snapshot_still_raises(tmp_path: Path) -> None:
    config = CacheConfig(local_cache=tmp_path, hf_fallback=True)

    with (
        patch("huggingface_hub.snapshot_download", side_effect=OSError("offline")),
        pytest.raises(OSError, match="offline"),
    ):
        ensure_model_cached("org/model", config, revision=DEPENDENCY_REVISION)


def test_bind_default_ref_lets_an_unpinned_offline_lookup_resolve_the_pinned_snapshot(tmp_path: Path) -> None:
    _snapshot(tmp_path, ASSETS)
    config = CacheConfig(local_cache=tmp_path)
    assert try_to_load_from_cache("org/model", "config.json", cache_dir=tmp_path) is None

    assert bind_default_ref("org/model", DEPENDENCY_REVISION, config) is True

    ref = tmp_path / "models--org--model" / "refs" / "main"
    assert ref.read_text() == DEPENDENCY_REVISION
    resolved = try_to_load_from_cache("org/model", "config.json", cache_dir=tmp_path)
    assert resolved == str(tmp_path / "models--org--model" / "snapshots" / DEPENDENCY_REVISION / "config.json")
    assert [path.name for path in (tmp_path / "models--org--model").iterdir() if path.name.startswith(".")] == []


def test_bind_default_ref_works_without_hard_link_support(tmp_path: Path) -> None:
    _snapshot(tmp_path, ASSETS)
    ref = tmp_path / "models--org--model" / "refs" / "main"

    with patch("sie_sdk.cache.os.link", side_effect=OSError("hard links are not supported")):
        assert bind_default_ref("org/model", DEPENDENCY_REVISION, CacheConfig(local_cache=tmp_path)) is True

    assert ref.read_text() == DEPENDENCY_REVISION


def test_bind_default_ref_removes_a_ref_it_could_not_finish_writing(tmp_path: Path) -> None:
    _snapshot(tmp_path, ASSETS)
    ref = tmp_path / "models--org--model" / "refs" / "main"
    config = CacheConfig(local_cache=tmp_path)
    real_open = Path.open

    def open_with_full_disk(self: Path, mode: str = "r", *args: object, **kwargs: object):
        handle = real_open(self, mode, *args, **kwargs)
        if mode != "x":
            return handle
        handle.close()
        broken = MagicMock()
        broken.__enter__.return_value = broken
        broken.write.side_effect = OSError("No space left on device")
        return broken

    with (
        patch("sie_sdk.cache.os.link", side_effect=OSError("hard links are not supported")),
        patch.object(Path, "open", open_with_full_disk),
    ):
        assert bind_default_ref("org/model", DEPENDENCY_REVISION, config) is False

    assert not ref.exists()
    with patch("sie_sdk.cache.os.link", side_effect=OSError("hard links are not supported")):
        assert bind_default_ref("org/model", DEPENDENCY_REVISION, config) is True
    assert ref.read_text() == DEPENDENCY_REVISION


def test_bind_default_ref_reports_a_cache_it_cannot_write(tmp_path: Path) -> None:
    _snapshot(tmp_path, ASSETS)

    with patch("sie_sdk.cache.Path.mkdir", side_effect=PermissionError("read-only cache")):
        assert bind_default_ref("org/model", DEPENDENCY_REVISION, CacheConfig(local_cache=tmp_path)) is False

    assert not (tmp_path / "models--org--model" / "refs").exists()


def test_bind_default_ref_never_rebinds_an_existing_default_ref(tmp_path: Path) -> None:
    _snapshot(tmp_path, ASSETS)
    ref = tmp_path / "models--org--model" / "refs" / "main"
    ref.parent.mkdir()
    ref.write_text("d" * 40)

    assert bind_default_ref("org/model", DEPENDENCY_REVISION, CacheConfig(local_cache=tmp_path)) is False
    assert ref.read_text() == "d" * 40


def test_bind_default_ref_leaves_a_linked_default_ref_alone(tmp_path: Path) -> None:
    _snapshot(tmp_path, ASSETS)
    outside = tmp_path / "outside"
    outside.write_text("e" * 40)
    ref = tmp_path / "models--org--model" / "refs" / "main"
    ref.parent.mkdir()
    ref.symlink_to(outside)

    assert bind_default_ref("org/model", DEPENDENCY_REVISION, CacheConfig(local_cache=tmp_path)) is False
    assert ref.is_symlink()
    assert outside.read_text() == "e" * 40


def test_bind_default_ref_refuses_a_linked_refs_directory(tmp_path: Path) -> None:
    _snapshot(tmp_path, ASSETS)
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "models--org--model" / "refs").symlink_to(outside, target_is_directory=True)

    assert bind_default_ref("org/model", DEPENDENCY_REVISION, CacheConfig(local_cache=tmp_path)) is False
    assert list(outside.iterdir()) == []


def test_bind_default_ref_requires_the_cached_snapshot(tmp_path: Path) -> None:
    config = CacheConfig(local_cache=tmp_path)

    assert bind_default_ref("org/model", DEPENDENCY_REVISION, config) is False
    assert not (tmp_path / "models--org--model" / "refs").exists()


@pytest.mark.parametrize("revision", ["main", "v1.0", "C" * 40, "c" * 39, "../" + "c" * 37])
def test_bind_default_ref_only_accepts_a_full_commit_sha(tmp_path: Path, revision: str) -> None:
    with pytest.raises(ValueError, match="full commit SHA"):
        bind_default_ref("org/model", revision, CacheConfig(local_cache=tmp_path))
