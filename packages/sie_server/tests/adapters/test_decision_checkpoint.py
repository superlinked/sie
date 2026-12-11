"""Native decision checkpoint lookup respects the same cache and offline policy."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError
from sie_server.adapters import _checkpoint
from sie_server.adapters.gliner2.decide import GLiNER2DecideAdapter
from sie_server.adapters.laya.adapter import LayaAdapter
from sie_server.adapters.pplx_decider import adapter as pplx_module

REVISION = "a" * 40
MODEL = "public-fixture/decision"


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "configured-cache"
    monkeypatch.setenv("SIE_LOCAL_CACHE", str(directory))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "different-hf-home"))
    snapshot = directory / "models--public-fixture--decision" / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    return snapshot


@pytest.mark.parametrize(("offline", "fallback"), [(True, True), (True, False), (False, False)])
def test_cached_exact_revision_never_opens_a_socket_when_downloads_are_disabled(
    cache: Path, monkeypatch: pytest.MonkeyPatch, offline: bool, fallback: bool
) -> None:
    monkeypatch.setattr(_checkpoint.constants, "HF_HUB_OFFLINE", offline)
    monkeypatch.setenv("SIE_HF_FALLBACK", str(fallback).lower())
    denied = Mock(side_effect=AssertionError("offline checkpoint attempted network access"))
    monkeypatch.setattr("socket.socket.connect", denied)
    assert _checkpoint.resolve_checkpoint(MODEL, revision=REVISION, allow_patterns=["config.json"]) == cache
    denied.assert_not_called()


@pytest.mark.parametrize(("offline", "fallback"), [(True, True), (False, False)])
def test_missing_pinned_revision_does_not_reuse_another_snapshot_or_download(
    cache: Path, monkeypatch: pytest.MonkeyPatch, offline: bool, fallback: bool
) -> None:
    monkeypatch.setattr(_checkpoint.constants, "HF_HUB_OFFLINE", offline)
    monkeypatch.setenv("SIE_HF_FALLBACK", str(fallback).lower())
    denied = Mock(side_effect=AssertionError("missing offline checkpoint attempted network access"))
    monkeypatch.setattr("socket.socket.connect", denied)
    with pytest.raises(LocalEntryNotFoundError):
        _checkpoint.resolve_checkpoint(MODEL, revision="b" * 40, allow_patterns=["config.json"])
    assert cache.is_dir()
    denied.assert_not_called()


def test_online_download_preserves_revision_patterns_and_configured_cache(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_checkpoint.constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setenv("SIE_HF_FALLBACK", "true")
    download = Mock(return_value=str(cache))
    monkeypatch.setattr(_checkpoint, "snapshot_download", download)
    patterns = ("config.json", "model*.safetensors")
    assert _checkpoint.resolve_checkpoint(MODEL, revision=REVISION, allow_patterns=patterns) == cache
    download.assert_called_once_with(
        repo_id=MODEL,
        revision=REVISION,
        allow_patterns=list(patterns),
        cache_dir=cache.parents[2],
        local_files_only=False,
    )


def test_local_directory_bypasses_hub_and_cache_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    denied = Mock(side_effect=AssertionError("local checkpoint used Hub/cache lookup"))
    monkeypatch.setattr(_checkpoint, "snapshot_download", denied)
    monkeypatch.setattr(_checkpoint, "get_cache_config", denied)
    assert _checkpoint.resolve_checkpoint(tmp_path, revision=REVISION, allow_patterns=["config.json"]) == (
        tmp_path.resolve()
    )
    denied.assert_not_called()


def test_local_symlink_resolves_to_its_target(tmp_path: Path) -> None:
    # #1143: a local checkpoint reached through a symlink resolves once, to
    # the target it points at now, so later reads cannot be retargeted.
    real = tmp_path / "real-checkpoint"
    real.mkdir()
    link = tmp_path / "linked-checkpoint"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation not permitted on this platform")

    assert _checkpoint.resolve_checkpoint(link, revision=None, allow_patterns=["config.json"]) == real.resolve()


def test_offline_snapshot_missing_scoring_config_without_marker_is_incomplete(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #1143: offline, a cached snapshot missing decision_config.json with no
    # .no_exist marker confirming its absence must not load as "no scoring
    # config" (unversioned, segment-less scoring).
    monkeypatch.setattr(_checkpoint.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("SIE_HF_FALLBACK", "false")

    with pytest.raises(FileNotFoundError, match="incomplete"):
        _checkpoint.resolve_checkpoint(MODEL, revision=REVISION, allow_patterns=["config.json", "decision_config.json"])


def test_offline_snapshot_missing_scoring_config_with_marker_loads(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_checkpoint.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("SIE_HF_FALLBACK", "false")
    marker = cache.parent.parent / ".no_exist" / REVISION / "decision_config.json"
    marker.parent.mkdir(parents=True)
    marker.touch()

    assert (
        _checkpoint.resolve_checkpoint(MODEL, revision=REVISION, allow_patterns=["config.json", "decision_config.json"])
        == cache
    )


def test_online_download_records_scoring_config_absence_marker(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Absence is confirmed against the pinned commit's file listing (a
    # downloads-enabled snapshot_download can silently fall back to an
    # incomplete cache, so reaching the snapshot proves nothing): leave the
    # .no_exist marker a later offline load can check (#1143, #1204 review).
    monkeypatch.setattr(_checkpoint.constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setenv("SIE_HF_FALLBACK", "true")
    monkeypatch.setattr(_checkpoint, "snapshot_download", Mock(return_value=str(cache)))

    class FakeHfApi:
        def model_info(self, repo_id: str, *, revision: str, timeout: float) -> SimpleNamespace:
            assert (repo_id, revision) == (MODEL, REVISION)
            assert timeout is not None  # bounded confirmation (#1204 review)
            return SimpleNamespace(siblings=[SimpleNamespace(rfilename="config.json")])

    monkeypatch.setattr(_checkpoint, "HfApi", FakeHfApi)

    patterns = ("config.json", "decision_config.json")
    assert _checkpoint.resolve_checkpoint(MODEL, revision=REVISION, allow_patterns=patterns) == cache
    assert (cache.parent.parent / ".no_exist" / REVISION / "decision_config.json").is_file()


def test_online_lookup_failure_leaves_no_marker(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A failed confirming lookup proves nothing either way: resolution still
    # returns the snapshot, but no marker is recorded.
    monkeypatch.setattr(_checkpoint.constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setenv("SIE_HF_FALLBACK", "true")
    monkeypatch.setattr(_checkpoint, "snapshot_download", Mock(return_value=str(cache)))

    class FailingHfApi:
        def model_info(self, repo_id: str, *, revision: str, timeout: float) -> SimpleNamespace:
            raise TimeoutError("metadata lookup timed out")

    monkeypatch.setattr(_checkpoint, "HfApi", FailingHfApi)

    patterns = ("config.json", "decision_config.json")
    assert _checkpoint.resolve_checkpoint(MODEL, revision=REVISION, allow_patterns=patterns) == cache
    assert not (cache.parent.parent / ".no_exist" / REVISION / "decision_config.json").exists()


@pytest.mark.parametrize("adapter_class", [GLiNER2DecideAdapter, LayaAdapter])
def test_decide_and_laya_use_the_configured_cache_without_network(
    cache: Path, monkeypatch: pytest.MonkeyPatch, adapter_class: type[GLiNER2DecideAdapter] | type[LayaAdapter]
) -> None:
    monkeypatch.setattr(_checkpoint.constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setenv("SIE_HF_FALLBACK", "false")
    denied = Mock(side_effect=AssertionError("adapter checkpoint attempted network access"))
    monkeypatch.setattr("socket.socket.connect", denied)
    adapter = adapter_class(MODEL, revision=REVISION)
    assert adapter._checkpoint_dir() == cache
    denied.assert_not_called()


def test_pplx_load_uses_the_configured_cache_before_reading_weights(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_checkpoint.constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setenv("SIE_HF_FALLBACK", "false")
    denied = Mock(side_effect=AssertionError("adapter checkpoint attempted network access"))
    monkeypatch.setattr("socket.socket.connect", denied)
    # The pplx patterns include decision_config.json; present it so the
    # offline completeness check (#1143) passes and resolution reaches the
    # config reader below.
    (cache / "decision_config.json").write_text("{}")
    # Stop at the native config reader: resolution must finish before any model
    # initialization, and this cache fixture intentionally contains no weights.
    read_config = Mock(side_effect=ValueError("checkpoint reader reached"))
    monkeypatch.setattr(pplx_module, "checkpoint_config", read_config)
    adapter = pplx_module.PerplexityDecisionAdapter(MODEL, revision=REVISION)
    with pytest.raises(ValueError, match="checkpoint reader reached"):
        adapter.load("cpu")
    read_config.assert_called_once_with(cache)
    denied.assert_not_called()
