"""Resolve native checkpoint paths using the configured local cache policy."""

from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import HfApi, constants, snapshot_download
from sie_sdk.cache import get_cache_config

# The scoring config whose absence changes semantics (``label_scoring.SCORING_CONFIG``):
# present it pins version/calibration/segments; absent the adapter runs unversioned.
_SCORING_CONFIG = "decision_config.json"


def _scoring_config_marker(snapshot: Path) -> Path:
    """The hub cache's ``.no_exist`` marker for the scoring config at this snapshot.

    ``huggingface_hub`` writes ``<repo cache>/.no_exist/<commit>/<file>`` when an
    online lookup confirms a file absent at a commit. The snapshot path is
    ``<repo cache>/snapshots/<commit>``, so the marker path derives from it
    without reproducing HF's repo-folder encoding.
    """
    return snapshot.parent.parent / ".no_exist" / snapshot.name / _SCORING_CONFIG


def _confirm_scoring_config(snapshot: Path, allow_patterns: Sequence[str], *, offline: bool, repo_id: str) -> None:
    """Distinguish "no scoring config at this revision" from "incomplete cache" (#1143).

    An offline ``snapshot_download`` returns the cached snapshot dir without
    checking its files, so a cache missing ``decision_config.json`` would load
    as "no scoring config" and the model would silently run without its
    version and segments. Offline, absence counts as confirmed only when the
    hub cache carries the ``.no_exist`` marker for this commit. Online, a
    download with networking enabled can still silently fall back to an
    incomplete cached snapshot when metadata lookup fails, so absence is
    confirmed against the revision's file listing at the pinned commit
    (bounded `model_info` lookup) instead; only a confirmed absence
    records the marker (best effort) a later offline load can check.
    """
    if _SCORING_CONFIG not in allow_patterns:
        return
    if (snapshot / _SCORING_CONFIG).is_file():
        return
    marker = _scoring_config_marker(snapshot)
    if offline:
        if not marker.is_file():
            raise FileNotFoundError(
                f"{_SCORING_CONFIG} is missing from the cached snapshot at {snapshot} and the hub cache "
                f"has no .no_exist marker confirming its absence at this revision: the offline cache is "
                f"incomplete (or was populated without this file). Re-fetch the checkpoint online once, "
                f"or load from a local directory."
            )
    else:
        # Bounded, commit-pinned lookup (the default transport timeout can be
        # None, which would stall resolution indefinitely): only a complete
        # sibling listing confirming absence earns the marker; unavailable
        # siblings or a failed/timed-out lookup confirm nothing either way.
        try:
            info = HfApi().model_info(repo_id, revision=snapshot.name, timeout=10)
        except Exception:  # noqa: BLE001 -- a failed lookup confirms nothing either way
            return
        siblings = getattr(info, "siblings", None)
        if siblings is None:
            return
        if _SCORING_CONFIG in {sibling.rfilename for sibling in siblings}:
            return  # Present at the revision but not downloaded: leave unmarked.
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch(exist_ok=True)
        except OSError:
            pass  # Confirmation only sharpens later offline errors; never fail a good download for it.


def resolve_checkpoint(model_name_or_path: str | Path, *, revision: str | None, allow_patterns: Sequence[str]) -> Path:
    """Keep local paths local and resolve Hub snapshots under the serving cache policy.

    A local directory is returned resolved, so callers read (and launch engines
    at) the target the symlink pointed at when resolution happened, not
    wherever it points when they get around to reading (#1143).
    """
    directory = Path(model_name_or_path)
    if directory.is_dir():
        return directory.resolve()
    config = get_cache_config()
    offline = constants.HF_HUB_OFFLINE or not config.hf_fallback
    snapshot = Path(
        snapshot_download(
            repo_id=str(model_name_or_path),
            revision=revision,
            allow_patterns=list(allow_patterns),
            cache_dir=config.local_cache,
            local_files_only=offline,
        )
    )
    _confirm_scoring_config(snapshot, allow_patterns, offline=offline, repo_id=str(model_name_or_path))
    return snapshot
