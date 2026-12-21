"""Resolve admitted LoRA sources through the configured model-cache policy.

This module neither declares nor authorizes adapters. Callers must resolve their
served alias and admit its source/revision before calling this load-time helper.
It has no PEFT, GLiNER or model-runtime dependency.
"""

import json
import os
from pathlib import Path
from typing import Any

import huggingface_hub
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
from huggingface_hub.utils import validate_repo_id
from sie_sdk.cache import ensure_model_cached, get_cache_config

from sie_server.adapters.lora import LoraRefusedError, LoraUnavailableError
from sie_server.config.model import is_immutable_revision
from sie_server.config.serving_artifacts import _is_cache_owned_file

_FILES = ("adapter_config.json", "adapter_model.safetensors")


def read_lora_config(directory: Path) -> dict[str, Any]:
    """Read an adapter's configuration, refusing content that PEFT cannot tell from its own errors.

    PEFT raises a bare ``TypeError`` for JSON that is no object and a bare
    ``KeyError`` for an unknown ``peft_type``.
    """
    raw = json.loads((directory / _FILES[0]).read_text())
    if not isinstance(raw, dict):
        raise LoraRefusedError("LoRA configuration must be a JSON object")
    if raw.get("peft_type") != "LORA":
        raise LoraRefusedError("LoRA configuration must have the peft_type 'LORA'")
    return raw


def _check_files(directory: Path, *, repo_root: Path | None = None, optional: tuple[str, ...] = ()) -> Path:
    for filename in (*_FILES, *optional):
        path = directory / filename
        if filename in optional and not path.is_symlink() and not path.exists():
            continue
        resolved = path.resolve()
        # Ownership (not location) is the policy: repository blobs and the
        # cache-level shared Xet blob store are both legitimate targets.
        if not resolved.is_relative_to(directory) and (
            repo_root is None or not _is_cache_owned_file(resolved, repo_root)
        ):
            raise ValueError("LoRA artifact escapes its declared directory or repository blobs")
        if not path.is_file():
            raise ValueError(f"LoRA source ships no {filename}")
    return directory


def _fetch_unsettled(source: str, revision: str, repository: Path, filenames: tuple[str, ...], cache: Path) -> None:
    for filename in filenames:
        if any(
            path.is_symlink() or path.exists()
            for path in (repository / "snapshots" / revision / filename, repository / ".no_exist" / revision / filename)
        ):
            continue
        try:
            huggingface_hub.hf_hub_download(
                source, filename, revision=revision, cache_dir=str(cache), token=os.environ.get("HF_TOKEN")
            )
        except EntryNotFoundError as error:
            # LocalEntryNotFoundError, a subclass, means the Hub was not reached: the file is not known to be absent.
            if isinstance(error, LocalEntryNotFoundError):
                raise


def _check_repository(repository: Path) -> None:
    # The configured cache root may intentionally be a symlink; it is already
    # canonicalized. Derived repositories and layout directories may not alias
    # another repository or snapshot.
    for directory in (repository, *(repository / name for name in ("snapshots", "refs", "blobs"))):
        if directory.resolve() != directory:
            raise ValueError("LoRA cache repository directories cannot be aliases")


def resolve_lora_source(source: str, revision: str | None = None, *, optional: tuple[str, ...] = ()) -> Path:
    """Return the admitted two-file adapter from local, cluster or allowed Hub storage.

    ``optional`` names further files of the adapter, and each one present passes the same ownership checks
    as the adapter weights. With Hub fallback, every file the cached revision neither holds nor is recorded
    by the Hub cache to lack is fetched from that revision.

    Explicit local directories (including a selected root symlink) are supported
    without a Hub revision. Hub pins must be immutable commits. An unpinned Hub
    source uses only its cached ``refs/main`` commit, never an arbitrary snapshot.
    Standard snapshot-file links to this repository's blobs remain supported.
    Missing files, redirected paths or a missing exact revision fail closed.

    Raises:
        LoraRefusedError: The Hub answered that the revision has no such required file.
        LoraUnavailableError: The cached copy of a remote source is unusable. It can be the leftover of an
            interrupted download, so it says nothing about the source.
        ValueError: The declaration is invalid, or a local directory is missing, incomplete or redirected.
    """
    directory = Path(source)
    if directory.is_dir():
        if revision is not None:
            raise ValueError("A local LoRA directory cannot honor a Hugging Face revision pin")
        directory = directory.resolve()
        repository = directory.parent.parent
        if (
            directory.parent.name == "snapshots"
            and is_immutable_revision(directory.name)
            and repository.name.startswith("models--")
        ):
            _check_repository(repository)
            return _check_files(directory, repo_root=repository, optional=optional)
        return _check_files(directory, optional=optional)

    validate_repo_id(source)
    if revision is not None and not is_immutable_revision(revision):
        raise ValueError("LoRA revision must be an immutable 40-hex commit SHA")
    try:
        return _resolve_hub_source(source, revision, optional)
    except LoraRefusedError:
        raise
    except ValueError as error:
        # Several request and Hub errors are also ValueErrors; those keep their type and status.
        if isinstance(error, OSError):
            raise
        raise LoraUnavailableError(str(error)) from error


def _resolve_hub_source(source: str, revision: str | None, optional: tuple[str, ...]) -> Path:
    config = get_cache_config()
    repository = config.local_cache.resolve() / f"models--{source.replace('/', '--')}"
    _check_repository(repository)
    if revision is None:
        reference = repository / "refs" / "main"
        if reference.is_symlink():
            raise ValueError("LoRA default revision cannot be a file alias")
        if reference.is_file() and not is_immutable_revision(reference.read_text().strip()):
            raise ValueError("LoRA cached default revision must be an immutable commit SHA")
    cached = ensure_model_cached(
        source,
        config,
        revision=revision or "main",
        allow_patterns=[*_FILES, *optional],
        required_files=list(_FILES),
    )
    if cached.resolve() != repository:
        raise ValueError("LoRA cache returned a different repository")
    _check_repository(repository)

    if revision is None:
        reference = repository / "refs" / "main"
        if reference.is_symlink():
            raise ValueError("LoRA default revision cannot be a file alias")
        revision = reference.read_text().strip()
        if not is_immutable_revision(revision):
            raise ValueError("LoRA cached default revision must be an immutable commit SHA")
    directory = repository / "snapshots" / revision
    if directory.resolve() != directory:
        raise ValueError("LoRA snapshot cannot alias another revision or repository")
    if config.hf_fallback:
        # The Hub library answers a failed listing with the revision's cached files, complete or not.
        _fetch_unsettled(source, revision, repository, (*_FILES, *optional), config.local_cache)
    for filename in _FILES:
        if not (directory / filename).exists() and (repository / ".no_exist" / revision / filename).exists():
            raise LoraRefusedError(f"its repository has no {filename}")
    return _check_files(directory, repo_root=repository, optional=optional)
