from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import yaml
from sie_sdk.storage import StorageBackend, get_storage_backend, is_cloud_path, join_path

from sie_config import metrics as sie_metrics

logger = logging.getLogger(__name__)

# First line of a stored model that replaces the built-in one as it is. Without
# it, the model may hold only what an append sent. Older versions ignore it.
_REPLACEMENT_MARK = "# Replaces the built-in model.\n"


def as_replacement(config_yaml: str) -> str:
    """The text to store for a model that a restart must not complete from the built-in one."""
    return _REPLACEMENT_MARK + config_yaml


def is_replacement(stored_yaml: str) -> bool:
    return stored_yaml.startswith(_REPLACEMENT_MARK)


class StoreUnavailableError(OSError):
    """The store cannot be read or written now. It says nothing about what the store holds."""


@contextmanager
def _store_access(action: str) -> Iterator[None]:
    try:
        yield
    except Exception as e:
        msg = f"Cannot {action}: {e}"
        raise StoreUnavailableError(msg) from e


class StoredModel(NamedTuple):
    config: dict
    replaces_built_in: bool


class ConfigStore:
    """Mutable config store backed by local filesystem, S3, GCS, or Azure Blob.

    The backend is auto-detected from the base_dir URL scheme:
    - Local path (e.g., /tmp/config-store) -> LocalBackend
    - s3://bucket/prefix -> S3Backend
    - gs://bucket/prefix -> GCSBackend
    - abfs(s)://container@account.dfs.core.windows.net/prefix -> AzureBlobBackend

    Layout (same for all backends):
        {base_dir}/models/{model_id}.yaml   # Per-model config files
        {base_dir}/aliases.yaml              # Model aliases (alias -> target spec)
        {base_dir}/epoch                     # Monotonic counter (plain text integer)

    Args:
        base_dir: Root path for config storage. Accepts local path, s3://, gs://, abfs://, or abfss://.

    Note:
        Alibaba OSS is supported for model/cache objects, but not here: OSS
        PutObject cannot satisfy the non-empty ETag compare-and-swap contract
        required by mutable config epochs.
    """

    def __init__(self, base_dir: str) -> None:
        self._base_dir = base_dir.rstrip("/")
        if self._base_dir.startswith("oss://"):
            raise ValueError(
                "Alibaba OSS cannot be used as a mutable ConfigStore because OSS PutObject "
                "cannot satisfy the required epoch compare-and-swap contract; use local/PVC, s3://, gs://, "
                "or abfs(s):// storage"
            )
        self._backend: StorageBackend = get_storage_backend(self._base_dir)
        self._models_path = join_path(self._base_dir, "models")
        self._epoch_path = join_path(self._base_dir, "epoch")
        self._aliases_path = join_path(self._base_dir, "aliases.yaml")
        self._is_cloud = is_cloud_path(self._base_dir)

        # For local backend, ensure directories exist
        if not self._is_cloud:
            Path(self._models_path).mkdir(parents=True, exist_ok=True)

    @property
    def base_dir(self) -> str:
        return self._base_dir

    def read_epoch(self) -> int:
        """Read the current epoch value.

        Returns:
            Current epoch, or 0 if epoch file doesn't exist.

        Raises:
            StoreUnavailableError: If the epoch cannot be read. Zero would send
                every gateway back to the start.
        """
        with _store_access("read the epoch"):
            if not self._backend.exists(self._epoch_path):
                return 0
            content = self._backend.read_text(self._epoch_path).strip()
        try:
            return int(content) if content else 0
        except ValueError:
            logger.warning("The stored epoch is not a number, returning 0")
            return 0

    def increment_epoch(self) -> int:
        """Increment epoch by 1 and return the new value. Single-writer only.

        On success, records the new epoch through the canonical
        `sie.config.epoch` OTel gauge. On backend write failure, records
        `sie.config.store.writes{operation="increment_epoch",outcome="failure"}`
        through the same facade and re-raises so the caller (the write handler)
        returns 5xx rather than silently losing the epoch bump.
        """
        current = self.read_epoch()
        new_epoch = current + 1
        try:
            with _store_access("write the epoch"):
                self._backend.write_text(self._epoch_path, str(new_epoch))
        except Exception:
            sie_metrics.record_store_write(
                sie_metrics.STORE_OP_INCREMENT_EPOCH,
                sie_metrics.STORE_RESULT_FAILURE,
            )
            raise
        sie_metrics.record_store_write(
            sie_metrics.STORE_OP_INCREMENT_EPOCH,
            sie_metrics.STORE_RESULT_SUCCESS,
        )
        sie_metrics.set_epoch(new_epoch)
        return new_epoch

    def _validate_model_id(self, model_id: str) -> None:
        """Reject model IDs containing the reserved '__' sequence.

        Raises:
            ValueError: If model_id contains '__'.
        """
        if "__" in model_id:
            raise ValueError(
                f"Model ID {model_id!r} contains reserved sequence '__'. Use '/' as the separator (e.g., 'org/model')."
            )

    def write_model(self, model_id: str, config_yaml: str) -> None:
        """Write a model config YAML to the store.

        The model_id is sanitized for path use (/ -> __).

        Args:
            model_id: Model identifier (e.g., "BAAI/bge-m3").
            config_yaml: Raw YAML content to persist.

        Raises:
            ValueError: If model_id contains reserved sequence '__'.
        """
        self._validate_model_id(model_id)
        filename = model_id.replace("/", "__") + ".yaml"
        filepath = join_path(self._models_path, filename)
        try:
            with _store_access(f"write the config of {model_id!r}"):
                self._backend.write_text(filepath, config_yaml)
        except Exception:
            sie_metrics.record_store_write(
                sie_metrics.STORE_OP_WRITE_MODEL,
                sie_metrics.STORE_RESULT_FAILURE,
            )
            raise
        sie_metrics.record_store_write(
            sie_metrics.STORE_OP_WRITE_MODEL,
            sie_metrics.STORE_RESULT_SUCCESS,
        )
        logger.debug("Wrote model config: %s", filepath)

    def read_model(self, model_id: str) -> str | None:
        """Read a model config YAML from the store.

        Args:
            model_id: Model identifier.

        Returns:
            YAML content string, or None if not found or not text.

        Raises:
            ValueError: If model_id contains reserved sequence '__'.
            StoreUnavailableError: If the store cannot be read.
        """
        self._validate_model_id(model_id)
        filename = model_id.replace("/", "__") + ".yaml"
        filepath = join_path(self._models_path, filename)
        with _store_access(f"read the config of {model_id!r}"):
            if not self._backend.exists(filepath):
                return None
            try:
                return self._backend.read_text(filepath)
            except UnicodeDecodeError:
                logger.warning("The stored model config is not UTF-8: %s", model_id)
                return None

    def has_model(self, model_id: str) -> bool:
        """Return whether the store holds a config of this model.

        Raises:
            ValueError: If model_id contains reserved sequence '__'.
            StoreUnavailableError: If the store cannot be read.
        """
        self._validate_model_id(model_id)
        filepath = join_path(self._models_path, model_id.replace("/", "__") + ".yaml")
        with _store_access(f"read the config of {model_id!r}"):
            return self._backend.exists(filepath)

    def delete_model(self, model_id: str) -> bool:
        """Delete one API-persisted model config.

        Returns ``True`` only when a stored file/object existed. A repeated
        delete is a successful no-op. The caller owns write serialization, the
        epoch bump before the deletion and the registry mutation after it.

        Raises:
            ValueError: If model_id contains reserved sequence ``__``.
        """
        if not self.has_model(model_id):
            return False
        filepath = join_path(self._models_path, model_id.replace("/", "__") + ".yaml")
        try:
            with _store_access(f"delete the config of {model_id!r}"):
                self._backend.delete_file(filepath)
        except Exception:
            sie_metrics.record_store_write(
                sie_metrics.STORE_OP_DELETE_MODEL,
                sie_metrics.STORE_RESULT_FAILURE,
            )
            raise
        sie_metrics.record_store_write(
            sie_metrics.STORE_OP_DELETE_MODEL,
            sie_metrics.STORE_RESULT_SUCCESS,
        )
        logger.debug("Deleted model config: %s", filepath)
        return True

    def list_models(self) -> list[str]:
        """List all stored model IDs.

        Returns:
            List of model IDs (with / restored from __).

        Raises:
            StoreUnavailableError: If the store cannot be listed.
        """
        with _store_access("list the stored models"):
            if not self._is_cloud:
                # Path.glob gives nothing for a directory it may not read.
                next(Path(self._models_path).iterdir(), None)
            filenames = list(self._backend.list_files(self._models_path, "*.yaml"))
        return sorted(fn.removesuffix(".yaml").replace("__", "/") for fn in filenames)

    def load_all_models(self) -> dict[str, StoredModel]:
        """Load all model configs from the store.

        Returns:
            Dict mapping model_id to the parsed YAML config and its mark.
        """
        result: dict[str, StoredModel] = {}
        for model_id in self.list_models():
            content = self.read_model(model_id)
            if content:
                try:
                    result[model_id] = StoredModel(yaml.safe_load(content) or {}, is_replacement(content))
                except yaml.YAMLError:
                    logger.exception("Failed to parse stored model config: %s", model_id)
        return result

    def read_aliases(self) -> dict[str, str]:
        """Read the stored model aliases, or an empty mapping when none are stored.

        Raises:
            ValueError: If the stored document is not a mapping of strings.
        """
        if not self._backend.exists(self._aliases_path):
            return {}
        loaded = yaml.safe_load(self._backend.read_text(self._aliases_path))
        if loaded is None:
            return {}
        if not isinstance(loaded, dict) or not all(
            isinstance(alias, str) and isinstance(target, str) for alias, target in loaded.items()
        ):
            msg = f"{self._aliases_path} is not a mapping of alias to target"
            raise ValueError(msg)
        return dict(loaded)

    def write_aliases(self, aliases: dict[str, str]) -> None:
        """Replace the stored model aliases with ``aliases``."""
        content = yaml.safe_dump(dict(sorted(aliases.items())), default_flow_style=False)
        try:
            with _store_access("write the model aliases"):
                self._backend.write_text(self._aliases_path, content)
        except Exception:
            sie_metrics.record_store_write(
                sie_metrics.STORE_OP_WRITE_ALIASES,
                sie_metrics.STORE_RESULT_FAILURE,
            )
            raise
        sie_metrics.record_store_write(
            sie_metrics.STORE_OP_WRITE_ALIASES,
            sie_metrics.STORE_RESULT_SUCCESS,
        )
