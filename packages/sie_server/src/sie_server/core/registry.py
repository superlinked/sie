"""Model registry for managing loaded models.

The registry handles:
- Tracking which models are loaded
- Async-safe load/unload orchestration with locks
- Memory management with LRU eviction (proactive + reactive)
- On-demand config discovery
- Hot reload of model configurations (when enabled)

Model loading workflow is delegated to ModelLoader.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import json
import logging
import math
import threading
import time
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Coroutine, Iterable, Mapping
from pathlib import Path
from typing import Any, NoReturn

from sie_sdk.storage import is_cloud_path

from sie_server.adapters._generation_base import GenerationAdapter
from sie_server.adapters.base import ModelAdapter, released_bytes
from sie_server.adapters.lora import LoraStateUncertainError
from sie_server.config.device_groups import resolve_device_group, validate_tensor_parallel_size
from sie_server.config.engine import EngineConfig
from sie_server.config.model import ModelConfig
from sie_server.config.routing import validate_model_routing
from sie_server.config.upstreams import validate_profile_upstreams
from sie_server.core import gc_heap
from sie_server.core.disk_cache import DiskCacheConfig, ModelDiskCacheManager
from sie_server.core.hot_reload import HotReloader
from sie_server.core.load_errors import (
    DevicePlacementError,
    EngineExitedError,
    LoadErrorClass,
    LoadFailure,
    ModelConfigurationError,
    ModelLoadTimeoutError,
    classify_load_error,
    permanent_lora_failure,
)
from sie_server.core.loader import (
    expand_profile_variants,
    load_model_configs,
    reject_unservable_device,
    serves_remotely,
    validate_loadtime_options,
)
from sie_server.core.memory import MemoryConfig, MemoryManager
from sie_server.core.model_loader import DEFAULT_MAX_LORAS, LoadedLora, LoadedModel, LoraLoadFailure, ModelLoader
from sie_server.core.oom import is_oom_error
from sie_server.core.pool_isolation import (
    counts_toward_pool_isolation,
    validate_no_legacy_scalar_lora_id,
    validate_pool_isolation,
)
from sie_server.core.postprocessor_registry import PostprocessorRegistry
from sie_server.core.preprocessor_registry import PreprocessorRegistry
from sie_server.core.residency import EvictionResult, select_eviction_candidate
from sie_server.core.worker import ModelWorker
from sie_server.core.worker.types import AdaptiveBatchingParams, LoraLoadFailedError
from sie_server.observability.worker_telemetry import refresh_worker_metric_context, worker_telemetry

logger = logging.getLogger(__name__)

# Error messages
_ERR_MODEL_NOT_FOUND = "Model '{name}' not found in registry"
_ERR_MODEL_NOT_LOADED = "Model '{name}' is not loaded"
_ERR_MODEL_ALREADY_LOADED = "Model '{name}' is already loaded"
_ERR_OOM_RELEASE_FAILED = "{oom}; releasing the failed attempt raised, so no model was evicted to retry it"
_ERR_OOM_ONLY_RELEASING = "{oom}; the unpinned models left are still releasing optional memory"

_ENGINE_STABLE_UPTIME_S = 600.0
# Same bound as ``evict_lru_excluding``'s load-lock wait. A graph drop finishes
# well inside it; a stuck adapter must not pin the memory monitor past it.
_OPTIONAL_MEMORY_RELEASE_TIMEOUT_S = 5.0

# A failed LoRA load is retried after 5 s, doubling per consecutive failure up
# to 5 minutes.
_LORA_RETRY_BASE_S = 5.0
_LORA_RETRY_MAX_S = 300.0


class _ConfigChangedDuringLoadError(RuntimeError):
    """The downloaded config is no longer current; a later request may retry."""


def _base_model_id(raw: str) -> str:
    """Bare ``sie_id`` with any ``:profile`` suffix removed, lowercased.

    HuggingFace org/model ids contain ``/`` but never ``:``, so the part before
    the first ``:`` is the base model and the rest is a profile name. Used where
    the base model is what matters (e.g. disk weights, which a profile variant
    shares with its base).
    """
    return raw.split(":", maxsplit=1)[0].strip().lower()


def _canonical_pinned_id(raw: str) -> str:
    """Canonicalise a pinned id, preserving non-default profile variants.

    The worker keys ``_loaded`` / configs / memory by the FULL profile-qualified
    id for non-default profiles (``loader._expand_profile_variants`` materialises
    each as its own ``{base}:{profile}`` config), so the pinned set must keep
    that granularity to load and protect the right unit. Mirrors the gateway's
    canonicalization (``pools.rs``): the literal ``:default`` folds to the bare
    base; any other ``:profile`` is preserved. Everything is lowercased for
    case-insensitive matching against the loaded keys.

    Splits on the first ``:`` (HF ids contain ``/`` but never ``:``, and profile
    names are single-segment), so a single-colon id is the only valid shape.
    """
    base, sep, profile = raw.strip().lower().partition(":")
    base = base.strip()
    profile = profile.strip()
    if not sep or not profile or profile == "default":
        return base
    return f"{base}:{profile}"


def _normalize_pinned(pinned: Iterable[str] | None) -> frozenset[str]:
    """Normalise a raw pinned-model list into a lowercase canonical-id frozenset.

    Profile-qualified ids are preserved (only ``:default`` folds to the base).
    """
    if not pinned:
        return frozenset()
    return frozenset(canonical for raw in pinned if (canonical := _canonical_pinned_id(raw)))


def _model_config_semantic_hash(config: ModelConfig) -> str:
    """Stable hash for config equality that ignores Pydantic private attrs.

    ``license`` is left out: a changed config unloads the model, and the licence
    does not affect serving.
    """
    payload = json.dumps(config.model_dump(mode="json", exclude={"license"}), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _model_configs_semantically_equal(left: ModelConfig | None, right: ModelConfig) -> bool:
    return left is not None and _model_config_semantic_hash(left) == _model_config_semantic_hash(right)


def _config_base_name(name: str, config: ModelConfig) -> str:
    source = config.synthetic_profile_variant_source
    return source[0] if source is not None else name


def _is_python_runtime_adapter(adapter_path: str) -> bool:
    return not adapter_path.startswith("sie_server_rust.")


def _engine_exit_code(adapter: ModelAdapter) -> int | None:
    """Return the adapter's engine exit code, treating a failing probe as a running engine."""
    try:
        exit_code = adapter.engine_exit_code()
    except Exception:
        logger.exception("adapter.engine_exit_code() raised; treating the engine as running")
        return None
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        return None
    return exit_code


def _adapter_has_releasable_memory(adapter: ModelAdapter) -> bool:
    """Whether the adapter can drop optional memory without taking its lock."""
    try:
        return bool(adapter.has_releasable_memory())
    except Exception:
        logger.exception("has_releasable_memory failed; treating the adapter as holding nothing")
        return False


def _raise_after_release(error: RuntimeError, release: Callable[[], object]) -> NoReturn:
    """Release a failed load outside its except clause, then raise its error.

    The error's traceback frames hold what the attempt allocated; clearing them first
    lets the release's collection reclaim it at once.
    """
    traceback.clear_frames(error.__traceback__)
    release()
    raise error


def _released(teardown: Callable[[], None]) -> None:
    """Run ``teardown`` as a release, during which no load freezes the heap."""
    with gc_heap.releasing():
        teardown()


def _collect_then_unload(adapter: ModelAdapter) -> None:
    """Release a failed load: collect garbage, then ``unload()``.

    The failed attempt's allocations are reachable only through its
    exception's traceback, so a collection frees them only once nothing
    refers to that exception. The caller must have left the ``except``
    clause and, on the event loop, ended the task step that delivered it;
    the loader keeps the thread that ran the load from holding it.
    """
    with gc_heap.releasing():
        gc_heap.collect()
        adapter.unload()


def _adapter_load_required_bytes(adapter: ModelAdapter, memory_manager: MemoryManager) -> int | None:
    """Return an adapter-provided load-headroom estimate, if any."""
    stats = memory_manager.get_stats()
    if stats.total_bytes <= 0:
        return None

    try:
        required = adapter.load_required_memory_bytes(
            device_type=stats.device_type,
            device_total_bytes=stats.total_bytes,
        )
    except Exception:
        logger.exception("adapter.load_required_memory_bytes() raised; falling back to pressure-only eviction")
        return None
    if isinstance(required, bool) or not isinstance(required, int) or required <= 0:
        return None
    return min(required, stats.total_bytes)


def _normalize_device(device: str) -> str:
    """Return ``device`` as torch and the adapters spell it: ``CUDA:0`` becomes ``cuda:0``."""
    return device.strip().lower()


def _normalize_devices(device: str, devices: list[str] | None) -> list[str]:
    """Return a non-empty, de-duplicated device list preserving order."""
    raw_devices = devices or [device]
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in raw_devices:
        item = _normalize_device(raw)
        if not item or item in seen:
            continue
        normalized.append(item)
        seen.add(item)
    return normalized or [device]


def _device_family(device: str) -> str:
    """Return the root device family (``cuda`` for ``cuda:0``)."""
    return device.split(":", 1)[0].lower()


def declared_tensor_parallel_size(config: ModelConfig) -> int:
    """Return the width a config declares, defaulting to one.

    Read from the same resolved profile the loader builds adapter kwargs from,
    so the registry reserves exactly the devices the adapter will claim. A
    malformed value is reported as a load failure rather than silently treated
    as one, because a width that reads as one would serve on a single card
    while the operator believes several are in use.

    A config with no resolvable default profile raises here rather than
    defaulting, for the same reason: the loader would fail on it moments later
    anyway, and a width guessed from an unreadable profile is the one answer
    that fails quietly.
    """
    declared = config.resolve_profile("default").loadtime.get("tensor_parallel_size")
    if declared is None:
        return 1
    return validate_tensor_parallel_size(declared)


class ModelRegistry:
    """Registry for managing model configs and loaded models.

    The registry maintains:
    - All discovered model configs from the models/ directory (local or cloud)
    - Currently loaded model adapters and their devices
    - Paths to model directories for adapter loading

    Usage:
        registry = ModelRegistry(models_dir=Path("./models"))
        await registry.load_async("bge-m3", device="cuda:0")
        adapter = registry.get("bge-m3")
        results = adapter.encode(items, output_types=["dense"])
        await registry.unload_async("bge-m3")
    """

    def __init__(
        self,
        models_dir: Path | str | None = None,
        memory_config: MemoryConfig | None = None,
        drain_timeout_s: float = 30.0,
        model_filter: list[str] | None = None,
        device: str = "cpu",
        devices: list[str] | None = None,
        engine_config: EngineConfig | None = None,
        enable_hot_reload: bool = True,
        pool_name: str | None = None,
        pinned_models: Iterable[str] | None = None,
    ) -> None:
        """Initialize the registry.

        Args:
            models_dir: Path to models directory (local path, s3://, gs://, abfs(s)://, or oss://).
                       If None, registry starts empty and configs must be added manually.
            memory_config: Configuration for memory management. If None, uses defaults.
            drain_timeout_s: Timeout in seconds to wait for worker drain before unload.
            model_filter: Optional list of model names to include. If None, all models are
                available; an EMPTY list advertises zero models (a bundle whose adapters
                match no onboarded model must not fall back to the full catalog).
            device: Default device for memory tracking (e.g., "cuda:0", "mps", "cpu").
            devices: Optional ordered list of devices available to this worker.
                When set, lazy model loads place whole models across these
                devices; adapters still receive a single concrete device.
            enable_hot_reload: Whether to enable hot reload of model configs when models_dir is set.
            pool_name: The worker's pool identity (``SIE_POOL``).
                Used to gate the pool-isolation validator that rejects mixing
                generation and non-generation models on the same worker. When
                ``None`` the validator is skipped (e.g. unit tests without a
                pool context).
            pinned_models: Optional list of model ids to pin in memory. Pinned models are
                eager-loaded and never chosen as LRU/idle/OOM eviction victims. Ids may be
                bare (``org/name``) or profile-qualified (``org/name:profile``); non-default
                profiles are first-class variants and are preserved, while ``:default`` folds
                to the base. Matching is case-insensitive against the full canonical id.
        """
        # Store as string to handle cloud URLs
        self._models_dir: str | None = str(models_dir) if models_dir is not None else None
        # `is not None`, not truthiness: an empty filter (zero-match bundle)
        # must stay an empty set — collapsing it to None would advertise the
        # ENTIRE catalog to the gateway from a worker that can serve none of it.
        self._model_filter = set(model_filter) if model_filter is not None else None
        # The filter as given, the ids that it left out at startup, and the
        # models it left out with all their profiles. ``_model_filter`` follows
        # later config updates, so it cannot answer that.
        self._startup_filter = frozenset(model_filter) if model_filter is not None else None
        self._startup_left_out_ids: frozenset[str] | None = None
        self._startup_left_out_models: frozenset[str] = frozenset()
        self._device = _normalize_device(device)
        self._devices = _normalize_devices(device, devices)
        self._device_order = {name: i for i, name in enumerate(self._devices)}
        self._enable_hot_reload = enable_hot_reload
        self._pool_name = pool_name.strip().lower() if pool_name else None
        # Normalised pinned set: bare lowercase sie_ids, never chosen for eviction.
        self._pinned_models: frozenset[str] = _normalize_pinned(pinned_models)
        self._configs: dict[str, ModelConfig] = {}
        self._model_dirs: dict[str, Path] = {}
        self._loaded: dict[str, LoadedModel] = {}
        # Devices held exclusively by a multi-device load: device name -> model.
        # Only a width above one populates this, so a deployment of ordinary
        # single-device models never consults a non-empty map and behaves
        # exactly as it did before widths existed.
        self._device_claims: dict[str, str] = {}
        preprocessor_workers = engine_config.preprocessor_workers if engine_config else None
        self._preprocessor_registry = PreprocessorRegistry(max_workers=preprocessor_workers)
        # Share CPU pool between preprocessor and postprocessor registries
        self._postprocessor_registry = PostprocessorRegistry(self._preprocessor_registry._executor)
        self._memory_config = memory_config or MemoryConfig()
        self._memory_managers = {
            device_name: MemoryManager(device=device_name, config=self._memory_config) for device_name in self._devices
        }
        # Default manager for callers that operate on the registry's primary
        # device. Multi-device code paths use ``_memory_manager_for_device``
        # with the loaded model's concrete device.
        self._memory_manager = self._memory_managers[self._devices[0]]
        self._drain_timeout_s = drain_timeout_s

        # Disk cache management
        self._disk_cache_manager: ModelDiskCacheManager | None = None
        if engine_config is not None and engine_config.disk_cache_enabled:
            from sie_sdk.cache import get_cache_config

            cache_config = get_cache_config()
            threshold = engine_config.disk_pressure_threshold_percent / 100.0
            self._disk_cache_manager = ModelDiskCacheManager(
                DiskCacheConfig(
                    cache_dir=cache_config.local_cache,
                    pressure_threshold=threshold,
                ),
                pinned_provider=self._pinned_disk_repo_ids,
            )
            logger.info(
                "Disk cache manager enabled (threshold=%.0f%%, cache_dir=%s)",
                threshold * 100,
                cache_config.local_cache,
            )

        # Lock order, outermost first: per-model load lock, config update lock,
        # load admission lock, load lock. The load lock guards registry state
        # transitions, eviction decisions and adapter teardown, and is never
        # held across a worker drain, adapter instantiation or adapter load.
        # The admission lock serializes the memory-changing part of every load
        # with other loads and with config mutations. Waiting for an in-flight
        # unload is allowed under any lock except the load lock, because the
        # unload's teardown takes the load lock.
        self._load_lock: asyncio.Lock | None = None  # Created lazily on first use
        self._model_load_locks: dict[str, asyncio.Lock] = {}
        self._load_admission_lock: asyncio.Lock | None = None
        self._config_update_lock: asyncio.Lock | None = None
        # Independent of the load locks: inference can lazily load a model
        # while holding a shared lease. Config writers enter before taking
        # any load/config lock, so they cannot deadlock those readers.
        self._execution_condition = asyncio.Condition()
        self._execution_readers = 0
        self._execution_writer = False
        self._execution_writers_waiting = 0
        self._unload_done: dict[str, asyncio.Event] = {}
        # Async lifecycle state is owned by one long-lived server event loop.
        # Legacy synchronous callers are serialized independently until that
        # loop is known; after binding they submit work back to the owner loop.
        self._lifecycle_loop: asyncio.AbstractEventLoop | None = None
        self._lifecycle_state_lock = threading.Lock()
        self._sync_lifecycle_lock = threading.RLock()
        self._sync_lifecycle_depth = 0
        self._loading: set[str] = set()  # Models currently being loaded
        self._unloading: set[str] = set()  # Models currently being unloaded
        # Failed state. Populated by ``_load_model_background`` when a load
        # raises and by the engine-exit check when a loaded model's engine
        # dies; surfaces ``MODEL_LOAD_FAILED`` errors via the API and
        # short-circuits hot retry loops (see ``start_load_async``). Cleared
        # through ``clear_failure`` on a successful load or a config change.
        self._failed: dict[str, LoadFailure] = {}
        # Consecutive engine exits per model. Survives the reload that clears
        # ``_failed``, so an engine that dies after every load still backs off
        # and eventually fails permanently; reset by a config change or by an
        # engine that stayed up for ``_ENGINE_STABLE_UPTIME_S``.
        self._engine_exits: dict[str, int] = {}

        # Background memory monitor
        self._monitor_task: asyncio.Task[None] | None = None
        self._monitor_running = False
        # Optional-memory releases still running after the monitor stopped
        # waiting. Unloading one of these would join the inference thread the
        # release is on and pin the monitor, so eviction skips them.
        self._optional_release_tasks: dict[str, asyncio.Task[int]] = {}

        # Background idle-evictor (proactive cold-model unload). None unless
        # ``engine_config.idle_evict_s`` is set.
        self._idle_evict_task: asyncio.Task[None] | None = None
        self._idle_evict_running = False
        self._engine_config = engine_config

        # Background fire-and-forget tasks (prevents GC collection)
        self._background_tasks: set[asyncio.Task[None]] = set()

        # Hot reloader (created lazily when started)
        self._hot_reloader: HotReloader | None = None

        # Monotonic config mutation counter used by bundle_config_hash cache
        # in ws.py to detect when configs change and the hash must be recomputed.
        self._config_version: int = 0

        if self._models_dir is not None:
            self._load_configs_from_dir(self._models_dir)
            logger.info("Initializing model registry from %s", self._models_dir)
            logger.info("Found %d models", len(self._configs))
        else:
            logger.info("No models directory specified, starting with empty registry")

        # Model loader - handles the actual loading workflow
        # Convert engine adaptive_batching config to worker params
        adaptive_params = None
        if engine_config and engine_config.adaptive_batching.enabled:
            ab = engine_config.adaptive_batching
            adaptive_params = AdaptiveBatchingParams(
                enabled=True,
                target_p50_ms=ab.target_p50_ms,
                calibration_multiplier=ab.calibration_multiplier,
                min_target_p50_ms=ab.min_target_p50_ms,
                max_target_p50_ms=ab.max_target_p50_ms,
                min_wait_ms=ab.min_wait_ms,
                max_wait_ms=ab.max_wait_ms,
                gain=ab.gain,
                integral_gain=ab.integral_gain,
                window_size=ab.window_size,
                update_interval=ab.update_interval,
                # Starvation detector lives on the runtime params struct so
                # it is configurable per-deployment without touching code.
                # Engine-level defaults (see AdaptiveBatchingConfig) are
                # tuned for production; tests override via direct
                # AdaptiveBatchingParams construction.
                starvation_recovery_enabled=ab.starvation_recovery_enabled,
                starvation_window=ab.starvation_window,
                starvation_batch_size=ab.starvation_batch_size,
            )

        # Build OOM recovery config from the engine config (if present).
        # The registry passes itself as the RegistryCallbacks impl: the
        # ``evict_lru_excluding`` method satisfies the protocol structurally.
        oom_recovery_config = engine_config.oom_recovery.to_runtime() if engine_config is not None else None

        self._loader = ModelLoader(
            preprocessor_registry=self._preprocessor_registry,
            postprocessor_registry=self._postprocessor_registry,
            all_configs=self._configs,
            default_compute_precision=engine_config.default_compute_precision if engine_config else "float16",
            attention_backend=engine_config.attention_backend if engine_config else "auto",
            max_batch_requests=engine_config.max_batch_requests if engine_config else None,
            max_batch_wait_ms=engine_config.max_batch_wait_ms if engine_config else None,
            coalesce_ms=engine_config.coalesce_ms if engine_config else None,
            coalesce_ratio=engine_config.coalesce_ratio if engine_config else None,
            idle_coalesce_ms=engine_config.idle_coalesce_ms if engine_config else None,
            max_queue_size=engine_config.max_concurrent_requests if engine_config else None,
            instrumentation=engine_config.instrumentation if engine_config else False,
            max_loras_per_model=engine_config.max_loras_per_model if engine_config else DEFAULT_MAX_LORAS,
            disk_cache_manager=self._disk_cache_manager,
            adaptive_batching=adaptive_params,
            oom_recovery=oom_recovery_config,
            registry_callbacks=self,
        )

    def _is_pinned(self, name: str) -> bool:
        """Return True if ``name`` is in the pinned set (case-insensitive)."""
        return name.strip().lower() in self._pinned_models

    def _pinned_disk_repo_ids(self) -> set[str]:
        """HF repo ids of pinned models, for disk-cache eviction protection.

        Matched at BASE-model granularity. Every materialized profile variant
        of a pinned model is protected: ordinary HF profiles name their source
        repo, while profiles backed by a derived serving artifact name the
        downloaded derived repo instead. This mirrors ``ModelLoader`` cache
        accounting and prevents an offline reload from losing a pinned derived
        snapshot while its source repo remains unnecessarily protected.

        The disk cache matches by exact ``hf_id`` (no case-folding, unlike the
        in-memory sie_id path), which is safe because the cache key also derives
        from the same effective source/derived repo id that ``ModelLoader``
        passes to ``ensure_space_before_download`` and ``touch``.
        """
        if not self._pinned_models:
            return set()
        pinned_bases = {_base_model_id(pinned_id) for pinned_id in self._pinned_models}
        repo_ids: set[str] = set()
        for sie_id, config in self._configs.items():
            if _base_model_id(sie_id) not in pinned_bases:
                continue
            serving_artifact = config.serving_artifact_declaration()
            if serving_artifact is not None:
                repo_ids.add(serving_artifact.repo_id)
            elif config.hf_id is not None:
                repo_ids.add(config.hf_id)
        return repo_ids

    async def _eager_load_pinned(self) -> None:
        """Eager-load every pinned model that has a config and is not yet resident.

        Idempotent and best-effort (``start_load_async`` skips loaded/loading and
        failed-in-cooldown models). Called whenever the pinned set or the config
        set changes, so a pin recorded before its config existed (default Helm
        workers receive configs at runtime via the sidecar) becomes resident once
        the config is known, and a pinned model unloaded by a config replacement
        is reloaded.
        """
        for pinned_id in sorted(self._pinned_models):
            name = self.resolve_model_id(pinned_id)
            if name is None:
                logger.debug("Pinned model '%s' has no local config yet; skipping eager-load", pinned_id)
                continue
            if self.is_loaded(name):
                continue
            try:
                await self.start_load_async(name, self._device)
            except Exception:
                logger.exception("Failed to start eager-load of pinned model '%s'", name)

    def _maybe_schedule_pinned_load(self, name: str) -> None:
        """Schedule a background pinned-load reconcile if ``name`` is pinned (sync callers).

        Used by the synchronous ``add_config`` to bridge into the async loader
        when a pinned model's config arrives at runtime, mirroring the
        ``start_load_async`` / ``_load_lora`` create-task pattern. Schedules the
        guarded ``_eager_load_pinned`` (so a load-validation error can't surface
        as an unretrieved task exception). A no-op when ``name`` is not pinned or
        when there is no running loop (e.g. sync tests / CLI), where the async
        reconcile paths cover it.
        """
        if not self._is_pinned(name):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._eager_load_pinned())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def set_pinned_models(self, raw_ids: Iterable[str]) -> frozenset[str]:
        """Replace the pinned set at runtime from the gateway's authoritative pool spec.

        ``raw_ids`` are gateway-canonical (bare ``sie_id`` or profile-qualified
        ``sie_id:profile``); they are normalized to lowercased canonical ids
        (profile variants preserved, ``:default`` folded to base). The new set
        fully REPLACES the current one (an empty set un-pins everything), so
        removing a model from the pool API actually un-pins it on the worker.

        On change: pinned models with a local config are eager-loaded in the
        background (non-blocking, best-effort) so the first request pays no cold
        start; un-pinned models are simply demoted to LRU/idle-evictable again
        (no forced unload). The frozenset is reassigned atomically, so every
        eviction path and the disk-cache provider see the new protection
        immediately. Idempotent: an unchanged set is a no-op.

        Returns the normalized pinned set now in effect.
        """
        new_pinned = _normalize_pinned(raw_ids)
        if new_pinned == self._pinned_models:
            return new_pinned

        newly_pinned = new_pinned - self._pinned_models
        # Reassign before loading so newly-pinned models are eviction-protected
        # the instant they are pinned, even before their weights are resident.
        self._pinned_models = new_pinned
        logger.info(
            "Pinned set updated: %d model(s) pinned (%d newly pinned)",
            len(new_pinned),
            len(newly_pinned),
        )
        await self._eager_load_pinned()
        return new_pinned

    def _load_configs_from_dir(self, models_dir: str) -> None:
        """Load all model configs from a directory (local or cloud)."""
        from sie_sdk.storage import is_cloud_path

        all_configs = load_model_configs(models_dir)
        if self._startup_left_out_ids is None:
            kept = {name for name in all_configs if self._startup_filter is None or name in self._startup_filter}
            self._startup_left_out_ids = frozenset(all_configs) - kept
            self._startup_left_out_models = frozenset(
                {name.partition(":")[0] for name in self._startup_left_out_ids}
                - {name.partition(":")[0] for name in kept}
            )
        prospective = {
            name: config
            for name, config in all_configs.items()
            if (self._model_filter is None or name in self._model_filter) and self.accepts_config_pool(config)
        }
        self._check_sync_config_replacement(prospective)

        # Apply model filter if specified
        if self._model_filter is not None:
            self._configs = {name: config for name, config in all_configs.items() if name in self._model_filter}
            logger.info(
                "Model filter applied: %d/%d models available",
                len(self._configs),
                len(all_configs),
            )
        else:
            self._configs = all_configs

        before_count = len(self._configs)
        self._configs = {name: config for name, config in self._configs.items() if self.accepts_config_pool(config)}
        filtered_count = before_count - len(self._configs)
        if filtered_count:
            logger.info(
                "Model config filter applied for SIE_POOL=%s: %d/%d models available",
                self._pool_name or "<unset>",
                len(self._configs),
                before_count,
            )

        # Pool isolation. With the post-filter set in hand,
        # reject mixed generation/non-generation pools loudly. The
        # check is best-effort when ``pool_name`` is None (tests).
        if self._pool_name is not None:
            self._validate_pool_isolation_of_loaded()

        # Legacy scalar ``lora_id`` exclusion fires regardless of pool_name —
        # it's a hard invariant, not a pool-fairness concern. Multi-LoRA
        # generation via ``adapter_options.loadtime.lora_paths`` is shipped
        # and is not affected by this check.
        for name, config in self._configs.items():
            validate_no_legacy_scalar_lora_id(name=name, config=config)
            validate_profile_upstreams(config)
            validate_model_routing(
                config, device=self.profile_execution_device(config.sie_id), engine_config=self._engine_config
            )

        self._config_version += 1

        # Track model directories for adapter loading (local only)
        # For cloud models, we use the cached config directory
        if not is_cloud_path(models_dir):
            self._populate_local_model_dirs(Path(models_dir))
        else:
            self._populate_cloud_model_dirs()

    def _populate_local_model_dirs(self, models_path: Path) -> None:
        """Populate model directories from a local models/ path.

        With flat YAML configs, all configs live directly in models_path.
        We set the model_dir to models_path itself for all models.
        """
        # With flat YAML structure, all model configs are in models_path directly
        for name in self._configs:
            self._model_dirs[name] = models_path

    def _populate_cloud_model_dirs(self) -> None:
        """Populate model directories from cached configs for cloud models.

        With flat YAML structure, cached configs are stored directly in the cache dir.
        All models share the same model_dir (the cache directory).
        """
        from sie_server.core.loader import _get_config_cache_dir

        cache_dir = _get_config_cache_dir()

        # With flat YAML structure, all model configs are in the cache dir directly
        for name in self._configs:
            self._model_dirs[name] = cache_dir

    def rescan_configs(self) -> list[str]:
        """Rescan models_dir for new model configs.

        Used for on-demand discovery when an unknown model is requested.

        Returns:
            List of newly discovered model names.
        """
        self._check_sync_config_mutation()
        if self._models_dir is None:
            return []

        old_names = set(self._configs.keys())
        self._load_configs_from_dir(self._models_dir)
        new_names = set(self._configs.keys()) - old_names

        # A rescan replaces the whole config map, so it can modify or delete
        # entries even when it discovers no new model names. Keep both the
        # loader and the bounded telemetry catalog on that authoritative map.
        self._loader.update_configs(self._configs)
        self._refresh_worker_metric_catalog()

        if new_names:
            logger.info("Discovered %d new models: %s", len(new_names), ", ".join(new_names))

        return list(new_names)

    @property
    def model_names(self) -> list[str]:
        """Return list of all known model names."""
        return list(self._configs.keys())

    @property
    def loaded_model_names(self) -> list[str]:
        """Return list of currently loaded model names."""
        return list(self._loaded.keys())

    @property
    def loading_model_names(self) -> list[str]:
        """Return model ids whose load is still in ``_loading``."""
        return list(self._loading)

    @property
    def loaded_model_memory_bytes(self) -> dict[str, int]:
        """Snapshot resident model memory for post-snapshot metric replay."""
        return {name: loaded.memory_bytes for name, loaded in self._loaded.items()}

    @property
    def preprocessor_registry(self) -> PreprocessorRegistry:
        """Return the preprocessor registry for parallel image preprocessing."""
        return self._preprocessor_registry

    @property
    def postprocessor_registry(self) -> PostprocessorRegistry:
        """Return the postprocessor registry for output transforms."""
        return self._postprocessor_registry

    @property
    def memory_manager(self) -> MemoryManager:
        """Return the memory manager for device memory tracking."""
        active_managers = [manager for manager in self._memory_managers.values() if manager.loaded_model_count > 0]
        if len(active_managers) == 1:
            return active_managers[0]
        return self._memory_manager

    @property
    def memory_managers(self) -> dict[str, MemoryManager]:
        """Return memory managers keyed by concrete device."""
        return dict(self._memory_managers)

    @property
    def engine_config(self) -> EngineConfig | None:
        """Return the engine config (or None if running without one).

        Read-only accessor used by API route handlers that need to thread
        config-derived values into per-request helpers (e.g. the
        ``Retry-After`` value on ``RESOURCE_EXHAUSTED`` 503s).
        """
        return self._engine_config

    @property
    def device(self) -> str:
        """Return the default device for model loading."""
        return self._device

    @property
    def devices(self) -> list[str]:
        """Return concrete devices available for whole-model placement."""
        return list(self._devices)

    def profile_execution_device(self, name: str) -> str | None:
        """Return a stable concrete identity device, or refuse movable placement.

        Hybrid proof currently supports one configured device. A loaded model
        outside that placement cannot borrow the configured device's proof.
        """
        if len(self._devices) != 1:
            return None
        device = self._devices[0]
        if self._resolve_load_device(self._device) != device:
            return None
        if _device_family(device) == "cuda" and (":" not in device or not device.partition(":")[2].isdigit()):
            return None
        loaded = self._loaded.get(name)
        if loaded is not None and loaded.device != device:
            return None
        return device

    def _memory_manager_for_device(self, device: str) -> MemoryManager:
        manager = self._memory_managers.get(device)
        if manager is None:
            manager = MemoryManager(device=device, config=self._memory_config)
            self._memory_managers[device] = manager
            self._device_order[device] = len(self._device_order)
        return manager

    def _memory_manager_for_model(self, name: str) -> MemoryManager:
        loaded = self._loaded.get(name)
        if loaded is None:
            return self._memory_manager
        return self._memory_manager_for_device(loaded.device)

    def _select_device_for_model(self, requested_family: str | None = None) -> str:
        candidates = [
            device
            for device in self._devices
            if (requested_family is None or _device_family(device) == requested_family)
            and device not in self._device_claims
        ]
        if not candidates:
            # Every eligible device is exclusively held by a multi-device model.
            # Falling back to the unfiltered list would place this model onto a
            # group member, which is the corruption the claim exists to prevent:
            # the group sized its cache against the whole card.
            held = sorted(self._device_claims)
            msg = (
                f"No device is available for placement. Every eligible device is exclusively "
                f"held by a multi-device model ({held}). Unload one of those models first."
            )
            raise DevicePlacementError(msg)

        def score(device: str) -> tuple[bool, int, int]:
            manager = self._memory_manager_for_device(device)
            try:
                under_pressure = manager.check_pressure()
            except Exception:
                logger.exception("Failed to check memory pressure for device %s; keeping it eligible", device)
                under_pressure = False
            return (under_pressure, manager.loaded_model_count, self._device_order[device])

        return min(candidates, key=score)

    def _resolve_load_device(self, requested_device: str) -> str:
        """Resolve a request/default device to one concrete load target."""
        if len(self._devices) == 1:
            only_device = self._devices[0]
            if (
                requested_device != only_device
                and _device_family(requested_device) == _device_family(only_device)
                and ":" in only_device
                and ":" not in requested_device
            ):
                return only_device
            return requested_device
        if requested_device in self._memory_managers and requested_device not in self._devices:
            return requested_device
        if requested_device in self._devices:
            return requested_device
        if ":" in requested_device:
            return requested_device
        requested_family = _device_family(requested_device)
        device_families = {_device_family(device) for device in self._devices}
        if requested_family in device_families:
            return self._select_device_for_model(requested_family)
        return requested_device

    def _device_index(self, device: str) -> int | None:
        """Return the concrete CUDA index of ``device``, or None if it has none."""
        _, _, suffix = device.partition(":")
        if not suffix.isdigit():
            return None
        return int(suffix)

    def _group_members(self, anchor_device: str, width: int) -> list[str] | None:
        """Return the device names a width-``width`` load anchored here would claim.

        None when the block runs off the end of this worker's device list, or
        when the anchor carries no concrete index (``cuda`` rather than
        ``cuda:0``), which is a single-device shape by construction.
        """
        anchor_index = self._device_index(anchor_device)
        if anchor_index is None:
            return [anchor_device] if width == 1 else None
        family = _device_family(anchor_device)
        try:
            indices = resolve_device_group(anchor_index, width)
        except ValueError:
            return None
        members = [f"{family}:{index}" for index in indices]
        if any(member not in self._devices for member in members):
            return None
        return members

    def _is_group_free(self, members: Iterable[str], *, for_model: str) -> bool:
        """True when every member is unclaimed and hosts no other model.

        A group member cannot be shared. The engine reserves the large majority
        of each card it is given, so a co-resident model would have almost no
        room, and the headroom it would compete for is what graph capture needs
        for the group to start at all.
        """
        for member in members:
            holder = self._device_claims.get(member)
            if holder is not None and holder != for_model:
                return False
            manager = self._memory_managers.get(member)
            if manager is None:
                return False
            residents = {
                loaded_name
                for loaded_name, loaded in self._loaded.items()
                if loaded.device == member and loaded_name != for_model and not serves_remotely(loaded.config)
            }
            if residents:
                return False
        return True

    def _group_candidates(self, width: int, requested_device: str) -> list[tuple[str, list[str]]]:
        """Every block of ``width`` devices on this worker, a named anchor first.

        Built from the device list rather than the single-device resolver,
        which refuses outright once every device is claimed: a resident group
        would then be impossible to displace.
        """
        anchors = list(self._devices)
        if requested_device in anchors:
            anchors.remove(requested_device)
            anchors.insert(0, requested_device)
        candidates: list[tuple[str, list[str]]] = []
        for anchor in anchors:
            members = self._group_members(anchor, width)
            if members is not None:
                candidates.append((anchor, members))
        return candidates

    def _group_blockers(self, members: Iterable[str], *, for_model: str) -> set[str] | None:
        """Models occupying ``members``, or None when no eviction can free the block.

        A member this worker does not account for is not a device the group can
        ever use, which is a different answer from a member something is merely
        sitting on.
        """
        blockers: set[str] = set()
        for member in members:
            if self._memory_managers.get(member) is None:
                return None
            holder = self._device_claims.get(member)
            if holder is not None and holder != for_model:
                blockers.add(holder)
            blockers.update(
                loaded_name
                for loaded_name, loaded in self._loaded.items()
                if loaded.device == member and loaded_name != for_model and not serves_remotely(loaded.config)
            )
        return blockers

    def _resolve_group_placement(self, name: str, width: int, requested_device: str) -> tuple[str, list[str]]:
        """Return the anchor device and the full group for a width-``width`` load.

        Prefers the placement the ordinary resolver chose, then walks the
        worker's device list for the first block that is entirely free.

        Raises:
            DevicePlacementError: When no block of that width is free. A
                multi-device load must say so rather than silently serve on
                fewer cards than it declared.
        """
        for anchor, members in self._group_candidates(width, requested_device):
            if self._is_group_free(members, for_model=name):
                return anchor, members
        msg = (
            f"Model '{name}' declares tensor_parallel_size={width} but no block of {width} "
            f"free device(s) is available on this worker (devices={self._devices}, "
            f"claims={sorted(self._device_claims)})"
        )
        raise DevicePlacementError(msg)

    async def _resolve_group_placement_evicting(
        self, name: str, width: int, requested_device: str
    ) -> tuple[str, list[str]]:
        """Return a group for ``name``, evicting unpinned residents when needed.

        This registry is lazy-load with LRU eviction, so an occupied block is
        not an unavailable one. Refusing to evict would let a single idle
        neighbour keep a declared width from ever loading again, and nothing
        would unload that neighbour afterwards: the failure would persist until
        an operator intervened.

        A block holding a pinned model is skipped rather than emptied, and the
        block needing the fewest evictions wins. Between blocks needing as many,
        the one whose most recently used resident was used longest ago wins, so
        device order never evicts a busy group while an idle one keeps its cards.

        Raises:
            DevicePlacementError: When no block of that width can be freed.
        """
        lock = self._get_load_lock()
        async with lock:
            candidates = self._group_candidates(width, requested_device)
            cheapest: tuple[tuple[int, float], str, list[str], set[str]] | None = None
            for anchor, members in candidates:
                blockers = self._group_blockers(members, for_model=name)
                if blockers is None:
                    continue
                if not blockers:
                    return anchor, members
                if any(self._is_pinned(blocker) for blocker in blockers):
                    continue
                cost = (len(blockers), max(self._last_used_at(blocker) for blocker in blockers))
                if cheapest is None or cost < cheapest[0]:
                    cheapest = (cost, anchor, members, blockers)

            if cheapest is None:
                msg = (
                    f"Model '{name}' declares tensor_parallel_size={width} but no block of {width} "
                    f"device(s) on this worker can be freed for it (devices={self._devices}, "
                    f"claims={sorted(self._device_claims)}, pinned={sorted(self._pinned_models)})"
                )
                raise DevicePlacementError(msg)

        _, anchor, members, blockers = cheapest
        for blocker in sorted(blockers):
            if blocker not in self._loaded:
                continue
            logger.info(
                "Group placement: evicting '%s' to free %s for '%s' (tensor_parallel_size=%d)",
                blocker,
                members,
                name,
                width,
            )
            await self._do_unload(blocker, reason="group_placement")

        async with lock:
            if not self._is_group_free(members, for_model=name):
                msg = (
                    f"Model '{name}' declares tensor_parallel_size={width} but {members} did not come "
                    f"free after evicting {sorted(blockers)}"
                )
                raise DevicePlacementError(msg)
        return anchor, members

    def _group_holder_to_evict(self, requested_device: str) -> str | None:
        """The unpinned multi-device model a single-device load should displace.

        A concrete request displaces the group holding that device. A family
        request displaces the least recently used group holding a device of
        that family. None when every candidate is pinned or already unloading.
        """
        family = _device_family(requested_device)
        holders: set[str] = set()
        for device, holder in self._device_claims.items():
            if requested_device in self._devices:
                if device != requested_device:
                    continue
            elif _device_family(device) != family:
                continue
            if holder in self._loaded and holder not in self._unloading and not self._is_pinned(holder):
                holders.add(holder)
        if not holders:
            return None
        return min(sorted(holders), key=self._last_used_at)

    def _last_used_at(self, name: str) -> float:
        """When ``name`` was last used on its memory manager's clock, 0.0 when untracked."""
        info = self._memory_manager_for_model(name).get_model_info(name)
        return info.last_used_at if info is not None else 0.0

    async def _resolve_single_device_evicting(self, name: str, requested_device: str) -> str:
        """Resolve one device for a single-device load, displacing a group if it must.

        Groups hold every card they claim, so once they hold every eligible
        device a single-device load has nowhere to go. Nothing else would ever
        unload such a group, so without this one wide model would keep every
        other model on the worker from loading.

        Raises:
            DevicePlacementError: When no device is free and no group can be displaced.
        """
        lock = self._get_load_lock()
        for _ in range(len(self._devices) + 1):
            async with lock:
                try:
                    load_device = self._resolve_load_device(requested_device)
                    self._reject_claimed_device(name, load_device)
                except DevicePlacementError:
                    holder = self._group_holder_to_evict(requested_device)
                    if holder is None:
                        raise
                    logger.info("Placement: evicting multi-device model '%s' to place '%s'", holder, name)
                else:
                    return load_device
            await self._do_unload(holder, reason="group_placement")
        msg = f"Model '{name}' found no device after displacing every eligible multi-device model"
        raise DevicePlacementError(msg)

    def _reject_claimed_device(self, name: str, device: str) -> None:
        """Refuse to place ``name`` on a device another model holds exclusively.

        Placement by family already skips claimed devices. A request that names
        a device outright bypasses that, and would otherwise put a second model
        onto a card a tensor-parallel group has already sized its cache
        against.

        Raises:
            DevicePlacementError: Naming the holder, so the conflict is actionable.
        """
        holder = self._device_claims.get(device)
        if holder is None or holder == name:
            return
        msg = (
            f"Cannot load '{name}' onto {device}: it is held exclusively by multi-device "
            f"model '{holder}'. Unload '{holder}' first, or let the registry choose a device."
        )
        raise DevicePlacementError(msg)

    def _claim_device_group(self, name: str, members: Iterable[str]) -> None:
        claimed = list(members)
        for member in claimed:
            self._device_claims[member] = name
        logger.info("Model '%s' claimed devices %s exclusively", name, claimed)

    def _reject_unservable_width(self, name: str, width: int) -> None:
        """Refuse a width this worker could never satisfy, whatever is free.

        Distinct from "no free block right now", which is a transient placement
        failure worth retrying. A worker with two devices can never serve a
        width of four, so saying so plainly beats waiting for a block that
        cannot exist.

        Raises:
            ModelConfigurationError: Naming the declared width and the visible
                devices.
        """
        if width <= len(self._devices):
            return
        msg = (
            f"Model '{name}' declares tensor_parallel_size={width} but this worker sees "
            f"{len(self._devices)} device(s) ({self._devices}). The declared width and the "
            "visible devices must agree."
        )
        raise ModelConfigurationError(msg)

    async def _reject_unservable_device(self, name: str, config: ModelConfig, width: int, device: str) -> None:
        """Refuse a model that no device it could be placed on can serve, before its download.

        Placement runs after the download and picks a group from this worker's
        devices, whatever ``device`` says. So a group is judged by one device of
        each family that has a block of its width. Nothing is claimed or evicted.

        Raises:
            ModelConfigurationError: When the adapter refuses all of them.
            _ConfigChangedDuringLoadError: When the refused config is no longer
                the current one, so that the refusal is not recorded for it.
        """
        devices = [device]
        if width > 1:
            families: dict[str, str] = {}
            for anchor, _ in self._group_candidates(width, device):
                families.setdefault(_device_family(anchor), anchor)
            devices = list(families.values()) or devices
        try:
            await asyncio.to_thread(reject_unservable_device, config, self._model_dirs.get(name, Path()), devices)
        except Exception as e:
            async with self._get_config_update_lock():
                if not _model_configs_semantically_equal(self._configs.get(name), config):
                    msg = f"Model '{name}' config changed while its device was being checked; retry"
                    raise _ConfigChangedDuringLoadError(msg) from e
            raise

    def _claimed_members(self, name: str) -> list[str]:
        """Devices this model holds exclusively, anchor first, or empty."""
        members = [device for device, holder in self._device_claims.items() if holder == name]
        return sorted(members, key=lambda device: self._device_order.get(device, 0))

    def _register_across_group(self, name: str, loaded: LoadedModel) -> None:
        """Account for a load on every device it actually occupies.

        A width-N load reserves memory on N cards. Registering only the anchor
        leaves the other members looking free, so a later placement sizes itself
        against memory this model already holds, and the eviction that would
        have prevented the collision never fires.

        The adapter reports a group-wide estimate, which is divided across
        members. SGLang's explicit-fraction budget is per device, so its adapter
        multiplies by the group width before reporting it.

        SGLang reports its reservation across the full group because its child
        processes own the allocations. Device pressure still comes from actual
        free memory. Registration also feeds placement scoring, the eviction
        order and the group-free check.
        """
        members = self._claimed_members(name) or [loaded.device]
        share = loaded.memory_bytes // len(members) if loaded.memory_bytes else 0
        for device in members:
            self._memory_manager_for_device(device).register_model(name, estimated_bytes=share)

    def _unregister_across_group(self, name: str, anchor_device: str) -> None:
        """Drop this model from every device manager that was accounting for it."""
        for device in self._claimed_members(name) or [anchor_device]:
            self._memory_manager_for_device(device).unregister_model(name)

    def _release_device_claims(self, name: str) -> None:
        released = [device for device, holder in self._device_claims.items() if holder == name]
        for device in released:
            del self._device_claims[device]
        if released:
            logger.info("Model '%s' released devices %s", name, released)

    def has_model(self, name: str) -> bool:
        """Check if a model config exists in the registry."""
        return name in self._configs

    def is_loaded(self, name: str) -> bool:
        """Check if a model is currently loaded."""
        return name in self._loaded

    def is_loading(self, name: str) -> bool:
        """Check if a model is currently being loaded."""
        return name in self._loading

    def is_unloading(self, name: str) -> bool:
        """Check if a model is currently being unloaded."""
        return name in self._unloading

    def is_failed(self, name: str) -> bool:
        """Check whether a model has a recorded load failure still in cooldown.

        A model is considered "failed" only while its recorded
        :class:`LoadFailure` is within the cooldown window for its error
        class. Once the cooldown elapses (transient classes only) the
        failure is treated as expired and ``is_failed`` returns False so
        the next request can trigger a fresh attempt.

        Permanent failure classes (``GATED``, ``NOT_FOUND``,
        ``DEPENDENCY``, ``CONFIG``), and transient failures that exhausted
        their attempt budget, have ``cooldown_s=None`` and stay sticky until
        :meth:`clear_failure` is invoked (e.g. by a config change).
        """
        failure = self._failed.get(name)
        if failure is None:
            return False
        return failure.in_cooldown(time.monotonic())

    def get_failure(self, name: str) -> LoadFailure | None:
        """Return the recorded :class:`LoadFailure` for ``name`` if any.

        Returns ``None`` when no failure has been recorded; the failure
        record is returned regardless of cooldown so that ``GET /v1/models``
        can include diagnostic detail even after the cooldown has elapsed.
        """
        return self._failed.get(name)

    def clear_failure(self, name: str) -> bool:
        """Drop any recorded failure for ``name``.

        Returns True if a record existed and was removed. Called on every
        successful load and on every config change for the model (a config
        change is operator intent that may have fixed the underlying issue).
        An expired cooldown keeps the record, because its attempt count
        drives the next cooldown.
        """
        return self._failed.pop(name, None) is not None

    def _clear_config_failures(self, name: str) -> None:
        """Forget every failure recorded against ``name``'s previous config."""
        self._engine_exits.pop(name, None)
        self.clear_failure(name)

    def _bind_lifecycle_loop(self) -> asyncio.AbstractEventLoop:
        """Bind every asynchronous registry lifecycle operation to one loop."""
        loop = asyncio.get_running_loop()
        with self._lifecycle_state_lock:
            if self._sync_lifecycle_depth > 0:
                msg = "a synchronous model lifecycle operation is already in progress"
                raise RuntimeError(msg)
            if self._lifecycle_loop is None:
                self._lifecycle_loop = loop
            elif self._lifecycle_loop is not loop:
                msg = "model lifecycle is bound to a different event loop"
                raise RuntimeError(msg)
        return loop

    @staticmethod
    def _reject_sync_on_running_loop(operation: str) -> None:
        """Fail before taking a thread lock that a foreign bridge may hold."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        msg = f"synchronous {operation} is unsafe inside a running event loop; await {operation}_async()"
        raise RuntimeError(msg)

    def _begin_sync_lifecycle(self, operation: str) -> asyncio.AbstractEventLoop | None:
        """Select the owner-loop bridge or enter the serialized sync-only path."""
        self._reject_sync_on_running_loop(operation)

        with self._lifecycle_state_lock:
            owner = self._lifecycle_loop
            if owner is None:
                self._sync_lifecycle_depth += 1
                return None

        if owner.is_closed() or not owner.is_running():
            msg = f"cannot run synchronous {operation}: the registry lifecycle event loop is not running"
            raise RuntimeError(msg)
        return owner

    def _end_sync_lifecycle(self) -> None:
        with self._lifecycle_state_lock:
            if self._sync_lifecycle_depth <= 0:
                msg = "synchronous model lifecycle depth underflow"
                raise RuntimeError(msg)
            self._sync_lifecycle_depth -= 1

    @staticmethod
    def _run_on_lifecycle_loop(
        loop: asyncio.AbstractEventLoop,
        coroutine: Coroutine[Any, Any, Any],
    ) -> Any:
        """Submit one synchronous caller to the registry's owning event loop."""
        try:
            future = asyncio.run_coroutine_threadsafe(coroutine, loop)
        except BaseException:
            coroutine.close()
            raise
        return future.result()

    def _get_load_lock(self) -> asyncio.Lock:
        """Get or create the load lock on the registry lifecycle loop."""
        self._bind_lifecycle_loop()
        if self._load_lock is None:
            self._load_lock = asyncio.Lock()
        return self._load_lock

    def _get_model_load_lock(self, name: str) -> asyncio.Lock:
        """Per-model load serialization, created on the registry lifecycle loop."""
        self._bind_lifecycle_loop()
        lock = self._model_load_locks.get(name)
        if lock is None:
            lock = self._model_load_locks[name] = asyncio.Lock()
        return lock

    def _get_load_admission_lock(self) -> asyncio.Lock:
        """Serialize placement, eviction, load and registration across models."""
        self._bind_lifecycle_loop()
        if self._load_admission_lock is None:
            self._load_admission_lock = asyncio.Lock()
        return self._load_admission_lock

    def _get_config_update_lock(self) -> asyncio.Lock:
        """Serialize async config mutations across IPC/hot-reload entrypoints."""
        self._bind_lifecycle_loop()
        if self._config_update_lock is None:
            self._config_update_lock = asyncio.Lock()
        return self._config_update_lock

    @contextlib.asynccontextmanager
    async def execution_lease(self) -> AsyncIterator[None]:
        """Pin configuration through an IPC execution, allowing concurrent readers.

        Writers have priority once queued. Loading/eviction may proceed under
        a lease, but the selected configuration cannot change until it ends.
        """
        self._bind_lifecycle_loop()
        async with self._execution_condition:
            await self._execution_condition.wait_for(
                lambda: not self._execution_writer and self._execution_writers_waiting == 0
            )
            self._execution_readers += 1
        try:
            yield
        finally:
            async with self._execution_condition:
                self._execution_readers -= 1
                self._execution_condition.notify_all()

    @contextlib.asynccontextmanager
    async def _config_mutation_lease(self) -> AsyncIterator[None]:
        """Wait within the drain budget before changing pinned configuration."""
        self._bind_lifecycle_loop()
        async with self._execution_condition:
            self._execution_writers_waiting += 1
            try:
                try:
                    async with asyncio.timeout(self._drain_timeout_s):
                        await self._execution_condition.wait_for(
                            lambda: not self._execution_writer and self._execution_readers == 0
                        )
                except TimeoutError:
                    raise TimeoutError("configuration is in use; retry the asynchronous config update") from None
                self._execution_writer = True
            finally:
                self._execution_writers_waiting -= 1
                self._execution_condition.notify_all()
        try:
            yield
        finally:
            async with self._execution_condition:
                self._execution_writer = False
                self._execution_condition.notify_all()

    def _check_sync_config_mutation(self) -> None:
        """A synchronous writer cannot wait for an in-flight async execution."""
        if self._lifecycle_loop is not None and self._lifecycle_loop.is_running():
            try:
                current_loop = asyncio.get_running_loop()
            except RuntimeError:
                current_loop = None
            if current_loop is not self._lifecycle_loop:
                raise RuntimeError("configuration belongs to the lifecycle loop; await an asynchronous config update")
        if self._execution_readers or self._execution_writer or self._execution_writers_waiting:
            raise RuntimeError("configuration is in use; await an asynchronous config update")

    def _check_sync_config_replacement(self, prospective: Mapping[str, ModelConfig]) -> None:
        """A synchronous writer cannot drain an adapter bound to the old config."""
        for model_id in self._loaded.keys() | self._loading | self._unloading:
            candidate = prospective.get(model_id)
            if candidate is None or not _model_configs_semantically_equal(self._configs.get(model_id), candidate):
                raise RuntimeError("resident model configuration would change; await an asynchronous config update")

    def _check_model_loadable(self, name: str) -> tuple[ModelConfig, Path]:
        """Check if a model can be loaded (exists in registry).

        This method performs config discovery synchronously:
        rescans models_dir if model not found.

        Call this BEFORE starting any background loading to surface errors early.

        Args:
            name: Model name.

        Returns:
            Tuple of (config, model_dir) for use in loading.

        Raises:
            KeyError: If model not found after rescan.
        """
        # On-demand config discovery
        if name not in self._configs:
            logger.info("Model '%s' not in registry, rescanning models_dir", name)
            self.rescan_configs()
            if name not in self._configs:
                msg = _ERR_MODEL_NOT_FOUND.format(name=name)
                raise KeyError(msg)

        config = self._configs[name]
        model_dir = self._model_dirs.get(name, Path())

        return config, model_dir

    def get_config(self, name: str) -> ModelConfig:
        """Get the config for a model.

        Args:
            name: Model name.

        Returns:
            The model's configuration.

        Raises:
            KeyError: If model not found.
        """
        if name not in self._configs:
            msg = _ERR_MODEL_NOT_FOUND.format(name=name)
            raise KeyError(msg)
        return self._configs[name]

    def resolve_model_id(self, raw_id: str) -> str | None:
        """Resolve a raw model id to a known config's ``sie_id``.

        Accepts profile-qualified (``sie_id:profile``) and differently-cased ids,
        which the pinned set may carry per the deployment design. Non-default
        profiles are first-class config entries keyed by the full ``base:profile``
        id (``loader._expand_profile_variants``), so this matches the FULL
        canonical id case-insensitively and returns that variant's original-case
        ``sie_id`` (not the base). ``:default`` folds to the base. Returns
        ``None`` when no config matches.
        """
        canonical = _canonical_pinned_id(raw_id)
        if not canonical:
            return None
        for sie_id in self._configs:
            if sie_id.strip().lower() == canonical:
                return sie_id
        return None

    def get(self, name: str) -> ModelAdapter:
        """Get a loaded model's adapter.

        Args:
            name: Model name.

        Returns:
            The model's adapter (must be loaded first).

        Raises:
            KeyError: If model not found or not loaded.
        """
        if name not in self._configs:
            msg = _ERR_MODEL_NOT_FOUND.format(name=name)
            raise KeyError(msg)
        if name not in self._loaded:
            msg = _ERR_MODEL_NOT_LOADED.format(name=name)
            raise KeyError(msg)

        # ``get`` is a pure read: it does not update LRU. Request hot paths call
        # ``touch_lru`` explicitly after obtaining the adapter (see #1541).
        return self._loaded[name].adapter

    def touch_lru(self, name: str) -> None:
        """Mark a loaded model as recently used for LRU eviction.

        :meth:`get` is a pure read and does not update LRU; request hot paths
        call this explicitly after obtaining the adapter so the model is
        protected from eviction. No-op for a model that is not loaded.
        """
        if name in self._loaded:
            self._memory_manager_for_model(name).touch(name)

    def load(self, name: str, device: str) -> ModelAdapter:
        """Load a model onto a device.

        Before the registry belongs to an async server loop, this legacy
        entrypoint uses a serialized synchronous lifecycle. Once the server
        loop is bound, callers from other threads submit to ``load_async`` on
        that loop; callers already on an event loop must await ``load_async``.

        Args:
            name: Model name.
            device: Device string (e.g., "cuda:0", "cpu").

        Returns:
            The loaded adapter.

        Raises:
            KeyError: If model not found.
            ValueError: If model already loaded.
            ImportError: If adapter cannot be loaded.
            RuntimeError: If OOM persists after eviction.
        """
        self._reject_sync_on_running_loop("load")
        with self._sync_lifecycle_lock:
            owner = self._begin_sync_lifecycle("load")
            if owner is not None:
                return self._run_on_lifecycle_loop(owner, self.load_async(name, device))
            try:
                return self._load_sync(name, device)
            finally:
                self._end_sync_lifecycle()

    def _load_sync(self, name: str, device: str) -> ModelAdapter:
        """Synchronous-only load implementation under ``_sync_lifecycle_lock``."""
        device = _normalize_device(device)
        # Pre-load validation: config existence + dependency checking
        config, model_dir = self._check_model_loadable(name)

        if name in self._loaded:
            msg = _ERR_MODEL_ALREADY_LOADED.format(name=name)
            raise ValueError(msg)

        width = declared_tensor_parallel_size(config)
        self._reject_unservable_width(name, width)
        if width > 1:
            load_device, group_members = self._resolve_group_placement(name, width, device)
            self._claim_device_group(name, group_members)
        else:
            load_device = self._resolve_load_device(device)
            self._reject_claimed_device(name, load_device)
        memory_manager = self._memory_manager_for_device(load_device)
        load_start = time.monotonic()
        load_outcome = "error"
        load_stage = "total"
        try:
            # Ensure model weights are cached (download from HF / cluster cache
            # if needed). Kept as a distinct phase from instantiate so the
            # post-download timeout in ``ModelLoader`` does not cover the
            # potentially long download — slow networks remain supported via
            # ``HF_HUB_DOWNLOAD_TIMEOUT`` stall detection only.
            reject_unservable_device(config, model_dir, [load_device])
            self._loader.ensure_weights_cached(config)

            # Instantiate the adapter on the resolved concrete device.
            adapter = self._loader.instantiate_adapter(name, config, model_dir, load_device)

            required_load_bytes = _adapter_load_required_bytes(adapter, memory_manager)
            while memory_manager.should_evict_for_load(required_load_bytes):
                lru_model = memory_manager.get_lru_model(exclude=self._pinned_models)
                if lru_model is None:
                    break

                stats = memory_manager.get_stats()
                logger.info(
                    "Pre-load eviction: %s %.2f GB free, %.2f GB required, %.1f%% used "
                    "(threshold %.1f%%); evicting '%s' before loading '%s'",
                    load_device,
                    stats.available_gb,
                    (required_load_bytes or 0) / (1024**3),
                    stats.usage_ratio * 100,
                    memory_manager.pressure_threshold_pct,
                    lru_model,
                    name,
                )
                self._unload_sync(lru_model, reason="preload_pressure")

            while True:
                attempt_free_bytes = memory_manager.get_stats().available_bytes
                final: RuntimeError | None = None
                try:
                    loaded = self._loader.load_and_register(name, load_device, adapter, config)
                    break
                except RuntimeError as exc:
                    if not self._is_oom_error(exc):
                        raise
                    if memory_manager.get_lru_model(exclude=self._pinned_models) is None:
                        logger.error("OOM loading '%s' but no non-pinned models to evict", name)
                        final = exc
                    oom_message = str(exc)
                if final is not None:
                    _raise_after_release(final, lambda: self._release_failed_load_sync(adapter, name))
                # The failed attempt's traceback holds what it allocated,
                # so it is released only once the except clause has ended.
                if not self._release_failed_load_sync(adapter, name):
                    msg = _ERR_OOM_RELEASE_FAILED.format(oom=oom_message)
                    raise RuntimeError(msg)
                evicted = False
                while not evicted or memory_manager.get_stats().available_bytes < 2 * attempt_free_bytes:
                    lru_model = memory_manager.get_lru_model(exclude=self._pinned_models)
                    if lru_model is None:
                        break
                    logger.warning(
                        "OOM loading '%s': %.2f GB free, retrying with %.2f GB free; evicting '%s'",
                        name,
                        memory_manager.get_stats().available_gb,
                        2 * attempt_free_bytes / (1024**3),
                        lru_model,
                    )
                    self._unload_sync(lru_model, reason="load_oom")
                    evicted = True
                adapter = self._loader.instantiate_adapter(name, config, model_dir, load_device)

            # Track loaded state and register it for LRU accounting.
            self._loaded[name] = loaded
            self._register_across_group(name, loaded)

            self.clear_failure(name)
            load_outcome = "success"
            return loaded.adapter
        except ModelLoadTimeoutError as exc:
            load_outcome = "timeout"
            load_stage = exc.stage
            raise
        finally:
            # A claim outlives only a load that succeeded. Anything else hands
            # the devices back, or a failed multi-device attempt would strand
            # every card it reserved for the life of the process.
            if load_outcome != "success":
                self._release_device_claims(name)
            worker_telemetry().model_load_completed(
                model=name,
                duration_s=time.monotonic() - load_start,
                outcome=load_outcome,
                stage=load_stage,
            )

    async def load_async(self, name: str, device: str) -> ModelAdapter:
        """Load a model onto a device (async, concurrency-safe).

        This method:
        - Serializes loads of one model with a per-model lock, and the placement,
          eviction, load and registration of every model with the admission lock;
          the registry load lock is held only for state transitions and eviction
          decisions, so batched traffic for loaded models keeps flowing
        - Waits for an in-flight unload of the same model instead of failing
        - Proactively evicts LRU models if memory pressure or load headroom requires it
        - Runs the blocking load in a thread pool to avoid blocking the event loop
        - After an OOM, releases the failed attempt and evicts LRU models until
          twice the memory that attempt had is free, retrying while any unpinned
          model is left to evict; a model another eviction removed during the
          attempt counts as evicted
        - On-demand config discovery: rescans models_dir if model not found
        - Dependency checking: verifies model deps match installed packages

        Args:
            name: Model name.
            device: Device string (e.g., "cuda:0", "cpu").

        Returns:
            The loaded adapter.

        Raises:
            KeyError: If model not found after rescan.
            RuntimeError: If OOM persists with no unpinned model left to evict.
        """
        device = _normalize_device(device)
        # Pre-load validation: config discovery
        # Done before acquiring lock to surface errors early
        self._check_model_loadable(name)

        lock = self._get_load_lock()
        async with self._get_model_load_lock(name):
            while True:
                # A config mutation unloads and swaps as one step; reading the
                # config in between would load from the one being replaced.
                async with self._get_config_update_lock(), lock:
                    pending_unload = self._unload_done.get(name)
                    if pending_unload is None:
                        # Double-check after acquiring lock (another request may have loaded it)
                        if name in self._loaded:
                            self._memory_manager_for_model(name).touch(name)
                            return self._loaded[name].adapter

                        # Check if model is being unloaded - caller should retry
                        if name in self._unloading:
                            msg = f"Model '{name}' is currently being unloaded"
                            raise RuntimeError(msg)

                        config = self._configs[name]

                        # Mark as loading before starting (visible to WebSocket status)
                        self._loading.add(name)
                        break
                await pending_unload.wait()

            load_start = time.monotonic()
            load_outcome = "error"
            load_stage = "total"

            try:
                if serves_remotely(config):
                    # No weights and no device memory: no placement, admission or
                    # eviction, and never registered with a memory manager.
                    metadata_device = device if device in self._devices else self._devices[0]
                    loaded = await self._loader.load_remote_async(
                        name, config, self._model_dirs.get(name, Path()), metadata_device
                    )
                    async with self._get_config_update_lock(), lock:
                        if not _model_configs_semantically_equal(self._configs.get(name), config):
                            with gc_heap.releasing():
                                loaded.adapter.unload()
                            self._loader.unregister(name, loaded.device)
                            msg = f"Model '{name}' config changed while it was loading; retry"
                            raise _ConfigChangedDuringLoadError(msg)
                        self._loaded[name] = loaded
                    load_outcome = "success"
                    return loaded.adapter

                # The download holds neither lock. It is intentionally unbounded
                # by the post-download timeout in ``ModelLoader`` — slow user
                # networks are supported via ``HF_HUB_DOWNLOAD_TIMEOUT`` stall
                # detection inside ``huggingface_hub`` only — and the registry
                # lock must stay free for every other model's load, unload and
                # eviction meanwhile. The per-model lock keeps two loads of the
                # same model from fetching twice.
                width = declared_tensor_parallel_size(config)
                self._reject_unservable_width(name, width)
                await self._reject_unservable_device(name, config, width, device)
                await self._loader.ensure_weights_cached_async(name, config)

                async with self._get_load_admission_lock():
                    # Memory decisions below must see what in-flight unloads
                    # release, or this load would evict another model instead.
                    await self._wait_for_unloads()
                    async with lock:
                        if name in self._loaded:
                            self._memory_manager_for_model(name).touch(name)
                            load_outcome = "success"
                            return self._loaded[name].adapter
                        if name in self._unloading:
                            msg = f"Model '{name}' is currently being unloaded"
                            raise RuntimeError(msg)
                        # Config mutation does not wait for the download, so the
                        # config this load started from may have been removed or
                        # replaced while the weights were fetched. Never register
                        # an adapter built from a config the registry no longer
                        # serves; a changed one is retried by the caller.
                        current_config = self._configs.get(name)
                        if current_config is None:
                            msg = f"Model '{name}' config was removed while its weights were being fetched"
                            raise _ConfigChangedDuringLoadError(msg)
                        if not _model_configs_semantically_equal(current_config, config):
                            msg = f"Model '{name}' config changed while its weights were being fetched; retry"
                            raise _ConfigChangedDuringLoadError(msg)
                        model_dir = self._model_dirs.get(name, Path())

                    if width > 1:
                        # Refuse a profile the adapter would reject before evicting
                        # or claiming anything for it.
                        await asyncio.to_thread(validate_loadtime_options, config, model_dir)
                        load_device, group_members = await self._resolve_group_placement_evicting(name, width, device)
                        self._claim_device_group(name, group_members)
                    else:
                        load_device = await self._resolve_single_device_evicting(name, device)
                    memory_manager = self._memory_manager_for_device(load_device)

                    # Instantiate adapter (in thread pool, post-download timeout applies)
                    adapter = await self._loader.instantiate_adapter_async(name, config, model_dir, load_device)

                    required_load_bytes = _adapter_load_required_bytes(adapter, memory_manager)

                    # Pre-load eviction: evict LRU non-pinned models until current pressure
                    # and any adapter-provided load headroom requirement are satisfied.
                    while True:
                        await self._wait_for_unloads()
                        async with lock:
                            if not memory_manager.should_evict_for_load(required_load_bytes):
                                break
                            lru_model = memory_manager.get_lru_model(exclude=self._pinned_models)
                            if lru_model is None:
                                break  # No non-pinned models to evict, proceed with load attempt

                            if lru_model not in self._loaded:
                                # Belt-and-braces: a MemoryManager entry with no matching
                                # ``_loaded`` model is a ghost (see #1600). ``_do_unload``
                                # would no-op on it, so drop the stale accounting entry and
                                # re-evaluate rather than spin. The ``_do_unload`` finally
                                # normally prevents ghosts; this guards any other source.
                                logger.warning(
                                    "Evictor found ghost '%s' (in memory manager, not loaded); dropping stale entry",
                                    lru_model,
                                )
                                memory_manager.unregister_model(lru_model)
                                continue

                            stats = memory_manager.get_stats()
                            logger.info(
                                "Pre-load eviction: %s %.2f GB free, %.2f GB required, %.1f%% used "
                                "(threshold %.1f%%); evicting '%s' before loading '%s'",
                                load_device,
                                stats.available_gb,
                                (required_load_bytes or 0) / (1024**3),
                                stats.usage_ratio * 100,
                                memory_manager.pressure_threshold_pct,
                                lru_model,
                                name,
                            )
                        await self._do_unload(lru_model, reason="preload_pressure")

                    while True:
                        await self._wait_for_unloads()
                        attempt_free_bytes = memory_manager.get_stats().available_bytes
                        attempt_residents = frozenset(memory_manager.loaded_models)
                        final: RuntimeError | None = None
                        try:
                            loaded = await self._loader.load_and_register_async(name, load_device, adapter, config)
                            break
                        except RuntimeError as e:
                            if not self._is_oom_error(e):
                                raise
                            async with lock:
                                lru_model = memory_manager.get_lru_model(exclude=self._pinned_models)
                                resident_left = bool(attempt_residents.difference(memory_manager.loaded_models))
                            if lru_model is None and not resident_left:
                                logger.error("OOM loading '%s' but no non-pinned models to evict", name)
                                final = e
                            oom_message = str(e)
                        if final is not None:
                            # Outside the except clause, with the error's frames cleared, the
                            # release's collection reclaims what the failed attempt allocated.
                            traceback.clear_frames(final.__traceback__)
                            await self._release_failed_load(adapter, name)
                            raise final
                        # The failed attempt's traceback holds what it allocated,
                        # so it is released only once the except clause has ended.
                        if not await self._release_failed_load(adapter, name):
                            msg = _ERR_OOM_RELEASE_FAILED.format(oom=oom_message)
                            raise RuntimeError(msg)
                        if not await self._evict_for_load_retry(
                            name, memory_manager, 2 * attempt_free_bytes, attempt_residents
                        ):
                            msg = _ERR_OOM_ONLY_RELEASING.format(oom=oom_message)
                            raise RuntimeError(msg)
                        adapter = await self._loader.instantiate_adapter_async(name, config, model_dir, load_device)

                    async with lock:
                        # Track loaded state
                        self._loaded[name] = loaded

                        # Register with memory manager for LRU tracking
                        self._register_across_group(name, loaded)

                    load_duration = time.monotonic() - load_start
                    if load_duration > 300:
                        logger.warning("Model '%s' loaded, but took %.0fs (>300s)", name, load_duration)

                    load_outcome = "success"
                    return loaded.adapter
            except ModelLoadTimeoutError as exc:
                load_outcome = "timeout"
                load_stage = exc.stage
                raise
            finally:
                # A claim outlives only a load that succeeded. Anything else
                # hands the devices back, or a failed multi-device attempt
                # would strand every card it reserved.
                if load_outcome != "success":
                    self._release_device_claims(name)
                else:
                    self.clear_failure(name)
                worker_telemetry().model_load_completed(
                    model=name,
                    duration_s=time.monotonic() - load_start,
                    outcome=load_outcome,
                    stage=load_stage,
                )
                # Always clear loading state when done (success or failure)
                self._loading.discard(name)

    def _release_failed_load_sync(self, adapter: ModelAdapter, name: str) -> bool:
        """Free the device memory a load that raised had already allocated; False if that raised."""
        try:
            _collect_then_unload(adapter)
        except Exception:
            logger.exception("Releasing the failed load of '%s' raised", name)
            return False
        return True

    async def _release_failed_load(self, adapter: ModelAdapter, name: str) -> bool:
        """Free the device memory a load that raised had already allocated; False if that raised."""
        teardown = functools.partial(_collect_then_unload, adapter)
        try:
            try:
                # The task step that threw the load's exception into this
                # coroutine holds it until the coroutine next suspends.
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                with contextlib.suppress(Exception):
                    await self._run_adapter_unload(adapter, name, teardown=teardown)
                raise
            await self._run_adapter_unload(adapter, name, teardown=teardown)
        except Exception:
            logger.exception("Releasing the failed load of '%s' raised", name)
            return False
        return True

    async def _evict_for_load_retry(
        self,
        name: str,
        memory_manager: MemoryManager,
        target_free_bytes: int,
        attempt_residents: frozenset[str],
    ) -> bool:
        """Evict LRU non-pinned models until ``target_free_bytes`` are free; False if none left the device.

        A model of ``attempt_residents``, the residents when the failed attempt
        began, that is no longer resident counts as evicted, whoever evicted
        it. Memory an eviction already in flight freed is then used instead of
        evicting another model, and the retry is not refused when that
        eviction took the last unpinned model.

        A model whose optional-memory release is still running is skipped, as
        the memory monitor skips it: its unload would join the inference
        thread that release holds. When only such models are left, their
        releases are awaited once, up to the release bound.
        """
        lock = self._get_load_lock()
        awaited_releases = False
        while True:
            await self._wait_for_unloads()
            async with lock:
                stats = memory_manager.get_stats()
                evicted = bool(attempt_residents.difference(memory_manager.loaded_models))
                if evicted and stats.available_bytes >= target_free_bytes:
                    return True
                lru_model = memory_manager.get_lru_model(
                    exclude=self._pinned_models | self._optional_release_inflight()
                )
                if lru_model is None:
                    resident = set(memory_manager.loaded_models)
                    releasing = [
                        task
                        for model, task in self._optional_release_tasks.items()
                        if not task.done() and model in resident and model.lower() not in self._pinned_models
                    ]
                    if awaited_releases or not releasing:
                        return evicted
                elif lru_model not in self._loaded:
                    logger.warning(
                        "Evictor found ghost '%s' (in memory manager, not loaded); dropping stale entry",
                        lru_model,
                    )
                    memory_manager.unregister_model(lru_model)
                    continue
                else:
                    logger.warning(
                        "OOM loading '%s': %.2f GB free, retrying with %.2f GB free; evicting '%s'",
                        name,
                        stats.available_gb,
                        target_free_bytes / (1024**3),
                        lru_model,
                    )
            if lru_model is None:
                awaited_releases = True
                await asyncio.wait(releasing, timeout=_OPTIONAL_MEMORY_RELEASE_TIMEOUT_S)
                continue
            await self._do_unload(lru_model, reason="load_oom")

    async def start_load_async(self, name: str, device: str) -> bool:
        """Start loading a model in the background (non-blocking).

        This method triggers model loading in a background task and returns
        immediately. Use is_loading() to check if load is in progress.

        Pre-load validation (config existence) is performed
        synchronously before starting the background task, so errors like
        KeyError are raised immediately.

        Args:
            name: Model name.
            device: Device string (e.g., "cuda:0", "cpu").

        Returns:
            True if load was started, False if model is already loaded or loading.

        Raises:
            KeyError: If model not found.
        """
        self._bind_lifecycle_loop()

        # Already loaded - no action needed. A model that is unloading is
        # reloaded once the unload completes; ``load_async`` waits for it.
        if name in self._loaded and name not in self._unloading:
            return False

        # Already loading - no action needed
        if name in self._loading:
            return False

        # Recorded failure still in cooldown — don't start another doomed
        # background load. The API surface (``ensure_loaded``) checks
        # ``is_failed`` and returns ``MODEL_LOAD_FAILED`` instead of
        # ``MODEL_LOADING``, so the SDK won't keep retrying.
        if self.is_failed(name):
            return False

        # Check model exists and dependencies are compatible BEFORE starting background task.
        # This surfaces errors synchronously so the API can return 404/409 immediately.
        self._check_model_loadable(name)

        # Mark as loading before creating task to avoid race conditions
        self._loading.add(name)

        # Start background load task
        task = asyncio.create_task(
            self._load_model_background(name, device),
            name=f"model-load-{name}",
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return True

    async def _load_model_background(self, name: str, device: str) -> None:
        """Load a model in the background (called via asyncio.create_task).

        This method wraps load_async() and handles logging. The loading state
        is managed here with a finally block to ensure cleanup even if load_async
        returns early (e.g., model already loaded by another task).

        On success any previously-recorded :class:`LoadFailure` for ``name``
        is cleared. On failure the exception is classified via
        :func:`classify_load_error` and recorded into ``self._failed`` so
        the API surface can return ``MODEL_LOAD_FAILED`` and the SDK stops
        hammering the loader.

        Args:
            name: Model name.
            device: Device string (e.g., "cuda:0", "cpu").
        """
        try:
            if await self._load_recording_failure(name, device):
                logger.info("Background model load completed: %s", name)
        finally:
            # Always remove from _loading when background task completes.
            # This handles the case where load_async returned early (model already
            # loaded by another task) without entering its own finally block.
            # For normal loads, load_async already discarded, so this is a no-op.
            self._loading.discard(name)

    async def load_now(self, name: str, device: str) -> bool:
        """Load a model and wait for it, recording a failure as a background load does.

        A request can wait for a model whose load is quick, such as a remote
        profile, instead of being asked to retry. A recorded failure still in
        cooldown is not retried.

        Returns:
            Whether the model is loaded.
        """
        if name in self._loaded and name not in self._unloading:
            return True
        if name in self._loading or self.is_failed(name):
            return False
        # Claim before the first await, as background loads do, so callers
        # waiting for a config update cannot queue duplicate inline loads.
        self._loading.add(name)
        try:
            return await self._load_recording_failure(name, device)
        finally:
            self._loading.discard(name)

    async def _load_recording_failure(self, name: str, device: str) -> bool:
        """Run ``load_async``, clearing a recorded failure on success and recording one on failure."""
        try:
            await self.load_async(name, device)
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            # Operator-initiated shutdown / task cancellation must NOT
            # be recorded as a load failure — that would leave the
            # model permanently in ``failed`` state across server
            # restarts. Let these propagate so asyncio's task lifecycle
            # handles them normally.
            raise
        except _ConfigChangedDuringLoadError:
            # Config mutation invalidated this attempt, not the model itself.
            # Keep the current config eligible for a later load.
            logger.info("Discarded stale model load: %s", name)
            return False
        except Exception as exc:  # noqa: BLE001 — classify_load_error buckets every exception type
            self._record_load_failure(name, exc)
            return False
        self.clear_failure(name)
        return True

    def _record_load_failure(self, name: str, exc: BaseException, *, attempts: int | None = None) -> None:
        """Classify ``exc`` and record a :class:`LoadFailure` for ``name``.

        Increments ``attempts`` if a failure is already on file, unless the
        caller supplies the count, which doubles a transient class's cooldown
        and, past the attempt budget, makes the failure permanent. Emits a
        log with structured fields so operators see the actionable hint
        immediately rather than waiting for the SDK's retry budget to elapse.
        """
        if attempts is None:
            previous = self._failed.get(name)
            attempts = (previous.attempts + 1) if previous is not None else 1
        classification = classify_load_error(exc, attempts=attempts)
        message = f"{type(exc).__name__}: {exc}"
        failure = LoadFailure(
            error_class=classification.error_class,
            message=message,
            attempts=attempts,
            last_attempt_ts=time.monotonic(),
            cooldown_s=classification.cooldown_s,
        )
        self._failed[name] = failure

        if classification.error_class is LoadErrorClass.GATED:
            # Gated models almost always indicate a missing/invalid HF_TOKEN.
            # Emit the actionable hint up-front instead of relying on the
            # 300s soft-warning that only fires on slow loads.
            logger.warning(
                "Model '%s' load failed: gated repository (attempts=%d). "
                "Ensure HF_TOKEN is set and the account has accepted the model "
                "license on HuggingFace. Underlying error: %s",
                name,
                attempts,
                message,
                extra={"gated_model": True, "model": name},
            )
        else:
            logger.error(
                "Model load failure recorded: %s (class=%s, attempts=%d, cooldown=%s)",
                name,
                classification.error_class.value,
                attempts,
                "permanent" if classification.cooldown_s is None else f"{classification.cooldown_s:.0f}s",
                exc_info=exc,
            )

    def unload(self, name: str, *, reason: str = "manual") -> None:
        """Unload a model through the serialized registry lifecycle.

        Args:
            name: Model name.
            reason: Bounded telemetry reason for the eviction.

        Raises:
            KeyError: If model not found or not loaded.
        """
        self._reject_sync_on_running_loop("unload")
        with self._sync_lifecycle_lock:
            owner = self._begin_sync_lifecycle("unload")
            if owner is not None:
                self._run_on_lifecycle_loop(owner, self.unload_async(name, reason=reason))
                return
            try:
                self._unload_sync(name, reason=reason)
            finally:
                self._end_sync_lifecycle()

    def _unload_sync(self, name: str, *, reason: str) -> None:
        """Synchronous-only unload under ``_sync_lifecycle_lock``.

        Generation adapters own asynchronous drain work and therefore require
        an owning lifecycle loop. A sync-only registry fails closed instead of
        inventing a temporary event loop for that teardown.
        """
        if name not in self._configs and name not in self._loaded:
            msg = _ERR_MODEL_NOT_FOUND.format(name=name)
            raise KeyError(msg)

        if name not in self._loaded:
            msg = _ERR_MODEL_NOT_LOADED.format(name=name)
            raise KeyError(msg)

        if isinstance(self._loaded[name].adapter, GenerationAdapter):
            msg = "synchronous unload of a generation adapter requires an owning event loop; await unload_async()"
            raise RuntimeError(msg)

        logger.info("Unloading model '%s'", name)

        loaded = self._loaded.pop(name)
        device = loaded.device
        worker_telemetry().model_evicted(model=name, reason=reason)

        try:
            # Adapter.unload() handles gc.collect + empty_cache
            with gc_heap.releasing():
                loaded.adapter.unload()

            # Unregister tokenizer, preprocessor, and clear metrics
            self._loader.unregister(name, device)
        finally:
            # The model has already left ``_loaded``, so no later unload can
            # reach it: accounting and device claims must be handed back even
            # when teardown raises, or the group stays held for the life of
            # the process.
            self._unregister_across_group(name, device)
            self._release_device_claims(name)

        logger.info("Model '%s' unloaded", name)

    def _clear_transient_failures(self, classes: tuple[LoadErrorClass, ...] = (LoadErrorClass.OOM,)) -> int:
        """Drop transient-class failure records for all models.

        Used after a successful unload (memory has been freed, so a prior
        ``OOM`` is no longer relevant) and after device-level recovery
        events. Returns the number of records cleared.

        Other classes are never cleared by this helper: transient ones wait
        out their cooldown, and permanent ones require operator intent (a
        config update, which calls ``clear_failure``).
        """
        cleared = 0
        for name, failure in list(self._failed.items()):
            if failure.error_class in classes:
                self._failed.pop(name, None)
                cleared += 1
        return cleared

    async def _run_adapter_unload(
        self, adapter: ModelAdapter, name: str, *, teardown: Callable[[], None] | None = None
    ) -> None:
        """Run the blocking ``adapter.unload()``, or ``teardown`` in its place, on a worker thread.

        Shielded, and awaited again if we are cancelled. Once teardown has
        begun it must be allowed to finish: ``_finish_unload``'s ``finally``
        drops the model's MemoryManager entry and the load lock is released
        as the exception unwinds, so returning early would expose a window
        in which a concurrent load sizes itself against VRAM this adapter
        has not released yet. A second cancellation is only reachable at
        process exit, where the accounting no longer matters.

        Adapters that need the event loop for teardown expose
        ``aclose_client()``, which the caller has already driven to
        completion above; ``unload()`` itself is a synchronous contract on
        every adapter and is safe off the loop.
        """
        loop = asyncio.get_running_loop()
        unload_future = loop.run_in_executor(None, _released, teardown or adapter.unload)
        try:
            await asyncio.shield(unload_future)
        except asyncio.CancelledError:
            logger.warning(
                "Unload of '%s' was cancelled mid-teardown; waiting for it to finish before releasing the load lock",
                name,
            )
            with contextlib.suppress(BaseException):
                await asyncio.shield(unload_future)
            raise

    async def _drain_generation_before_deadline(
        self,
        adapter: GenerationAdapter,
        *,
        deadline: float,
    ) -> None:
        """Enter the adapter drain hook even when the shared budget is spent.

        ``asyncio.wait_for(coro, 0)`` cancels ``coro`` before its first line,
        which can leave adapter admission open during teardown. Starting a
        task and yielding one scheduler turn establishes the drain barrier;
        any remaining deadline then bounds only the asynchronous wait.
        """
        task = asyncio.create_task(adapter.drain_generation())
        await asyncio.sleep(0)
        if task.done():
            await task
            return

        remaining = max(0.0, deadline - asyncio.get_running_loop().time())
        if remaining == 0:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            raise TimeoutError
        await asyncio.wait_for(task, timeout=remaining)

    def _begin_unload(self, name: str) -> LoadedModel | None:
        """Claim a loaded model for unload; None if it is not loaded or already unloading.

        Synchronous on purpose: a caller that decides on ``name`` and claims it
        without an ``await`` in between cannot be overtaken by a request that
        would refresh or restart the model, or by another evictor.
        """
        loaded = self._loaded.get(name)
        if loaded is None or name in self._unloading:
            return None
        self._unloading.add(name)
        self._unload_done[name] = asyncio.Event()
        return loaded

    async def _wait_for_unloads(self) -> None:
        """Wait for the unloads in flight now; unloads that begin later are not awaited."""
        for done in list(self._unload_done.values()):
            await done.wait()

    async def _do_unload(self, name: str, *, reason: str = "other") -> None:
        """Unload a model safely (drains worker first), or wait for its unload in flight.

        Must be called WITHOUT holding ``_load_lock``: the drain runs unlocked
        and the teardown takes the lock itself. The model is claimed before the
        first suspension point, so a caller that chose ``name`` under the lock
        and awaits this right after releasing it cannot be overtaken.

        Args:
            name: Model name.
        """
        loaded = self._begin_unload(name)
        if loaded is None:
            pending_unload = self._unload_done.get(name)
            if pending_unload is not None:
                await pending_unload.wait()
            return
        await self._finish_unload(name, loaded, reason=reason)

    async def _finish_unload(self, name: str, loaded: LoadedModel, *, reason: str) -> None:
        """Drain and tear down a model claimed by :meth:`_begin_unload`."""
        done = self._unload_done[name]
        try:
            logger.info("Unloading model '%s' (draining worker first)", name)

            drain_deadline = asyncio.get_running_loop().time() + self._drain_timeout_s

            # Stop worker (waits for pending batches, up to drain_timeout_s)
            if loaded.worker is not None and loaded.worker.is_running:
                try:
                    await asyncio.wait_for(
                        loaded.worker.stop(),
                        timeout=max(0.0, drain_deadline - asyncio.get_running_loop().time()),
                    )
                    logger.info("Worker drained for model '%s'", name)
                except TimeoutError:
                    logger.warning(
                        "Worker drain timeout for model '%s' after %.1fs, force stopping",
                        name,
                        self._drain_timeout_s,
                    )
                    # Force stop is handled by the worker.stop() method

            # Generation adapters bypass ``ModelWorker`` and can own their
            # own queue or child-runtime scheduler. Drain that async work under
            # the same unload deadline, while the registry still advertises
            # the loaded entry and before the synchronous teardown begins.
            if isinstance(loaded.adapter, GenerationAdapter):
                try:
                    await self._drain_generation_before_deadline(
                        loaded.adapter,
                        deadline=drain_deadline,
                    )
                    logger.info("Generation adapter drained for model '%s'", name)
                except TimeoutError:
                    logger.warning(
                        "Generation adapter drain timeout for model '%s' after %.1fs, continuing unload",
                        name,
                        self._drain_timeout_s,
                    )
                except Exception:  # noqa: BLE001 - teardown continues after best-effort drain
                    logger.warning("Generation adapter drain failed during unload of '%s'", name, exc_info=True)

            async with self._get_load_lock():
                # Remove from loaded dict before unloading adapter
                del self._loaded[name]
                device = loaded.device
                worker_telemetry().model_evicted(model=name, reason=reason)

                # Once removed from ``_loaded`` above, the model is committed-gone
                # from the registry's view, so its MemoryManager entry MUST be
                # dropped even if adapter teardown below raises. Otherwise the
                # model becomes a "ghost" — absent from ``_loaded`` but still
                # counted in ``_models`` — that ``get_lru_model`` keeps
                # re-selecting while ``_do_unload`` no-ops on it: a no-yield spin
                # under ``_load_lock`` that starves the whole event loop. See #1600.
                try:
                    # Some adapters (e.g. the SGLang generation adapter) hold an
                    # async HTTP client to a subprocess. ``unload()`` is sync and
                    # can only fire-and-forget the client close, which races the
                    # subprocess termination on the next line — the close could be
                    # cut off before its connections drain, leaking fds / wedging
                    # on a half-open socket. When the adapter exposes an awaitable
                    # ``aclose_client``, drive it to completion HERE (we're on the
                    # event loop) so the client is fully closed against the still-
                    # live subprocess before ``unload()`` terminates it.
                    aclose_client = getattr(loaded.adapter, "aclose_client", None)
                    if aclose_client is not None:
                        try:
                            await aclose_client()
                        except Exception:  # noqa: BLE001 - close is best-effort
                            logger.warning("aclose_client() failed during unload of '%s'", name, exc_info=True)

                    # Adapter.unload() handles gc.collect + empty_cache, and for
                    # subprocess-backed adapters a SIGTERM/SIGKILL wait of up to
                    # 15s. All of it is blocking, and running it inline froze the
                    # event loop for the duration: every other coroutine —
                    # health probes, in-flight responses on models that are not
                    # being evicted, the metrics endpoint — stopped, not merely
                    # the load path the lock already serialises (design proposal
                    # ``settlement-and-queue-scalability.md``, B6 part one; same
                    # class as the #1600 scar above).
                    #
                    # The load lock stays held across this on purpose. The
                    # ``finally`` below drops this model's MemoryManager entry,
                    # and until ``unload()`` returns the VRAM is not actually
                    # free, so a load admitted against the freed accounting
                    # would size itself against memory the dying adapter still
                    # holds. A slow unload beats an OOM.
                    await self._run_adapter_unload(loaded.adapter, name)
                finally:
                    # Always run, even if adapter teardown above raised, so a
                    # failed unload can never leave a ghost behind (#1600).
                    try:
                        # Unregister tokenizer, preprocessor, and clear metrics
                        self._loader.unregister(name, device)
                    except Exception:  # noqa: BLE001 - best-effort; must not skip below
                        logger.warning("loader.unregister failed during unload of '%s'", name, exc_info=True)
                    # Unregister from every manager that accounted for it (plain
                    # dict-pops; never raise). Ordered before the claim release,
                    # because the claim is what names the group's members.
                    self._unregister_across_group(name, device)
                    # Hand back any exclusively held devices. A no-op for the
                    # single-device models that are every profile today.
                    self._release_device_claims(name)

                # Freeing memory makes any prior OOM-class load failure on a
                # *sibling* model retryable; clear those records so the next
                # request can re-attempt without waiting out the cooldown.
                cleared = self._clear_transient_failures((LoadErrorClass.OOM, LoadErrorClass.PLACEMENT))
                if cleared:
                    logger.debug(
                        "Cleared %d transient failure record(s) after unloading '%s'",
                        cleared,
                        name,
                    )

            logger.info("Model '%s' unloaded", name)
        finally:
            self._unloading.discard(name)
            if self._unload_done.get(name) is done:
                del self._unload_done[name]
            done.set()

    async def unload_async(self, name: str, *, reason: str = "manual") -> None:
        """Unload a model and free resources (async, concurrency-safe).

        This method waits for an in-flight load or unload of the same model,
        then drains the worker before unloading the model.

        Args:
            name: Model name.
            reason: Bounded telemetry reason for the eviction.

        Raises:
            KeyError: If model not found or not loaded.
        """
        # A config update can drop an entry whose model is still resident, and
        # that model still holds its memory and its whole device group. Gating
        # on the config alone would make it unloadable for the life of the
        # process.
        if name not in self._configs and name not in self._loaded:
            msg = _ERR_MODEL_NOT_FOUND.format(name=name)
            raise KeyError(msg)

        async with self._get_model_load_lock(name):
            pending_unload = self._unload_done.get(name)
            if pending_unload is not None:
                await pending_unload.wait()
            if name not in self._loaded:
                msg = _ERR_MODEL_NOT_LOADED.format(name=name)
                raise KeyError(msg)

            await self._do_unload(name, reason=reason)

    def unload_all(self) -> None:
        """Unload all models through the serialized registry lifecycle."""
        self._reject_sync_on_running_loop("unload_all")
        with self._sync_lifecycle_lock:
            owner = self._begin_sync_lifecycle("unload_all")
            if owner is not None:
                self._run_on_lifecycle_loop(owner, self.unload_all_async())
                return
            try:
                self._unload_all_sync()
            finally:
                self._end_sync_lifecycle()

    def _unload_all_sync(self) -> None:
        """Synchronous-only bulk unload under ``_sync_lifecycle_lock``."""
        if any(isinstance(loaded.adapter, GenerationAdapter) for loaded in self._loaded.values()):
            msg = "synchronous unload_all with a generation adapter requires an owning event loop; await unload_all_async()"
            raise RuntimeError(msg)
        for name in list(self._loaded.keys()):
            self._unload_sync(name, reason="shutdown")

    async def unload_all_async(self) -> None:
        """Unload all loaded models (async, concurrency-safe)."""
        async with self._get_load_admission_lock():
            for name in list(self._loaded.keys()):
                await self._do_unload(name, reason="shutdown")

    def get_configs_snapshot(self, bundle_id: str | None = None) -> dict[str, ModelConfig]:
        """Return a shallow copy of the current model configs.

        Thread-safe snapshot for reading configs without holding internal locks.

        Args:
            bundle_id: If provided, only return configs that belong to this
                worker's model filter (the set of models matched to the bundle
                at startup). When *None*, all configs are returned.

        Returns:
            Copy of the configs dict, optionally filtered.
        """
        configs = dict(self._configs)
        if bundle_id is not None and self._model_filter is not None:
            configs = {k: v for k, v in configs.items() if k in self._model_filter}
        return configs

    def _refresh_worker_metric_catalog(self) -> None:
        """Publish the current registry catalog to the bounded metric facade.

        The registry owns config mutation, so refresh belongs here rather than
        in individual IPC, filesystem, or hot-reload callers. Telemetry is
        strictly fail-open: a catalog projection bug must never reject an
        otherwise valid serving configuration.
        """
        try:
            refresh_worker_metric_context(configs=self.get_configs_snapshot())
        except Exception:  # noqa: BLE001 - telemetry cannot break config apply
            logger.warning("Failed to refresh worker metric catalog; serving config remains active", exc_info=True)

    def _validate_pool_isolation_of_loaded(self) -> None:
        """Enforce pool isolation across currently-loaded configs.

        Buckets configs by task class (gen vs non-gen) in a single
        O(n) pass, skipping configs this worker refuses to load, and
        asserts at most one bucket is non-empty. Raises
        :class:`PoolIsolationError` naming the first incompatible pair
        when both buckets are non-empty.

        Called from :meth:`_load_configs_from_dir` (also reached from
        :meth:`rescan_configs`, which fires on request-handler config
        misses); the linear shape matters there because hot-discovery
        storms can rescan repeatedly.
        """
        assert self._pool_name is not None  # caller-checked
        gen_names: list[str] = []
        non_gen_names: list[str] = []
        for name, config in self._configs.items():
            if not counts_toward_pool_isolation(config):
                continue
            if config.tasks.generate is not None:
                gen_names.append(name)
            else:
                non_gen_names.append(name)
        if gen_names and non_gen_names:
            # Delegate to ``validate_pool_isolation`` so the error message
            # stays consistent with the single-config add path.
            validate_pool_isolation(
                candidate_name=non_gen_names[0],
                candidate_config=self._configs[non_gen_names[0]],
                existing_configs={gen_names[0]: self._configs[gen_names[0]]},
                pool_name=self._pool_name,
            )

    def add_config(self, config: ModelConfig, model_dir: Path | None = None) -> set[str]:
        """Add a model config to the registry.

        Useful for programmatic config creation without files.

        Args:
            config: The model configuration.
            model_dir: Optional directory for custom adapter resolution.

        Returns:
            Concrete config ids considered by this update, including generated
            profile variants.
        """
        self._check_sync_config_mutation()
        expanded, updated_ids, removed_ids = self._prepare_config_update(config)
        self._preflight_config_update(expanded, updated_ids, removed_ids)
        self._check_sync_config_replacement(
            {**{name: value for name, value in self._configs.items() if name not in removed_ids}, **expanded}
        )
        if removed_ids:
            removed = ", ".join(sorted(removed_ids))
            msg = f"cannot synchronously remove model config(s): {removed}; use add_config_async"
            raise RuntimeError(msg)
        self._apply_config_entry(config, model_dir)
        self._loader.update_configs(self._configs)
        self._refresh_worker_metric_catalog()
        return updated_ids | removed_ids

    async def add_config_async(
        self,
        config: ModelConfig,
        model_dir: Path | None = None,
        *,
        keep_startup_filter: bool = False,
    ) -> set[str]:
        """Add a model config, draining removed loaded variants while no load is admitted.

        Args:
            config: The model configuration.
            model_dir: Optional directory for custom adapter resolution.
            keep_startup_filter: Do not add ids that the startup filter left out.

        Returns:
            Concrete config ids considered by this update. Empty when the
            startup filter left out all of them.
        """
        if keep_startup_filter:
            # Nothing to change, so do not hold up requests for the lease.
            _, updated_ids, removed_ids = self._prepare_config_update(config)
            if not removed_ids and updated_ids == self._left_out_at_startup(updated_ids):
                return set()
        update_lock = self._get_config_update_lock()
        async with self._config_mutation_lease(), update_lock:
            expanded, updated_ids, removed_ids = self._prepare_config_update(config)
            left_out = self._left_out_at_startup(updated_ids) if keep_startup_filter else set()
            expanded = {name: value for name, value in expanded.items() if name not in left_out}
            updated_ids -= left_out
            await asyncio.to_thread(self._preflight_config_update, expanded, updated_ids, removed_ids)
            changed_ids = {
                model_id
                for model_id, candidate in expanded.items()
                if model_id in self._configs
                and not _model_configs_semantically_equal(self._configs.get(model_id), candidate)
            }
            invalidated_ids = removed_ids | changed_ids
            if invalidated_ids:
                async with self._get_load_admission_lock():
                    for model_id in sorted(invalidated_ids):
                        if model_id in self._loaded:
                            await self._do_unload(model_id, reason="config_change")
                    for model_id in sorted(removed_ids):
                        self._drop_config_entry(model_id)
            self._apply_config_entry(config, model_dir, left_out=left_out)
            self._loader.update_configs(self._configs)
            self._refresh_worker_metric_catalog()
            return updated_ids | removed_ids

    async def remove_config_async(self, model_id: str) -> set[str]:
        """Drain and remove one base config plus its materialized variants.

        This is the authoritative delete seam for filesystem hot reload. It
        keeps loader state, failure state, and the telemetry catalog in lockstep
        and handles profile-only configs whose bare base id is not routable.
        """
        update_lock = self._get_config_update_lock()
        async with self._config_mutation_lease(), update_lock:
            removed_ids = ({model_id} | self._synthetic_profile_variant_ids_for_base(model_id)) & set(self._configs)
            if not removed_ids:
                return set()

            async with self._get_load_admission_lock():
                for removed_id in sorted(removed_ids):
                    if removed_id in self._loaded:
                        await self._do_unload(removed_id, reason="config_change")
                    self._drop_config_entry(removed_id)
                self._loader.update_configs(self._configs)

            self._refresh_worker_metric_catalog()
            return removed_ids

    def _left_out_at_startup(self, model_ids: Collection[str]) -> set[str]:
        """Return the unserved ids that the startup filter left out.

        A profile that is new in the file counts as left out only when the
        filter left out the whole model. An id that the filter names never does,
        even when no file had it at startup.
        """
        if not self._startup_left_out_ids or self._startup_filter is None:
            return set()
        return {
            model_id
            for model_id in model_ids
            if model_id not in self._configs
            and model_id not in self._startup_filter
            and (model_id in self._startup_left_out_ids or model_id.partition(":")[0] in self._startup_left_out_models)
        }

    def _prepare_config_update(self, config: ModelConfig) -> tuple[dict[str, ModelConfig], set[str], set[str]]:
        expanded = expand_profile_variants([config])
        updated_ids = set(expanded)
        previously_materialized = self._synthetic_profile_variant_ids_for_base(config.sie_id)
        if config.sie_id in self._configs:
            previously_materialized.add(config.sie_id)
        removed_ids = previously_materialized - updated_ids
        return expanded, updated_ids, removed_ids

    def _preflight_config_update(
        self,
        expanded: dict[str, ModelConfig],
        updated_ids: set[str],
        removed_ids: set[str],
    ) -> None:
        post_update = {
            name: existing_config
            for name, existing_config in self._configs.items()
            if name not in updated_ids and name not in removed_ids
        }
        for expanded_config in expanded.values():
            if not self.accepts_config_pool(expanded_config):
                post_update.pop(expanded_config.sie_id, None)
                continue
            self._validate_config_entry(expanded_config, post_update)
            post_update[expanded_config.sie_id] = expanded_config

    def _synthetic_profile_variant_ids_for_base(self, base_model_id: str) -> set[str]:
        return {
            name
            for name, existing_config in self._configs.items()
            if existing_config.synthetic_profile_variant_source is not None
            and existing_config.synthetic_profile_variant_source[0] == base_model_id
        }

    def _drop_config_entry(self, model_id: str) -> None:
        self._configs.pop(model_id, None)
        if self._model_filter is not None:
            self._model_filter.discard(model_id)
        self._model_dirs.pop(model_id, None)
        self._clear_config_failures(model_id)
        self._config_version += 1

    def _add_config_entry(self, config: ModelConfig, model_dir: Path | None = None) -> None:
        for expanded_config in expand_profile_variants([config]).values():
            if self.accepts_config_pool(expanded_config):
                self._validate_config_entry(expanded_config, self._configs)
        self._apply_config_entry(config, model_dir)

    def _validate_config_entry(self, config: ModelConfig, existing_configs: dict[str, ModelConfig]) -> None:
        # Pool isolation. Validate before mutating
        # ``self._configs`` so a rejected add does not leave the
        # registry in a half-mutated state. ``None`` pool skips the
        # check (test paths and registries running without a
        # SIE_POOL context).
        if self._pool_name is not None:
            validate_pool_isolation(
                candidate_name=config.sie_id,
                candidate_config=config,
                existing_configs=existing_configs,
                pool_name=self._pool_name,
            )
        # Legacy scalar ``lora_id`` exclusion is *not* pool-scoped (it is a
        # hard invariant) so it fires regardless of ``self._pool_name``.
        # Multi-LoRA generation (``loadtime.lora_paths``) is unaffected.
        validate_no_legacy_scalar_lora_id(name=config.sie_id, config=config)
        validate_profile_upstreams(config)
        validate_model_routing(
            config, device=self.profile_execution_device(config.sie_id), engine_config=self._engine_config
        )

    def _apply_config_entry(
        self,
        config: ModelConfig,
        model_dir: Path | None = None,
        *,
        left_out: Collection[str] = (),
    ) -> None:
        base_id = (
            config.synthetic_profile_variant_source[0]
            if config.synthetic_profile_variant_source is not None
            else config.sie_id
        )
        expanded_configs = {
            name: expanded_config
            for name, expanded_config in expand_profile_variants([config]).items()
            if name not in left_out and self.accepts_config_pool(expanded_config)
        }
        if not expanded_configs:
            stale_ids = {base_id} | self._synthetic_profile_variant_ids_for_base(base_id)
            for stale_id in sorted(stale_ids):
                self._drop_config_entry(stale_id)
            return
        stale_ids = ({base_id} | self._synthetic_profile_variant_ids_for_base(base_id)) - set(expanded_configs)
        for stale_id in sorted(stale_ids):
            self._drop_config_entry(stale_id)
        self._configs.update(expanded_configs)
        if self._model_filter is not None:
            self._model_filter.update(expanded_configs)
        if model_dir is not None:
            for name in expanded_configs:
                self._model_dirs[name] = model_dir
        # A config update is operator intent that may have fixed the
        # underlying issue (e.g. pinned a working revision, dropped a
        # broken adapter option). Clear any sticky failure so the next
        # request retries with the new config.
        for name in expanded_configs:
            self._clear_config_failures(name)
        self._config_version += 1
        # The config for an already-pinned model may have just arrived at runtime
        # (default Helm workers receive configs via the sidecar after a pin was
        # recorded). Eager-load it now so the pin actually keeps it resident.
        for name in expanded_configs:
            self._maybe_schedule_pinned_load(name)

    async def replace_configs_async(
        self,
        configs: Iterable[ModelConfig],
        model_dir: Path | None = None,
        *,
        retained_models: Collection[str] = (),
    ) -> set[str]:
        """Replace the registry config set from an authoritative snapshot.

        Used by worker-sidecar export reconciliation. Removed or changed
        loaded models are unloaded while no load is admitted, before the
        config map is swapped, so a worker cannot keep serving a model that
        disappeared from the authoritative bundle export.

        Current entries of a base model named in ``retained_models`` (the model
        and its profile variants) are kept unchanged when ``configs`` does not
        carry that model.
        """
        new_configs: dict[str, ModelConfig] = {}
        for config in expand_profile_variants(configs).values():
            if not self.accepts_config_pool(config):
                continue
            if config.sie_id in new_configs:
                msg = f"duplicate model config in authoritative snapshot: {config.sie_id}"
                raise ValueError(msg)
            new_configs[config.sie_id] = config

        update_lock = self._get_config_update_lock()
        async with self._config_mutation_lease(), update_lock:
            retained_names: set[str] = set()
            if retained_models:
                snapshot_bases = {_config_base_name(name, config) for name, config in new_configs.items()}
                for name, config in self._configs.items():
                    base_name = _config_base_name(name, config)
                    if base_name in retained_models and base_name not in snapshot_bases and name not in new_configs:
                        new_configs[name] = config
                        retained_names.add(name)

            if self._pool_name is not None:
                accepted: dict[str, ModelConfig] = {}
                for name, config in new_configs.items():
                    validate_pool_isolation(
                        candidate_name=name,
                        candidate_config=config,
                        existing_configs=accepted,
                        pool_name=self._pool_name,
                    )
                    accepted[name] = config
            for name, config in new_configs.items():
                validate_no_legacy_scalar_lora_id(name=name, config=config)
                # These exact current entries were retained after an exported
                # update was refused. Expiring admission must stop the bridge,
                # not reject unrelated changes in the same snapshot.
                if name not in retained_names:
                    await asyncio.to_thread(
                        validate_model_routing,
                        config,
                        device=self.profile_execution_device(config.sie_id),
                        engine_config=self._engine_config,
                    )

            removed = set(self._configs) - set(new_configs)
            changed = {
                name
                for name, config in new_configs.items()
                if not _model_configs_semantically_equal(self._configs.get(name), config)
            }
            if model_dir is not None:
                changed.update(name for name in new_configs if self._model_dirs.get(name) != model_dir)
            invalidated = removed | changed

            # Requests of every model wait for this lease, so an unchanged
            # snapshot must not hold it until a running load has finished.
            if not invalidated:
                return set()

            async with self._get_load_admission_lock():
                for name in sorted(invalidated):
                    if name in self._loaded:
                        await self._do_unload(name, reason="config_change")

                self._configs = dict(new_configs)
                self._loader.update_configs(self._configs)
                if self._model_filter is not None:
                    self._model_filter = set(new_configs)
                self._model_dirs = {name: path for name, path in self._model_dirs.items() if name in new_configs}
                if model_dir is not None:
                    for name in new_configs:
                        self._model_dirs[name] = model_dir
                for name in invalidated:
                    self._clear_config_failures(name)
                self._config_version += 1

            self._refresh_worker_metric_catalog()

        # Outside the load lock (``start_load_async`` acquires it): reload pinned
        # models that were just unloaded because their config changed, and load
        # any pinned model whose config arrived in this snapshot.
        await self._eager_load_pinned()
        return invalidated

    def accepts_config_pool(self, config: ModelConfig) -> bool:
        if self._pool_name is None:
            pool_matches = True
        else:
            config_pool = (config.pool or "default").strip().lower()
            pool_matches = config_pool == self._pool_name
        if not pool_matches:
            return False
        return _is_python_runtime_adapter(config.resolve_profile("default").adapter_path)

    def get_model_info(self, name: str) -> dict[str, Any]:
        """Get information about a model.

        Args:
            name: Model name.

        Returns:
            Dictionary with model information.

        Raises:
            KeyError: If model not found.
        """
        if name not in self._configs:
            msg = _ERR_MODEL_NOT_FOUND.format(name=name)
            raise KeyError(msg)

        config = self._configs[name]
        loaded = self._loaded.get(name)

        return {
            "name": config.sie_id,
            "inputs": config.inputs.to_list(),
            "outputs": config.outputs,
            "dims": config.dims,
            "max_sequence_length": config.max_sequence_length,
            "loaded": loaded is not None,
            "device": loaded.device if loaded else None,
        }

    def get_worker(self, name: str) -> ModelWorker | None:
        """Get the worker for a loaded model.

        Args:
            name: Model name.

        Returns:
            The model's worker if loaded, None if model not loaded.

        Raises:
            KeyError: If model not found in registry.
        """
        if name not in self._configs:
            msg = _ERR_MODEL_NOT_FOUND.format(name=name)
            raise KeyError(msg)
        if name not in self._loaded:
            return None
        return self._loaded[name].worker

    async def start_worker(self, name: str) -> ModelWorker:
        """Start the worker for a loaded model.

        A running worker is returned without taking the load lock, so a
        request is never queued behind another model's load or eviction.
        Starting a stopped worker takes the lock. Either way the LRU touch
        and the ``_unloading`` check happen without a suspension point, and
        every eviction claims its model in the same step as its decision, so
        a request either refreshes the model before an idle re-check or sees
        it unloading; it can never revive or use a model mid-unload.

        Args:
            name: Model name.

        Returns:
            The model's worker.

        Raises:
            KeyError: If model not found or not loaded.
        """
        if name not in self._configs:
            msg = _ERR_MODEL_NOT_FOUND.format(name=name)
            raise KeyError(msg)
        loaded = self._loaded.get(name)
        if loaded is not None and name not in self._unloading:
            running = loaded.worker
            if running is not None and running.is_running:
                self._memory_manager_for_model(name).touch(name)
                return running
        lock = self._get_load_lock()
        async with lock:
            if name not in self._loaded:
                msg = _ERR_MODEL_NOT_LOADED.format(name=name)
                raise KeyError(msg)
            if name in self._unloading:
                msg = f"Model '{name}' is currently being unloaded"
                raise RuntimeError(msg)

            loaded = self._loaded[name]
            worker = loaded.worker
            if worker is None:
                msg = f"Worker not available for model '{name}'"
                raise RuntimeError(msg)

            self._memory_manager_for_model(name).touch(name)

            if not worker.is_running:
                await worker.start()
                logger.info("Worker started for model '%s'", name)
            return worker

    async def stop_worker(self, name: str) -> None:
        """Stop the worker for a loaded model.

        If not running, this is a no-op.

        Args:
            name: Model name.

        Raises:
            KeyError: If model not found or not loaded.
        """
        if name not in self._configs:
            msg = _ERR_MODEL_NOT_FOUND.format(name=name)
            raise KeyError(msg)
        if name not in self._loaded:
            msg = _ERR_MODEL_NOT_LOADED.format(name=name)
            raise KeyError(msg)

        worker = self._loaded[name].worker
        if worker is not None and worker.is_running:
            await worker.stop()
            logger.info("Worker stopped for model '%s'", name)

    async def stop_all_workers(self) -> None:
        """Stop all running workers."""
        for name in self._loaded:
            worker = self._loaded[name].worker
            if worker is not None and worker.is_running:
                await worker.stop()
                logger.info("Worker stopped for model '%s'", name)

    def _is_oom_error(self, error: RuntimeError) -> bool:
        """Check if a RuntimeError is an out-of-memory error.

        Thin wrapper over :func:`sie_server.core.oom.is_oom_error` kept for
        backwards-compatibility with existing call sites in this module.
        New code should import from ``core.oom`` directly.
        """
        return is_oom_error(error)

    async def evict_lru_excluding(self, exclude_name: str, *, timeout_s: float = 5.0) -> EvictionResult:
        """Evict the LRU model that is not ``exclude_name``.

        Used by the per-worker OOM recovery executor to free GPU memory by
        unloading a cold sibling model when an inference attempt OOMs. The
        load-lock is acquired with a soft timeout so a deadlocked / busy
        registry doesn't stall the worker indefinitely.

        The load-lock is held only to choose and claim the sibling. Its
        worker drain, which waits up to the registry drain timeout (30 s by
        default) for in-flight requests, runs without the lock, and only the
        adapter teardown takes it again, so an eviction does not stall other
        models' requests or registry operations for the drain.

        A sibling whose optional-memory release is still running is not
        chosen. Unload waits for that inference thread with no deadline, so
        evicting it after a timed-out release would hang recovery.

        Args:
            exclude_name: The calling worker's own model. Never evicted, even
                if it happens to be the LRU entry — the caller still needs
                its weights resident.
            timeout_s: How long to wait for the registry's load-lock before
                giving up.

        Returns:
            An :class:`EvictionResult` reporting which outcome occurred —
            ``EVICTED`` when a sibling was unloaded, or ``NO_CANDIDATE`` /
            ``LOCK_TIMEOUT`` / ``UNLOAD_FAILED`` for the three formerly
            conflated failure modes.
        """
        lock = self._get_load_lock()
        try:
            await asyncio.wait_for(lock.acquire(), timeout=timeout_s)
        except TimeoutError:
            logger.warning(
                "evict_lru_excluding: lock acquisition timed out after %.1fs (caller=%s)",
                timeout_s,
                exclude_name,
            )
            return EvictionResult.LOCK_TIMEOUT

        try:
            manager = self._memory_manager_for_model(exclude_name)
            # Residency policy owns the *decision* (which sibling to evict);
            # the registry owns the *action* (draining + unloading it). Use
            # the caller's device-local LRU order so multi-device OOM recovery
            # frees memory on the GPU that actually hit pressure.
            candidate = select_eviction_candidate(
                manager.loaded_models,
                exclude_name=exclude_name,
                is_pinned=self._is_pinned,
                loaded=self._loaded,
                unloading=self._unloading,
                releasing=self._optional_release_inflight(),
            )
            if candidate is None:
                return EvictionResult.NO_CANDIDATE
            logger.info(
                "OOM recovery: evicting LRU sibling '%s' on %s (caller='%s')",
                candidate,
                manager.device,
                exclude_name,
            )
        finally:
            lock.release()
        try:
            await self._do_unload(candidate, reason="oom_recovery")
        except Exception:
            logger.exception("OOM recovery: failed to evict '%s'", candidate)
            return EvictionResult.UNLOAD_FAILED
        return EvictionResult.EVICTED

    async def release_optional_memory(self, exclude_name: str) -> int:
        """Release optional memory of models other than ``exclude_name``.

        Used by OOM recovery while the caller still holds its own adapter
        lock, so that model is skipped and siblings are released without
        waiting: a peer recovery holding its lock cannot deadlock this one.
        Adapters with nothing releasable are not locked. Least recently used
        first, on the caller's device. Zero means nothing was released;
        ``EVICT_LRU`` must still run.
        """
        manager = self._memory_manager_for_model(exclude_name)
        return await self._release_optional_memory_on(manager, exclude_name=exclude_name)

    async def _release_optional_memory_on(
        self,
        manager: MemoryManager,
        *,
        exclude_name: str | None,
    ) -> int:
        """Release optional memory for ``manager``'s models, oldest first.

        When ``exclude_name`` is None (the memory monitor), stop once pressure
        has cleared. OOM recovery passes the caller and does not consult
        pressure: an allocation can fail below the monitor threshold.
        A model whose inference lock is busy is skipped instead of waiting
        for its in-flight batches. A release already running is joined within
        the same bound; its bytes count when that wait finishes. Timing out
        does not unload the model.
        """
        total = 0
        for name in list(manager.loaded_models):
            if exclude_name is None and not manager.check_pressure():
                break
            if name == exclude_name or name in self._unloading:
                continue
            loaded = self._loaded.get(name)
            if loaded is None or not _adapter_has_releasable_memory(loaded.adapter):
                continue
            released = await self._release_loaded_optional_memory(name, loaded)
            if released <= 0:
                continue
            total += released
            logger.info(
                "Released %d bytes of optional memory from '%s' on %s",
                released,
                name,
                manager.device,
            )
        return total

    def _optional_release_inflight(self) -> frozenset[str]:
        """Models whose optional-memory release is still running, lowercased."""
        return frozenset(name.lower() for name, task in self._optional_release_tasks.items() if not task.done())

    async def _release_loaded_optional_memory(self, name: str, loaded: LoadedModel) -> int:
        """Run one adapter's ``release_optional_memory`` off the event loop.

        Prefers the model worker so the call sits on the inference thread,
        under the same adapter lock dispatch uses. A worker-less adapter
        (tests, or a load that has not attached one) is skipped: running it
        on the default executor can block on a lock the inference thread
        still holds.

        A release already running for ``name`` is joined instead of started
        again. The wait, for that task or a new one, is bounded. Finishing
        inside the bound returns its byte count and leaves ``name`` evictable.
        On timeout the release keeps the dispatch lock until the adapter call
        returns, and this method returns 0 so the caller can move on. A later
        eviction must skip ``name`` while that task is still running; joining
        the inference thread would pin the monitor.
        """
        inflight = self._optional_release_tasks.get(name)
        if inflight is None or inflight.done():
            inflight = asyncio.create_task(
                self._run_optional_memory_release(name, loaded),
                name=f"optional-memory-{name}",
            )
            self._optional_release_tasks[name] = inflight
        return await self._await_optional_release(name, inflight)

    async def _await_optional_release(self, name: str, task: asyncio.Task[int]) -> int:
        """Wait out ``task`` up to the release bound. A timeout leaves it running."""
        try:
            return await asyncio.wait_for(asyncio.shield(task), _OPTIONAL_MEMORY_RELEASE_TIMEOUT_S)
        except TimeoutError:
            logger.warning(
                "Optional-memory release for '%s' timed out after %.1fs; continuing",
                name,
                _OPTIONAL_MEMORY_RELEASE_TIMEOUT_S,
            )
            return 0
        except Exception:
            logger.exception("release_optional_memory failed for '%s'; continuing", name)
            return 0

    async def _run_optional_memory_release(self, name: str, loaded: LoadedModel) -> int:
        released = 0
        try:
            if loaded.worker is not None:
                released = await loaded.worker.release_optional_memory()
        except Exception:
            logger.exception("release_optional_memory failed for '%s'; continuing", name)
            released = 0
        finally:
            current = self._optional_release_tasks.get(name)
            if current is asyncio.current_task():
                self._optional_release_tasks.pop(name, None)
        return released_bytes(released)

    async def start_memory_monitor(self) -> None:
        """Start the background memory monitor task.

        The monitor periodically checks memory pressure and evicts LRU models
        if needed. This catches memory growth during inference.
        """
        self._bind_lifecycle_loop()
        if self._monitor_task is not None:
            return  # Already running

        self._monitor_running = True
        self._monitor_task = asyncio.create_task(self._memory_monitor_loop())
        logger.info(
            "Memory monitor started (interval=%.1fs, threshold=%.0f%%)",
            self._memory_config.memory_check_interval_s,
            self._memory_config.pressure_threshold * 100,
        )

    async def stop_memory_monitor(self) -> None:
        """Stop the background memory monitor task."""
        if self._monitor_task is None:
            return

        self._monitor_running = False
        self._monitor_task.cancel()
        try:
            await self._monitor_task
        except asyncio.CancelledError:
            pass
        self._monitor_task = None
        logger.info("Memory monitor stopped")

    async def start_idle_evictor(self) -> None:
        """Start the proactive idle-eviction loop, if configured.

        No-op when ``engine_config.idle_evict_s`` is None. Idempotent: a
        second call while the loop is running returns immediately. Paired
        with :meth:`stop_idle_evictor`; both are typically wired into the
        FastAPI lifespan alongside ``start_memory_monitor``.
        """
        if self._idle_evict_task is not None:
            return  # already running
        if self._engine_config is None or self._engine_config.idle_evict_s is None:
            logger.debug("Idle evictor disabled (idle_evict_s is None)")
            return

        self._idle_evict_running = True
        self._idle_evict_task = asyncio.create_task(self._idle_evict_loop())
        logger.info(
            "Idle evictor started (idle_threshold=%ds, check_interval=%.1fs)",
            self._engine_config.idle_evict_s,
            self._memory_config.memory_check_interval_s,
        )

    async def stop_idle_evictor(self) -> None:
        """Stop the idle-eviction loop. No-op if not running."""
        if self._idle_evict_task is None:
            return

        self._idle_evict_running = False
        self._idle_evict_task.cancel()
        try:
            await self._idle_evict_task
        except asyncio.CancelledError:
            pass
        self._idle_evict_task = None
        logger.info("Idle evictor stopped")

    async def _idle_evict_loop(self) -> None:
        """Background loop: unload models idle longer than ``idle_evict_s``.

        Runs at the same cadence as the pressure monitor. On each tick:
        1. Snapshot stale models (no lock — read-only over the LRU dict).
        2. Take the load lock once, walk the snapshot and pick the first
           still-stale model, then release the lock and unload it; the
           drain runs without the lock. Subsequent stale models wait for the
           next tick, matching the "one eviction per tick" cadence of the
           existing pressure monitor.

        The recheck inside the lock guards against the snapshot/unload race:
        a request that arrived after the snapshot may have bumped
        ``last_used_at``, in which case we skip and look at the next
        candidate. The unload claims the model before the next suspension
        point, so ``start_worker``'s unlocked path either touched it before
        the recheck or observes it unloading.

        Idle eviction *can* unload the only loaded model. The pressure
        monitor explicitly skips that case (because the eviction would
        immediately be undone by a new request); for idle eviction the
        operator's TTL is the explicit signal that they want even sole
        models to be released after idle.

        Configuration is bound at task-start: ``idle_evict_s`` and
        ``memory_check_interval_s`` are read once. Hot-reloading these
        values requires restarting the loop via ``stop_idle_evictor`` /
        ``start_idle_evictor``; documented as a future improvement.
        """
        assert self._engine_config is not None  # checked at start_idle_evictor
        interval = self._memory_config.memory_check_interval_s
        threshold = self._engine_config.idle_evict_s
        assert threshold is not None  # checked at start_idle_evictor

        while self._idle_evict_running:
            try:
                await asyncio.sleep(interval)
                stale = [
                    name
                    for manager in self._memory_managers.values()
                    for name in manager.get_idle_models(idle_threshold_s=threshold, exclude=self._pinned_models)
                ]
                if not stale:
                    continue

                lock = self._get_load_lock()
                victim: str | None = None
                async with lock:
                    for name in stale:
                        # Re-check under the lock: model may have been
                        # unloaded already, be unloading, or have been
                        # bumped by a request that arrived after the snapshot.
                        if name not in self._loaded or name in self._unloading:
                            continue
                        info = self._memory_manager_for_model(name).get_model_info(name)
                        if info is None:
                            continue
                        age = time.monotonic() - info.last_used_at
                        if age < threshold:
                            continue
                        logger.info(
                            "Idle eviction: model '%s' idle for %.0fs (threshold=%ds), unloading",
                            name,
                            age,
                            threshold,
                        )
                        # One eviction per tick. The next tick handles any
                        # remaining stale models.
                        victim = name
                        break
                if victim is not None:
                    try:
                        await self._do_unload(victim, reason="idle")
                    except Exception:
                        logger.exception("Idle eviction failed for '%s'", victim)

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Error in idle eviction loop")

    async def start_hot_reload(self) -> None:
        """Start the hot reloader for model config changes.

        The hot reloader watches the models_dir for changes and automatically
        reloads affected models. Only starts if:
        - models_dir is set (not an empty registry)
        - enable_hot_reload was True at init
        - models_dir is a local path (not cloud URLs)
        """
        if not self._enable_hot_reload:
            logger.debug("Hot reload disabled")
            return

        if self._models_dir is None:
            logger.debug("No models_dir, skipping hot reload")
            return

        # Don't watch cloud URLs (s3://, gs://, abfs(s)://, oss://)
        if is_cloud_path(self._models_dir):
            logger.debug("Cloud models_dir, skipping hot reload (not supported)")
            return

        if self._hot_reloader is not None:
            logger.warning("Hot reloader already running")
            return

        self._hot_reloader = HotReloader(
            registry=self,
            models_dir=self._models_dir,
            device=self._device,
        )
        await self._hot_reloader.start()

    async def stop_hot_reload(self) -> None:
        """Stop the hot reloader."""
        if self._hot_reloader is None:
            return

        await self._hot_reloader.stop()
        self._hot_reloader = None

    async def _reap_exited_engines(self) -> None:
        """Unload every loaded model whose engine process has exited.

        The exit is recorded as a transient ``ENGINE`` failure, so the model
        reports ``failed`` with the exit code while the cooldown runs and the
        first request after it loads the model again. The attempt count is
        the number of consecutive exits, so an engine that dies after every
        load backs off and eventually fails permanently. Each model is
        claimed in the same step as its probe and unloaded through the
        ordinary drain-then-teardown path, one at a time, without holding
        ``_load_lock``.
        """
        for name in list(self._loaded):
            loaded = self._loaded.get(name)
            if loaded is None or name in self._unloading:
                continue
            exit_code = _engine_exit_code(loaded.adapter)
            if exit_code is None:
                continue
            info = self._memory_manager_for_model(name).get_model_info(name)
            stayed_up = info is not None and time.monotonic() - info.loaded_at >= _ENGINE_STABLE_UPTIME_S
            claimed = self._begin_unload(name)
            if claimed is None:
                continue
            exits = 1 if stayed_up else self._engine_exits.get(name, 0) + 1
            self._engine_exits[name] = exits
            error = EngineExitedError(f"Model '{name}' engine process exited with code {exit_code} after load")
            logger.error("%s; unloading it so the next request after the cooldown reloads it", error)
            self._record_load_failure(name, error, attempts=exits)
            try:
                await self._finish_unload(name, claimed, reason="other")
            except Exception:
                logger.exception("Unloading model '%s' after its engine exited failed", name)

    async def _memory_monitor_loop(self) -> None:
        """Reap exited engines, drop optional caches, then evict under pressure.

        Optional memory (CUDA graphs and similar) is released from loaded
        models that are actually holding some, least recently used first,
        before any model is unloaded. Adapters with nothing to drop are not
        locked. A busy model is skipped rather than draining its in-flight
        batches. A model is evicted only if pressure remains after those
        releases, and not in the middle of its batch. A release that times out
        is not itself a reason to unload, and a model whose release is still
        running is left resident so the monitor does not join that inference
        thread.
        """
        while self._monitor_running:
            try:
                await asyncio.sleep(self._memory_config.memory_check_interval_s)
                await self._reap_exited_engines()

                # Quick check without lock
                pressured_managers = [manager for manager in self._memory_managers.values() if manager.check_pressure()]
                if not pressured_managers:
                    continue

                # Pressure detected - release outside the lock, evict outside it.
                # Decide which model to unload under the lock.
                lock = self._get_load_lock()
                for manager in pressured_managers:
                    while True:
                        # Memory an in-flight unload is about to free may
                        # already resolve the pressure.
                        await self._wait_for_unloads()
                        if not manager.check_pressure():
                            break
                        # Adapters with nothing cached are not locked. A busy model is
                        # skipped instead of draining its in-flight batches.
                        await self._release_optional_memory_on(manager, exclude_name=None)
                        async with lock:
                            # Re-check under lock (may have resolved)
                            if not manager.check_pressure():
                                break
                            # Don't evict if only 1 model loaded - would cause immediate reload
                            if manager.loaded_model_count <= 1:
                                logger.debug(
                                    "Memory pressure detected on %s but only %d model loaded, skipping eviction",
                                    manager.device,
                                    manager.loaded_model_count,
                                )
                                break

                            # A timed-out release still holds the inference thread.
                            # Joining it from unload would pin the monitor, and
                            # the timeout itself is not a reason to unload.
                            lru_model = manager.get_lru_model(
                                exclude=self._pinned_models | self._optional_release_inflight()
                            )
                            if lru_model is None:
                                break

                            if lru_model not in self._loaded:
                                # Belt-and-braces ghost guard (see #1600): drop a
                                # stale MemoryManager entry with no ``_loaded``
                                # model instead of spinning on a no-op _do_unload.
                                logger.warning(
                                    "Memory monitor found ghost '%s' (not loaded); dropping stale entry",
                                    lru_model,
                                )
                                manager.unregister_model(lru_model)
                                continue

                            worker = self._loaded[lru_model].worker
                            if worker is not None and worker.has_batch_in_flight:
                                # The pressure may be this batch's own passing
                                # peak, and an unload would end its recovery
                                # from running out of memory. Look again at the
                                # next check.
                                break

                            stats = manager.get_stats()
                            logger.info(
                                "Memory monitor: %s pressure %.1f%% > %.1f%% threshold, evicting LRU model '%s'",
                                manager.device,
                                stats.usage_ratio * 100,
                                manager.pressure_threshold_pct,
                                lru_model,
                            )
                        await self._do_unload(lru_model, reason="memory_pressure")

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Error in memory monitor loop")

    # -------------------------------------------------------------------------
    # LoRA Management Methods
    # -------------------------------------------------------------------------

    def is_lora_loaded(self, model: str, lora: str) -> bool:
        """Check if a LoRA adapter is loaded for a model.

        Args:
            model: Model name.
            lora: LoRA adapter name/path.

        Returns:
            True if the LoRA is loaded and not currently loading.
        """
        loaded = self._loaded.get(model)
        if loaded is None:
            return False

        lora_state = loaded.loras.get(self._lora_source(loaded, lora))
        if lora_state is None:
            return False

        # LoRA exists and is not in loading state
        return not lora_state.loading and not lora_state.unloading

    def is_lora_loading(self, model: str, lora: str) -> bool:
        """Check if a LoRA adapter is currently being loaded.

        Args:
            model: Model name.
            lora: LoRA adapter name/path.

        Returns:
            True if the LoRA is in the process of loading.
        """
        loaded = self._loaded.get(model)
        if loaded is None:
            return False

        lora_state = loaded.loras.get(self._lora_source(loaded, lora))
        if lora_state is None:
            return False

        return lora_state.loading or lora_state.unloading

    def loaded_lora_names(self, model: str) -> list[str]:
        """Public served names currently ready on this worker; never expose source paths."""
        loaded = self._loaded.get(model)
        if loaded is None or loaded.lora_runtime is None or model in self._unloading:
            return []
        return [
            name
            for name, source in loaded.lora_runtime.aliases.items()
            if (state := loaded.loras.get(source)) is not None and not state.loading and not state.unloading
        ]

    @staticmethod
    def _lora_source(loaded: LoadedModel, name: str) -> str:
        runtime = loaded.lora_runtime
        return runtime.aliases.get(name, name) if runtime is not None else name

    def touch_lora_lru(self, model: str, lora: str, adapter: ModelAdapter) -> None:
        """Record a worker's successful selection without loading or reviving an adapter.

        Called synchronously on the registry's event loop before inference
        yields. The identity check excludes a worker from an old model load.
        Loading and eviction state transitions run on the same loop.
        """
        loaded = self._loaded.get(model)
        if loaded is None or loaded.adapter is not adapter or model in self._unloading:
            return
        source = self._lora_source(loaded, lora)
        state = loaded.loras.get(source)
        if state is not None and not state.loading and not state.unloading:
            loaded.loras.move_to_end(source)

    async def ensure_lora_loaded_async(self, model: str, lora: str) -> tuple[bool, bool]:
        """Ensure a LoRA adapter is loaded, triggering load if needed.

        This method is concurrency-safe - multiple requests for the same LoRA
        will not trigger duplicate loads.

        Args:
            model: Model name.
            lora: LoRA adapter name/path.

        Returns:
            Tuple of (is_ready, is_loading):
            - (True, False): LoRA is loaded and ready
            - (False, True): LoRA is loading, or its last load failed and a
              new one waits for the backoff; caller should retry after
              :meth:`lora_retry_after_s`
            - (False, False): LoRA load failed or not supported

        Raises:
            KeyError: If model not found or not loaded.
            LoraLoadFailedError: If its last load failed for a reason a retry
                does not fix, until the backoff allows another load.
            ValueError: If model doesn't support LoRA.
        """
        from sie_server.core.model_loader import LoadedLora

        if model not in self._configs:
            msg = _ERR_MODEL_NOT_FOUND.format(name=model)
            raise KeyError(msg)

        if model not in self._loaded:
            msg = _ERR_MODEL_NOT_LOADED.format(name=model)
            raise KeyError(msg)

        loaded_model = self._loaded[model]
        if model in self._unloading:
            return (False, True)
        adapter = loaded_model.adapter

        # One LoRA capability handle for the whole load path, in place of the
        # scattered supports_lora() / supports_hot_lora_reload() flag-checks.
        lora_cap = adapter.lora_capability()
        if lora_cap is None:
            msg = f"Model '{model}' cannot load a LoRA adapter at runtime"
            raise ValueError(msg)

        requested, lora = lora, self._lora_source(loaded_model, lora)
        declared = (
            set(loaded_model.lora_runtime.aliases.values())
            if loaded_model.lora_runtime is not None
            else loaded_model.config.lora_revisions()
        )
        if lora not in declared:
            msg = f"Model '{model}' does not declare this LoRA adapter"
            raise ValueError(msg)

        lora_state = loaded_model.loras.get(lora)
        if lora_state is not None and not lora_state.loading and not lora_state.unloading:
            loaded_model.loras.move_to_end(lora)
            return (True, False)

        # Get or create LoRA lock for this model
        lora_lock = loaded_model.get_lora_lock()

        async with lora_lock:
            # Check if already loaded
            lora_state = loaded_model.loras.get(lora)
            if lora_state is not None:
                if lora_state.loading or lora_state.unloading:
                    # Still loading - return loading status
                    return (False, True)
                # Already loaded
                # Touch to update LRU (move to end of OrderedDict)
                loaded_model.loras.move_to_end(lora)
                return (True, False)

            self._raise_if_lora_broken(loaded_model, model, requested)
            if self._lora_backoff_s(loaded_model, lora) is not None:
                return (False, True)

            # Loading placeholders reserve slots. Never evict one, or drop a
            # pinned startup adapter. A victim remains tracked until the
            # engine confirms removal; its replacement owns that one slot.
            victim: str | None = None
            occupied = sum(not state.unloading for state in loaded_model.loras.values())
            if occupied >= loaded_model.max_loras:
                victim = next(
                    (
                        name
                        for name, state in loaded_model.loras.items()
                        if not state.loading and not state.unloading and not state.pinned
                    ),
                    None,
                )
                if victim is None:
                    return (False, True)
                loaded_model.loras[victim].unloading = True

            # Not loaded - start loading
            logger.info("Starting LoRA load for model '%s': %s", model, lora)

            # Create placeholder with loading=True
            loaded_model.loras[lora] = LoadedLora(
                adapter_id=lora,
                loading=True,
            )

        # Load outside the lock if adapter supports hot reload
        if lora_cap.supports_hot_lora_reload():
            # Non-blocking load in background
            task = asyncio.create_task(
                self._load_lora(model, lora, loaded_model=loaded_model, victim=victim),
                name=f"lora-load-{model}-{lora}",
            )
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
            return (False, True)

        # Blocking load - load synchronously
        await self._load_lora(model, lora, loaded_model=loaded_model, victim=victim)
        self._raise_if_lora_broken(loaded_model, model, requested)
        return (self.is_lora_loaded(model, lora), self.lora_load_failed(model, lora))

    @staticmethod
    async def _settle_lora_step[T](step: Awaitable[T]) -> tuple[bool, T | None, BaseException | None]:
        """Wait for one LoRA load step to finish even if this task is cancelled.

        Fetch, eviction and attach run synchronous adapter work on an executor thread that keeps
        running after the awaiting coroutine is cancelled. Cleanup must wait for that step to end
        or it can race the step and act on stale registry state. Each step runs in its own
        shielded task: a cancellation of the caller is recorded here and the step is awaited to
        completion. Returns ``(cancelled, value, error)``.
        """
        task = asyncio.ensure_future(step)
        cancelled = False
        while True:
            try:
                return cancelled, await asyncio.shield(task), None
            except asyncio.CancelledError:
                if task.cancelled():
                    return cancelled, None, asyncio.CancelledError()
                cancelled = True
            except Exception as error:  # noqa: BLE001 - returned to the caller, which re-raises it
                return cancelled, None, error

    @staticmethod
    def _record_lora_failure(loaded_model: LoadedModel, lora: str, victim: str | None, error: Exception) -> None:
        # An uncertain backend mutation retains its reservation until reload.
        uncertain = isinstance(error, LoraStateUncertainError)
        if not uncertain or victim in loaded_model.loras:
            loaded_model.loras.pop(lora, None)
        if victim is not None and victim in loaded_model.loras:
            victim_state = loaded_model.loras[victim]
            victim_state.unloading = False
            victim_state.loading = uncertain
        previous = loaded_model.lora_failures.get(lora)
        attempts = previous.attempts + 1 if previous is not None else 1
        delay_s = min(_LORA_RETRY_BASE_S * 2 ** (attempts - 1), _LORA_RETRY_MAX_S)
        loaded_model.lora_failures[lora] = LoraLoadFailure(
            attempts=attempts,
            retry_at=time.monotonic() + delay_s,
            permanent_reason=permanent_lora_failure(error),
        )

    async def _cleanup_cancelled_lora_load(
        self,
        loaded_model: LoadedModel,
        model: str,
        lora: str,
        *,
        victim: str | None,
        victim_removed: bool,
        attached: bool,
        failure: Exception | None,
    ) -> None:
        """Release what a cancelled load reserved, once its running step has settled."""
        lora_cap = loaded_model.adapter.lora_capability()
        if attached and self._loaded.get(model) is loaded_model and model not in self._unloading:
            # The engine attached the adapter before cancellation. Remove it again so the engine
            # does not keep one the registry is about to drop.
            _, _, unload_error = await self._settle_lora_step(self._unload_lora(loaded_model, lora))
            if unload_error is None:
                attached = False
            else:
                logger.error(
                    "Could not unload LoRA '%s' for model '%s' after cancelling its load; "
                    "keeping its slot reserved until the model reloads",
                    lora,
                    model,
                    exc_info=unload_error,
                )
        if lora_cap is not None:
            with contextlib.suppress(Exception):
                lora_cap.discard_lora_source(lora)
        if self._loaded.get(model) is not loaded_model:
            return
        async with loaded_model.get_lora_lock():
            if attached:
                if victim is not None and victim_removed:
                    loaded_model.loras.pop(victim, None)
                lora_state = loaded_model.loras.get(lora)
                if lora_state is None:
                    loaded_model.loras[lora] = LoadedLora(adapter_id=lora, loading=True)
                else:
                    lora_state.loading = True
                    lora_state.unloading = False
                return
            if failure is not None:
                self._record_lora_failure(loaded_model, lora, victim, failure)
                return
            loaded_model.loras.pop(lora, None)
            if victim is not None:
                if victim_removed:
                    loaded_model.loras.pop(victim, None)
                elif (victim_state := loaded_model.loras.get(victim)) is not None:
                    victim_state.unloading = False

    async def _load_lora(
        self, model: str, lora: str, *, loaded_model: LoadedModel | None = None, victim: str | None = None
    ) -> None:
        """Load a LoRA adapter and record it, or drop its placeholder and back off when the load fails.

        A hot-reload adapter fetches the LoRA's files outside inference and
        attaches them while no batch of the model is in flight. A LoRA
        evicted while it was loading is unloaded again as soon as its load
        finishes, so the adapter never holds one the registry does not track.

        Args:
            model: Model name.
            lora: LoRA adapter name/path.
        """
        loaded_model = loaded_model or self._loaded.get(model)
        if loaded_model is None:
            logger.warning("Model '%s' unloaded during LoRA load", model)
            return

        victim_removed = False
        attached = False
        failure: Exception | None = None
        try:
            lora_cap = loaded_model.adapter.lora_capability()
            if lora_cap is None:
                msg = f"Model '{model}' does not support LoRA"
                raise ValueError(msg)
            # Config-pinned revision (#2113): an on-demand load of a
            # profile-declared LoRA (e.g. a reload after LRU eviction) must
            # honor the same pin the preload used, or eviction would silently
            # reintroduce the drift the pin exists to prevent.
            revision = loaded_model.config.lora_revisions().get(lora)
            if lora_cap.supports_hot_lora_reload():
                cancelled, source, error = await self._settle_lora_step(
                    asyncio.get_running_loop().run_in_executor(
                        None, functools.partial(lora_cap.fetch_lora, lora, revision)
                    )
                )
                if cancelled:
                    if isinstance(error, Exception):
                        failure = error
                    raise asyncio.CancelledError
                if error is not None:
                    raise error
                attach = functools.partial(lora_cap.load_lora, lora, revision=revision, source=source)
            else:
                attach = functools.partial(lora_cap.load_lora, lora, revision=revision)
            if self._loaded.get(model) is not loaded_model or model in self._unloading:
                lora_cap.discard_lora_source(lora)
                return

            if victim is not None:
                cancelled, _, error = await self._settle_lora_step(self._unload_lora(loaded_model, victim, model=model))
                if error is None:
                    victim_removed = True
                if cancelled:
                    if isinstance(error, Exception):
                        failure = error
                    raise asyncio.CancelledError
                if error is not None:
                    raise error
                async with loaded_model.get_lora_lock():
                    loaded_model.loras.pop(victim, None)

            def attach_current() -> int:
                if self._loaded.get(model) is not loaded_model or model in self._unloading:
                    raise RuntimeError("Model unloaded before LoRA attach")
                return attach()

            cancelled, memory_bytes, error = await self._settle_lora_step(
                self._run_lora_mutation(loaded_model, attach_current)
            )
            if error is None:
                attached = True
            if cancelled:
                if isinstance(error, Exception):
                    failure = error
                raise asyncio.CancelledError
            if error is not None:
                raise error
            if memory_bytes is None:
                raise RuntimeError("LoRA attach finished without a memory result")

            async with loaded_model.get_lora_lock():
                if self._loaded.get(model) is not loaded_model or model in self._unloading:
                    return
                loaded_model.lora_failures.pop(lora, None)
                lora_state = loaded_model.loras.get(lora)
                if lora_state is None:
                    logger.info("LoRA '%s' for model '%s' was evicted while it loaded", lora, model)
                    cancelled, _, unload_error = await self._settle_lora_step(self._unload_lora(loaded_model, lora))
                    if unload_error is None:
                        attached = False
                    if cancelled:
                        raise asyncio.CancelledError
                    if unload_error is not None:
                        raise unload_error
                    return
                lora_state.loading = False
                lora_state.memory_bytes = memory_bytes
                logger.info(
                    "LoRA '%s' loaded for model '%s' (%.2f MB)",
                    lora,
                    model,
                    memory_bytes / 1024 / 1024,
                )

        except asyncio.CancelledError:
            # A cancelled load must settle its running step, then release the staged source and
            # the reservations it took, before propagating. Leaving the placeholder behind would
            # make every later request wait for a load that is gone.
            try:
                await self._cleanup_cancelled_lora_load(
                    loaded_model,
                    model,
                    lora,
                    victim=victim,
                    victim_removed=victim_removed,
                    attached=attached,
                    failure=failure,
                )
            except Exception:
                logger.exception("Error cleaning up cancelled LoRA load for model '%s': %s", model, lora)
            raise
        except Exception as error:
            logger.exception("Error loading LoRA '%s' for model '%s'", lora, model)
            if (capability := loaded_model.adapter.lora_capability()) is not None:
                capability.discard_lora_source(lora)
            # Never mutate a newly loaded incarnation of the same model.
            if self._loaded.get(model) is loaded_model:
                self._record_lora_failure(loaded_model, lora, victim, error)

    @staticmethod
    def _lora_backoff_s(loaded_model: LoadedModel, lora: str) -> int | None:
        failure = loaded_model.lora_failures.get(lora)
        if failure is None:
            return None
        remaining = failure.retry_at - time.monotonic()
        return math.ceil(remaining) if remaining > 0 else None

    @classmethod
    def _raise_if_lora_broken(cls, loaded_model: LoadedModel, model: str, lora: str) -> None:
        """Raise while ``lora``'s last load failed for good and its backoff has not passed.

        The next load after the backoff picks up an adapter that was fixed or
        published since, without reloading the model.
        """
        source = cls._lora_source(loaded_model, lora)
        failure = loaded_model.lora_failures.get(source)
        if failure is None or failure.permanent_reason is None or cls._lora_backoff_s(loaded_model, source) is None:
            return
        raise LoraLoadFailedError(lora, model=model, reason=failure.permanent_reason)

    def lora_retry_after_s(self, model: str, lora: str) -> int:
        """Seconds a caller should wait before asking for ``lora`` again: the rest of a failed load's backoff, else 1."""
        loaded_model = self._loaded.get(model)
        if loaded_model is not None:
            lora = self._lora_source(loaded_model, lora)
        backoff = self._lora_backoff_s(loaded_model, lora) if loaded_model is not None else None
        return backoff if backoff is not None else 1

    def lora_load_failed(self, model: str, lora: str) -> bool:
        """True while ``lora``'s last load failed and the next one waits for the backoff."""
        loaded_model = self._loaded.get(model)
        if loaded_model is not None:
            lora = self._lora_source(loaded_model, lora)
        return loaded_model is not None and self._lora_backoff_s(loaded_model, lora) is not None

    def request_lora_load(self, model: str, lora: str) -> int | None:
        """Start loading a declared LoRA that a batch found absent.

        Called by the worker, which holds its dispatch lock, so the load runs
        as a background task. Returns the seconds the caller should wait
        before retrying, or ``None`` when no load can make ``lora`` available:
        the model is not loaded, does not support LoRA, or does not declare
        ``lora`` as a LoRA to load.

        Raises:
            LoraLoadFailedError: As :meth:`ensure_lora_loaded_async`.
        """
        requested = lora
        loaded_model = self._loaded.get(model)
        if loaded_model is not None:
            lora = self._lora_source(loaded_model, lora)
        if (
            loaded_model is None
            or loaded_model.adapter.lora_capability() is None
            or lora
            not in (
                set(loaded_model.lora_runtime.aliases.values())
                if loaded_model.lora_runtime is not None
                else loaded_model.config.lora_revisions()
            )
        ):
            return None
        self._raise_if_lora_broken(loaded_model, model, requested)
        lora_state = loaded_model.loras.get(lora)
        if lora_state is not None and not lora_state.loading and not lora_state.unloading:
            loaded_model.loras.pop(lora)
        task = asyncio.create_task(self._ensure_lora_quietly(model, lora), name=f"lora-request-{model}-{lora}")
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return self.lora_retry_after_s(model, lora)

    async def _ensure_lora_quietly(self, model: str, lora: str) -> None:
        try:
            await self.ensure_lora_loaded_async(model, lora)
        except Exception:
            logger.exception("Error starting LoRA load for model '%s': %s", model, lora)

    async def _unload_lora(self, loaded_model: LoadedModel, lora: str, *, model: str | None = None) -> None:
        lora_cap = loaded_model.adapter.lora_capability()
        if lora_cap is None:
            return

        def unload_current() -> None:
            if model is not None and (self._loaded.get(model) is not loaded_model or model in self._unloading):
                raise RuntimeError("Model unloaded before LoRA eviction")
            lora_cap.unload_lora(lora)

        await self._run_lora_mutation(loaded_model, unload_current)

    @staticmethod
    async def _run_lora_mutation[T](loaded_model: LoadedModel, mutation: Callable[[], T]) -> T:
        """Run a LoRA load or unload where no batch of the model can observe it half done."""
        if loaded_model.worker is None:
            return await asyncio.get_running_loop().run_in_executor(None, mutation)
        return await loaded_model.worker.run_adapter_mutation(mutation)
