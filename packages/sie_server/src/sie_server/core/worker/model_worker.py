"""Model worker for async request handling with dynamic batching.

The ModelWorker manages a single model's inference pipeline:
1. Accepts tokenized requests via submit()
2. Batches requests using BatchFormer
3. Runs inference on batches via operation handlers
4. Fans out results to waiting futures

Architecture:
- ModelWorker: Manages lifecycle, batching, FCFS scheduling, stats
- OperationHandler: Abstract interface for operation-specific logic
- EncodeHandler, ExtractHandler, ScoreHandler: Concrete implementations
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from sie_server.adapters.base import released_bytes
from sie_server.adapters.lora import LoraCapability, LoraUnavailableError
from sie_server.core.adaptive_batching import (
    AdaptiveBatchController,
    AdaptiveBatchState,
    BatchEfficiencyTracker,
    LatencyTracker,
)
from sie_server.core.batcher import BatchConfig, BatchFormer, FormattedBatch, HasCost
from sie_server.core.progress_batcher import ProgressBatchFormer
from sie_server.core.timing import RequestTiming
from sie_server.core.worker.handlers import EncodeHandler, ExtractHandler, OperationHandler, ScoreHandler
from sie_server.core.worker.oom_recovery import BatchExecutor, RegistryCallbacks
from sie_server.core.worker.types import (
    LoraLoadFailedError,
    LoraNotReadyError,
    QueueFullError,
    RequestMetadata,
    WorkerConfig,
    WorkerDrainedError,
    WorkerResult,
    WorkerStats,
)
from sie_server.observability.worker_telemetry import worker_telemetry, worker_telemetry_enabled
from sie_server.types.inputs import InvalidInputError, LoraSelectionError

if TYPE_CHECKING:
    from sie_server.adapters.base import ModelAdapter
    from sie_server.core.postprocessor_registry import PostprocessorRegistry
    from sie_server.types.inputs import Item

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PreformedExtractRequest:
    prepared_items: Sequence[HasCost]
    items: list[Item]
    labels: list[str] | None = None
    output_schema: dict[str, Any] | None = None
    instruction: str | None = None
    options: dict[str, Any] | None = None
    request_id: str | None = None
    timing: RequestTiming | None = None


@dataclass(frozen=True, slots=True)
class PreformedScoreRequest:
    prepared_items: Sequence[HasCost]
    query: Item
    items: list[Item]
    instruction: str | None = None
    options: dict[str, Any] | None = None
    request_id: str | None = None
    timing: RequestTiming | None = None


@dataclass(slots=True)
class _InFlightBatch:
    """A batch that has left its batcher but has not yet completed.

    Between extraction and completion the batch's metadata lives only in
    ``_process_batch``'s locals, so ``BatchFormer.drain_pending()`` cannot
    see it and ``stop()``'s drain would miss it. This registration is the
    handle that makes it reachable.

    ``owner`` is the task running the dispatch. It is what distinguishes a
    batch nothing will ever finish from one that is merely still running:
    the sidecar's pre-formed path dispatches from a request task of its
    own, concurrently with (and unaffected by) a ``stop()`` on the engine
    loop, and failing *its* futures would be collateral damage.
    """

    token: int
    metadata: list[RequestMetadata]
    owner: asyncio.Task[Any] | None
    orphaned: bool = False

    def is_abandoned(self) -> bool:
        """True when no dispatch will ever complete these futures."""
        if self.orphaned:
            return True
        owner = self.owner
        # ``cancelling() > 0`` covers the window where ``stop()`` has
        # cancelled the process task but the cancellation has not finished
        # unwinding — reachable because ``_do_unload`` runs ``stop()`` under
        # ``asyncio.wait_for``, whose timeout can fire first.
        return owner is None or owner.done() or owner.cancelling() > 0


def _has_releasable_memory(adapter: object) -> bool:
    """Lock-free adapter predicate. False when release would free nothing."""
    predicate = getattr(adapter, "has_releasable_memory", None)
    if not callable(predicate):
        return False
    try:
        return bool(predicate())
    except Exception:
        logger.exception("has_releasable_memory failed; treating the adapter as holding nothing")
        return False


def _optional_memory_release_hook(adapter: object) -> Callable[[], int] | None:
    """Bound ``release_optional_memory``, or None when the adapter has none.

    Duck-typed adapters are not all ``ModelAdapter`` subclasses. A missing
    hook means there is nothing to release, and callers must not call it.
    """
    hook = getattr(adapter, "release_optional_memory", None)
    if not callable(hook):
        return None
    return cast("Callable[[], int]", hook)


def _lock_can_acquire_now(lock: asyncio.Lock) -> bool:
    """Whether ``await lock.acquire()`` would return without suspending.

    ``Lock.locked()`` is false in the window after ``release()`` where a
    waiter has been woken but has not resumed and taken the lock.
    ``acquire()`` still waits behind that waiter. asyncio has no public
    try-acquire; this matches the fast path in CPython's ``Lock.acquire``.
    """
    if lock.locked():
        return False
    waiters = getattr(lock, "_waiters", None)
    return waiters is None or all(waiter.cancelled() for waiter in waiters)


def _slots_can_acquire_all(slots: asyncio.Semaphore, needed: int) -> bool:
    """Whether ``needed`` semaphore permits can be taken without suspending.

    ``Semaphore.locked()`` is true when the value is zero or a waiter is
    queued, so it does not say that every permit is free. A positive value
    with a waiter still blocks in ``acquire``.
    """
    waiters = getattr(slots, "_waiters", None)
    if waiters and any(not waiter.cancelled() for waiter in waiters):
        return False
    available = getattr(slots, "_value", None)
    return isinstance(available, int) and not isinstance(available, bool) and available >= needed


def _lora_capability(adapter: object) -> LoraCapability | None:
    """The adapter's LoRA capability, or ``None`` without LoRA support. See ``ModelAdapter.lora_capability``."""
    accessor = getattr(adapter, "lora_capability", None)
    return accessor() if callable(accessor) else None


def _per_request_lora_limit(adapter: object) -> int | None:
    """Distinct LoRAs one batch may mix when ``adapter`` selects LoRA per request, else ``None``.

    ``None`` also for an adapter without LoRA support. See
    ``LoraCapability.max_loras_per_batch``.
    """
    capability = _lora_capability(adapter)
    if capability is None:
        return None
    limit = capability.max_loras_per_batch()
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        return None
    return limit


def _lora_is_adapter_global(adapter: object) -> bool:
    return _lora_capability(adapter) is not None and _per_request_lora_limit(adapter) is None


def _requested_loras(batch: FormattedBatch[HasCost, RequestMetadata]) -> list[str]:
    """Distinct LoRAs the batch's requests select in ``options["lora"]``, in order of first use."""
    names: dict[str, None] = {}
    for metadata in batch.metadata:
        name = metadata.options.get("lora") if metadata.options else None
        if isinstance(name, str):
            names[name] = None
    return list(names)


def _extract_groups_share_one_call(adapter: object) -> bool:
    declared = getattr(adapter, "extract_groups_share_one_call", None)
    try:
        return callable(declared) and declared() is True
    except Exception:  # noqa: BLE001 - a broken hint keeps priming off
        return False


def _dispatch_width(adapter: object) -> int:
    """Batches a worker may run at once through ``adapter`` (see ``BaseAdapter``)."""
    declared = getattr(adapter, "max_concurrent_dispatch", None)
    if not callable(declared) or _lora_is_adapter_global(adapter):
        return 1
    try:
        width = int(declared())
    except (TypeError, ValueError):
        return 1
    return max(1, width)


async def _yield_ready_callbacks() -> None:
    """Let ready producer callbacks schedule submissions before the idle recheck.

    Completing a Future queues this task behind work those callbacks create.
    This is one scheduling checkpoint, not a drain of all incoming work: later
    network arrivals or unfinished preparation may still miss the batch.
    """
    loop = asyncio.get_running_loop()
    ready: asyncio.Future[None] = loop.create_future()

    def wake() -> None:
        if not ready.done():
            ready.set_result(None)

    handle = loop.call_soon(wake)
    try:
        await ready
    finally:
        handle.cancel()


class ModelWorker:
    """Worker that batches and processes inference requests for a single model.

    Thread-safe for async use. Multiple coroutines can submit requests
    concurrently, and they will be batched together for efficient GPU
    utilization.

    Operation-specific logic is delegated to injected handlers:
    - EncodeHandler: Embedding generation
    - ExtractHandler: Entity extraction
    - ScoreHandler: Reranking/scoring

    Usage:
        worker = ModelWorker(adapter, config)
        await worker.start()

        # Submit requests (returns immediately)
        future = await worker.submit(prepared_items, items, output_types)

        # Wait for result
        results = await future

        # Shutdown
        await worker.stop()
    """

    def __init__(
        self,
        adapter: ModelAdapter,
        config: WorkerConfig | None = None,
        *,
        model_name: str | None = None,
        postprocessor_registry: PostprocessorRegistry | None = None,
        handlers: dict[str, OperationHandler[Any]] | None = None,
        registry_callbacks: RegistryCallbacks | None = None,
    ) -> None:
        """Initialize the model worker.

        Args:
            adapter: The model adapter to use for inference.
            config: Worker configuration. Uses defaults if not provided.
            model_name: Name of the model (for postprocessor lookup).
            postprocessor_registry: Registry for postprocessors (optional).
            handlers: Optional dict of operation handlers for dependency injection.
                      Defaults to standard handlers if not provided.
            registry_callbacks: Slim callback protocol used by reactive OOM
                recovery to evict cold models from sibling workers. Optional —
                when None, the EVICT_LRU strategy is a no-op (the rest of
                recovery still works).
        """
        self._adapter = adapter
        self._config = config or WorkerConfig()
        self._model_name = model_name
        self._postprocessor_registry = postprocessor_registry
        self._registry_callbacks = registry_callbacks
        # Task-restricted adapters opt in explicitly. Cache the bound method
        # once; ordinary adapters (including dynamic test doubles) have no
        # admission callback, and score/encode never consult this hook.
        declared_admission = getattr(type(adapter), "validate_extract_request", None)
        self._extract_admission: Callable[..., None] | None = (
            getattr(adapter, "validate_extract_request", None) if callable(declared_admission) else None
        )

        # Protect adapter-global state, especially active LoRA selection,
        # across the direct HTTP batcher and the sidecar IPC pre-formed batch
        # entrypoints. The inference executor serialises GPU work, but LoRA
        # selection happens on the event-loop thread immediately before
        # dispatch, so the set_lora -> forward pair must be atomic.
        self._adapter_dispatch_lock = asyncio.Lock()

        # Set when the adapter selects LoRA per request: each call carries
        # its own selection, so set_active_lora only checks that a batch's
        # LoRA can be selected and no LoRA state needs the dispatch lock.
        self._max_loras_per_batch = _per_request_lora_limit(adapter)

        # Batches this worker may run at once. 1 (the default) is the classic
        # single-batch dispatch. An adapter that fronts an out-of-process engine
        # with its own continuous batching may declare more, so one batch
        # waiting on its longest sequence does not hold back the queue behind
        # it. Never while LoRA selection is adapter-global state.
        self._dispatch_width = _dispatch_width(adapter)
        self._dispatch_slots = asyncio.Semaphore(self._dispatch_width)
        self._dispatch_tasks: set[asyncio.Task[None]] = set()

        self._eager_forwards_reported = 0

        # Initialize operation handlers (dependency injection point)
        if handlers is not None:
            self._handlers: dict[str, OperationHandler[Any]] = handlers
        else:
            self._handlers = {
                "encode": EncodeHandler(model_name, postprocessor_registry),
                "extract": ExtractHandler(),
                "score": ScoreHandler(),
            }

        # Batch config used for all batchers
        self._batch_config = BatchConfig(
            max_batch_tokens=self._config.max_batch_tokens,
            max_batch_requests=self._config.max_batch_requests,
            max_batch_wait_ms=self._config.max_batch_wait_ms,
            coalesce_ms=self._config.coalesce_ms,
            coalesce_ratio=self._config.coalesce_ratio,
        )

        # Per-LoRA batchers: None = base model, "lora-name" = specific LoRA.
        # Each LoRA gets its own batcher for FCFS fairness on the direct
        # Python HTTP path; with a dispatch width above 1 their batches run
        # side by side, so an engine that selects LoRA per request mixes them.
        # Sidecar IPC uses submit_preformed* below and bypasses these batchers
        # explicitly.
        self._batcher_type = ProgressBatchFormer if self._config.bounded_batch_progress else BatchFormer
        self._batchers: dict[str | None, BatchFormer[HasCost, RequestMetadata]] = {
            None: self._batcher_type(self._batch_config)
        }

        # Thread pool for running inference (doesn't block event loop)
        self._inference_executor = ThreadPoolExecutor(
            # One thread serialises in-process GPU work; an engine-backed
            # adapter that allows concurrent dispatch gets one per batch.
            max_workers=self._dispatch_width,
            thread_name_prefix="inference",
        )

        # Adaptive batching controller (optional, off by default). It belongs
        # to the direct Python HTTP path; sidecar IPC bypasses the process
        # loop through submit_preformed* and therefore never steps this
        # controller.
        ab = self._config.adaptive_batching
        if ab.enabled:
            self._latency_tracker: LatencyTracker | None = LatencyTracker(
                window_size=ab.window_size,
            )
            self._efficiency_tracker: BatchEfficiencyTracker | None = BatchEfficiencyTracker()
            # min_batch_cost is a *floor* on how small the cost knob can get,
            # not a ceiling. The old value of min(256, max_batch_tokens) was
            # effectively always 256, which lets the PI loop shrink each
            # batch down to a single item whenever p50 stays above target —
            # and under scale-out load (queue latency >> target) p50 *always*
            # stays above target, so cost collapses to 256 and the GPU runs
            # 1-item forwards at ~30k tok/s/pod. Instead, anchor the floor
            # to a quarter of max_batch_tokens so even a fully-collapsed
            # knob still packs ~10 items per forward on the default gte
            # (16384 / 4 = 4096 tokens ≈ 10 items of ~400 tokens each).
            # For tiny max_batch_tokens (<1024), keep the legacy 256 floor
            # so adapters with genuinely small budgets aren't forced above
            # their configured ceiling. See
            # packages/sie_server_sidecar/docs/architecture-guide.md for
            # the related queue-mode regression guard.
            cost_floor = max(256, self._config.max_batch_tokens // 4)
            cost_floor = min(cost_floor, self._config.max_batch_tokens)
            self._adaptive_controller: AdaptiveBatchController | None = AdaptiveBatchController(
                target_p50_ms=ab.target_p50_ms,
                calibration_multiplier=ab.calibration_multiplier,
                min_target_p50_ms=ab.min_target_p50_ms,
                max_target_p50_ms=ab.max_target_p50_ms,
                min_wait_ms=ab.min_wait_ms,
                max_wait_ms=ab.max_wait_ms,
                min_batch_cost=cost_floor,
                max_batch_cost=max(cost_floor, self._config.max_batch_tokens * 4),
                gain=ab.gain,
                integral_gain=ab.integral_gain,
                cost_gain=ab.gain * 0.5,  # cost knob is more conservative
                update_interval=ab.update_interval,
                starvation_recovery_enabled=ab.starvation_recovery_enabled,
                starvation_window=ab.starvation_window,
                starvation_batch_size=ab.starvation_batch_size,
                _current_wait_ms=self._config.max_batch_wait_ms,
                _current_batch_cost=self._config.max_batch_tokens,
            )
        else:
            self._latency_tracker = None
            self._efficiency_tracker = None
            self._adaptive_controller = None

        # Background task and control
        self._running = False
        self._stopping = False  # True once stop() has begun
        self._process_task: asyncio.Task[None] | None = None
        self._work_available = asyncio.Event()
        self._stats = WorkerStats()

        # Batches currently between "extracted from a batcher" and
        # "futures completed". See ``_InFlightBatch``.
        self._in_flight: dict[int, _InFlightBatch] = {}
        self._in_flight_seq = 0

        # Reactive OOM recovery — wraps the per-config-group dispatch. The
        # per-group dispatch closure is built inside ``_process_batch`` (it
        # captures the config_key); the executor itself is constructed once.
        self._batch_executor = BatchExecutor(
            model_name=model_name or "unknown",
            registry=self._registry_callbacks,
            config=self._config.oom_recovery,
            stats=self._stats.oom_recoveries,
            # Recovery already holds the dispatch lock (or the forward that
            # just failed has left the inference thread idle), so the adapter
            # method itself is the right call — re-entering release_optional_memory()
            # here would wait on that same lock. No hook means nothing to release.
            release_optional_memory=_optional_memory_release_hook(adapter),
        )

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def adapter(self) -> ModelAdapter:
        """Return the model adapter."""
        return self._adapter

    @property
    def config(self) -> WorkerConfig:
        """Return the worker configuration."""
        return self._config

    @property
    def dispatch_width(self) -> int:
        """Return how many batches this worker runs through its adapter at once."""
        return self._dispatch_width

    @property
    def max_loras_per_batch(self) -> int | None:
        """Distinct LoRAs one batch may mix, or ``None`` when every batch carries one LoRA."""
        return self._max_loras_per_batch

    @property
    def stats(self) -> WorkerStats:
        """Return current worker statistics."""
        return self._stats

    @property
    def is_running(self) -> bool:
        """Return True if worker is running."""
        return self._running

    @property
    def pending_count(self) -> int:
        """Return number of pending requests across all batchers."""
        return sum(b.pending_count for b in self._batchers.values())

    def get_adaptive_state(self) -> AdaptiveBatchState | None:
        """Return immutable snapshot of adaptive controller state, or None if disabled."""
        if self._adaptive_controller is None:
            return None
        observed = self._latency_tracker.p50() if self._latency_tracker else None
        fill = self._efficiency_tracker.mean_fill_ratio() if self._efficiency_tracker else None
        return self._adaptive_controller.snapshot(observed_p50_ms=observed, fill_ratio=fill)

    @property
    def pending_tokens(self) -> int:
        """Return total tokens in pending requests across all batchers."""
        return sum(b.pending_tokens for b in self._batchers.values())

    # =========================================================================
    # Lifecycle Management
    # =========================================================================

    async def start(self) -> None:
        """Mark the worker ready to accept requests.

        Should be called before submitting requests.
        Set SIE_INSTRUMENTATION=1 to enable detailed batch statistics.

        The direct HTTP batching loop starts lazily on the first normal
        ``submit*`` call. Sidecar IPC calls use ``submit_preformed*`` and do
        not need a Python batch loop.
        """
        if self._running:
            return

        # Enable instrumentation if configured or env var is set
        env_instrumentation = os.environ.get("SIE_INSTRUMENTATION", "").lower() in ("1", "true", "yes")
        if self._config.instrumentation or env_instrumentation:
            self._stats.enable_instrumentation()
            logger.info("ModelWorker instrumentation enabled")

        self._running = True
        if self._adaptive_controller is not None:
            target_str = (
                f"{self._adaptive_controller.target_p50_ms:.0f}ms"
                if self._adaptive_controller.target_p50_ms is not None
                else "auto-calibrate"
            )
            logger.info(
                "ModelWorker started (adaptive batching: target_p50=%s, gain=%.2f, "
                "integral_gain=%.3f, wait=[%.1f, %.1f]ms, cost=[%d, %d])",
                target_str,
                self._adaptive_controller.gain,
                self._adaptive_controller.integral_gain,
                self._adaptive_controller.min_wait_ms,
                self._adaptive_controller.max_wait_ms,
                self._adaptive_controller.min_batch_cost,
                self._adaptive_controller.max_batch_cost,
            )
        else:
            logger.info("ModelWorker started")

    async def stop(self) -> None:
        """Stop the background processing task.

        Cancels the batch-processing loop, then fails every request the
        worker still owes an answer — both work still queued in a batcher
        and the batch that was in flight when the cancellation landed — so
        each awaiter gets a fast retryable error instead of hanging on a
        promise nothing will ever keep (see ``_fail_queued_requests``).

        The executor join at the end is a *blocking* wait on the inference
        thread. It runs off the event loop (see
        ``_join_inference_executor``) so an eviction cannot stall unrelated
        coroutines — health probes included.
        """
        if not self._running:
            return

        self._running = False
        self._stopping = True
        self._work_available.set()

        try:
            if self._process_task is not None:
                self._process_task.cancel()
                # The ``await`` is for its side effect: it lets the
                # cancellation we just requested finish unwinding — which is
                # what marks the in-flight batch orphaned — before teardown
                # continues. ``suppress`` is deliberately broad. Re-raising a
                # drain-timeout cancellation from here would skip the
                # executor join and let ``_do_unload`` free VRAM under a live
                # forward pass; see ``_join_inference_executor``.
                with contextlib.suppress(asyncio.CancelledError):
                    await self._process_task
                self._process_task = None
            # Concurrent dispatches unwind the same way the loop's own batch
            # does: cancellation marks each in-flight batch orphaned, and the
            # drain below fails its futures.
            dispatches = list(self._dispatch_tasks)
            for task in dispatches:
                task.cancel()
            for task in dispatches:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        finally:
            # ``finally``, and before the executor join, for two reasons.
            # The await above is a cancellation point: ``_do_unload`` runs
            # ``stop()`` under ``asyncio.wait_for``, so a drain-timeout
            # cancellation lands here as a ``CancelledError`` — a
            # ``BaseException`` that no ``except Exception`` on the way out
            # would catch. And the join below still waits for the inference
            # thread, so draining after it would make every awaiter wait out
            # a join it was never going to benefit from.
            self._fail_queued_requests()

        await self._join_inference_executor()
        logger.info(
            "ModelWorker stopped (batches=%d, items=%d, tokens=%d)",
            self._stats.batches_processed,
            self._stats.items_processed,
            self._stats.total_tokens_processed,
        )

    async def _join_inference_executor(self) -> None:
        """Shut the inference pool down, waiting for its thread off-loop.

        ``ThreadPoolExecutor.shutdown(wait=True)`` is a thread join. Called
        directly it blocks the event loop for as long as the in-flight
        forward pass takes, so *every* coroutine stops — health probes,
        in-flight responses on other models, the metrics endpoint — not just
        the model being evicted (design proposal
        ``settlement-and-queue-scalability.md``, B6 part one).

        Two steps, deliberately:

        - ``shutdown(wait=False)`` first. It returns immediately and is the
          part that actually matters for correctness: the pool stops
          accepting new work right away, even if the join below never
          completes.
        - the join itself on a worker thread. ``shutdown`` is idempotent, so
          calling it twice is safe.

        The join is shielded, and re-awaited if we are cancelled. Moving it
        off the loop must not also make it *skippable*: ``_do_unload`` calls
        ``adapter.unload()`` right after ``stop()`` returns, and that frees
        VRAM. A synchronous join could never be interrupted, so teardown was
        ordered strictly after the last forward pass by construction; an
        unshielded ``await`` would hand that guarantee back, letting a
        drain-timeout cancellation start freeing device memory while the
        inference thread is still inside a forward pass. The shield keeps
        the ordering the blocking version gave for free.

        Consequently this join is *not* bounded by ``drain_timeout_s``, by
        design. Bounding it would mean tearing the adapter down underneath
        running GPU work, which is a worse failure than a slow unload.
        """
        self._inference_executor.shutdown(wait=False)
        loop = asyncio.get_running_loop()
        join = loop.run_in_executor(None, functools.partial(self._inference_executor.shutdown, wait=True))
        try:
            await asyncio.shield(join)
        except asyncio.CancelledError:
            with contextlib.suppress(BaseException):
                await asyncio.shield(join)
            raise

    @property
    def has_batch_in_flight(self) -> bool:
        """Whether a batch is running, or recovering from running out of memory."""
        return bool(self._in_flight)

    async def release_optional_memory(self) -> int:
        """Drop optional device memory on an inference thread.

        Returns before taking the dispatch lock when the adapter has nothing
        to release, so a no-op adapter is never locked on a monitor tick.
        Serialized with forwards once a release does run: the adapter dispatch
        lock when one batch runs at a time, and every dispatch slot when
        several do. Never waits. A busy model is skipped, so a caller that
        already holds another model's lock cannot deadlock against this one,
        and the memory monitor is not stalled behind an in-flight batch.

        Returns:
            Best-effort bytes released, or 0 when there is nothing to drop,
            the worker is busy, or the executor has shut down.
        """
        if not _has_releasable_memory(self._adapter):
            return 0
        if self._dispatch_width > 1:
            return await self._release_optional_memory_with_slots()
        if not _lock_can_acquire_now(self._adapter_dispatch_lock):
            return 0
        await self._adapter_dispatch_lock.acquire()
        try:
            return await self._invoke_release_optional_memory()
        finally:
            self._adapter_dispatch_lock.release()

    async def run_adapter_mutation[T](self, mutation: Callable[[], T]) -> T:
        """Run ``mutation`` while no batch is in flight, on the inference thread while the worker runs.

        For changes to adapter state that a forward reads, such as loading or
        unloading a LoRA: the dispatch lock keeps them out of the span between
        ``set_active_lora`` and the end of the batch that follows it. A
        concurrent dispatch takes no such lock, so an adapter that selects LoRA
        per request keeps a LoRA in use resident itself while a mutation runs.
        A stopped worker has shut its inference executor down, so the mutation
        runs on the default executor instead.
        """
        async with self._adapter_dispatch_lock:
            executor = self._inference_executor if self._running else None
            return await asyncio.get_running_loop().run_in_executor(executor, mutation)

    async def _release_optional_memory_with_slots(self) -> int:
        if not _slots_can_acquire_all(self._dispatch_slots, self._dispatch_width):
            return 0
        acquired = 0
        try:
            for _ in range(self._dispatch_width):
                await self._dispatch_slots.acquire()
                acquired += 1
            return await self._invoke_release_optional_memory()
        finally:
            for _ in range(acquired):
                self._dispatch_slots.release()

    async def _invoke_release_optional_memory(self) -> int:
        hook = _optional_memory_release_hook(self._adapter)
        if hook is None:
            return 0
        loop = asyncio.get_running_loop()
        try:
            released = await loop.run_in_executor(
                self._inference_executor,
                hook,
            )
        except RuntimeError as exc:
            if "shutdown" not in str(exc).lower():
                raise
            logger.warning(
                "Skipping optional-memory release for %s; inference executor is shut down",
                self._model_name,
            )
            return 0
        return released_bytes(released)

    def _fail_queued_requests(self) -> int:
        """Fail every request the worker still owes an answer. Returns the count.

        Two populations, both unreachable by the paths that normally
        complete a future with an exception (the malformed-preformed-request
        path, the per-batch error fan-out and OOM recovery all sit
        downstream of a batch that was actually dispatched):

        - **Queued.** Work still sitting in a ``BatchFormer``. ``stop()``
          cancels the loop before it is ever selected. Every batcher is
          drained, not just the base-model one — each LoRA holds its own
          queue.
        - **In flight.** A batch already extracted from its batcher when the
          cancellation arrived. Its metadata lives only in
          ``_process_batch``'s locals, and ``CancelledError`` is a
          ``BaseException`` that unwinds straight past the ``except
          Exception`` fan-out, so those futures were left unbroken too.
          ``_process_batch`` hands ownership over by leaving its
          registration in ``_in_flight``.

        The awaiter would otherwise block until an outer timeout fires
        (design proposal ``settlement-and-queue-scalability.md``, B6).

        A multi-item request occupies one queue slot per item but has a
        single future, so metadata is deduplicated by identity — across both
        populations, since a request can have items in each.
        Already-completed futures are left untouched, which keeps the call
        idempotent and safe against a batch that resolved concurrently.

        Synchronous by design: it is called from a ``finally`` that may be
        unwinding a cancellation, where awaiting is not an option.
        """
        seen: set[int] = set()
        failed = 0

        for batcher in self._batchers.values():
            for metadata in batcher.drain_pending():
                failed += self._fail_one(metadata, seen)

        for registration in self._take_abandoned_in_flight():
            for metadata in registration.metadata:
                failed += self._fail_one(metadata, seen)

        if failed:
            logger.warning(
                "ModelWorker drain failed %d in-flight/queued request(s) for model '%s'",
                failed,
                self._model_name or "unknown",
            )
        return failed

    def _fail_one(self, metadata: RequestMetadata, seen: set[int]) -> int:
        """Fail one request's future if it is new and not already done.

        Returns 1 when a future transitioned to failed, 0 otherwise, so
        callers can accumulate a count without re-deriving the dedup.
        """
        meta_id = id(metadata)
        if meta_id in seen:
            return 0
        seen.add(meta_id)
        if metadata.future.done():
            return 0
        metadata.future.set_exception(WorkerDrainedError(self._drained_message()))
        return 1

    def _drained_message(self) -> str:
        return f"Model '{self._model_name or 'unknown'}' stopped before this request ran; retry"

    def _select_lora(self, batch: FormattedBatch[HasCost, RequestMetadata], lora: str | None) -> bool:
        """Make ``lora`` active for ``batch``, or fail its requests and return False.

        For an adapter that selects LoRA per request this only checks that
        ``lora`` can be selected now; the batch's calls carry it themselves.
        """
        try:
            self._adapter.set_active_lora(lora)
        except Exception as exc:  # noqa: BLE001
            self._fail_unselectable_batch(batch, lora, exc)
            return False
        if self._registry_callbacks is not None and self._model_name is not None:
            # A batch without one LoRA can still mix requests that each select
            # one (``extract_groups_share_one_call``); each of those is in use.
            for name in [lora] if lora is not None else _requested_loras(batch):
                self._registry_callbacks.touch_lora_lru(self._model_name, name, self._adapter)
        return True

    def _fail_unselectable_batch(
        self,
        batch: FormattedBatch[HasCost, RequestMetadata],
        lora: str | None,
        error: Exception,
    ) -> None:
        """Fail every request of a batch whose LoRA the adapter cannot make active.

        When the registry can load that LoRA, it starts the load and the
        requests fail with the retryable :class:`LoraNotReadyError`; otherwise
        they fail with :class:`LoraSelectionError`. Neither message names an
        adapter: a batch's LoRA can be a profile's declared source that its
        callers never sent.
        """
        make_failure = self._unselectable_lora_failure(lora, error)
        seen: set[int] = set()
        for metadata in batch.metadata:
            if id(metadata) in seen or metadata.future.done():
                continue
            seen.add(id(metadata))
            metadata.future.set_exception(make_failure())

    def _unselectable_lora_failure(self, lora: str | None, error: Exception) -> Callable[[], Exception]:
        """Start reloading ``lora`` if the registry can, and return a factory for the requests' error.

        The error is the retryable :class:`LoraNotReadyError` while the load
        runs, otherwise :class:`LoraSelectionError`, caused by ``error``. A LoRA
        that cannot load fails with its :class:`LoraLoadFailedError` subclass.
        """
        model = self._model_name or "unknown"
        logger.warning("LoRA '%s' cannot be made active on model '%s': %s", lora, model, error)
        retry_after_s = None
        broken: LoraLoadFailedError | None = None
        if lora is not None and self._registry_callbacks is not None and self._model_name is not None:
            try:
                retry_after_s = self._registry_callbacks.request_lora_load(self._model_name, lora)
            except LoraLoadFailedError as load_error:
                broken = load_error

        def make() -> Exception:
            failure: Exception
            if retry_after_s is not None:
                failure = LoraNotReadyError(
                    f"The LoRA adapter this request selects is loading on model '{model}', please retry",
                    retry_after_s=retry_after_s,
                )
            elif broken is not None:
                failure = LoraLoadFailedError(broken.lora, model=broken.model, reason=broken.reason)
            else:
                failure = LoraSelectionError(
                    f"The LoRA adapter this request selects is not available on model '{model}'"
                )
            failure.__cause__ = error
            return failure

        return make

    def _register_in_flight(self, batch: FormattedBatch[HasCost, RequestMetadata]) -> _InFlightBatch:
        """Record a batch as in flight and return its registration."""
        self._in_flight_seq += 1
        registration = _InFlightBatch(
            token=self._in_flight_seq,
            metadata=list(batch.metadata),
            owner=asyncio.current_task(),
        )
        self._in_flight[registration.token] = registration
        return registration

    def _take_abandoned_in_flight(self) -> list[_InFlightBatch]:
        """Remove and return the in-flight batches nothing will complete.

        A registration whose owner is still alive and uncancelled is left
        alone: the sidecar's pre-formed path dispatches from its own task
        and may legitimately be mid-forward while the engine loop is being
        stopped. Failing its futures would turn a request that is about to
        succeed into a spurious retry.
        """
        abandoned = [registration for registration in self._in_flight.values() if registration.is_abandoned()]
        for registration in abandoned:
            self._in_flight.pop(registration.token, None)
        return abandoned

    # =========================================================================
    # Submit Methods (Public API - unchanged signatures)
    # =========================================================================

    async def submit(
        self,
        prepared_items: Sequence[HasCost],
        items: list[Item],
        output_types: list[str],
        *,
        instruction: str | None = None,
        is_query: bool = False,
        options: dict[str, Any] | None = None,
        request_id: str | None = None,
        timing: RequestTiming | None = None,
    ) -> asyncio.Future[WorkerResult]:
        """Submit prepared items for inference.

        Items are batched with other requests for efficient GPU utilization.
        Returns a future that resolves to a WorkerResult with inference results and timing.

        Args:
            prepared_items: Pre-processed items satisfying HasCost protocol.
            items: Original Item objects (for passing to adapter).
            output_types: Which outputs to return ("dense", "sparse", "multivector").
            instruction: Optional instruction for instruction-tuned models.
            is_query: Whether items are queries (True) or documents (False).
            options: Optional runtime options (e.g., {"muvera": {...}} for postprocessing).
            request_id: Optional request ID for logging/tracing.
            timing: Optional RequestTiming object to track timing for this request.

        Returns:
            Future that resolves to WorkerResult with results and timing.

        Raises:
            RuntimeError: If worker is not running.
            QueueFullError: If queue is full and cannot accept more items.
        """
        self._check_queue_capacity(len(prepared_items))

        future, request_timing = self._create_future_and_timing(timing)

        metadata = RequestMetadata(
            future=future,
            items=items,
            output_types=output_types,
            timing=request_timing,
            instruction=instruction,
            is_query=is_query,
            options=options,
            request_id=request_id,
        )

        lora = options.get("lora") if options else None
        return await self._submit_to_batcher(prepared_items, metadata, lora)

    async def submit_extract(
        self,
        prepared_items: Sequence[HasCost],
        items: list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        request_id: str | None = None,
        timing: RequestTiming | None = None,
    ) -> asyncio.Future[WorkerResult]:
        """Submit items for extraction (NER, RE, etc.).

        Items are batched with other extract requests for efficient GPU utilization.
        Items with the same (labels, instruction, options) configuration can batch together.

        Args:
            prepared_items: Pre-processed items with cost for batching (ExtractPreparedItem).
            items: Original Item objects (for passing to adapter).
            labels: Entity types to extract (e.g., ["person", "organization"]).
            output_schema: Optional schema for structured extraction.
            instruction: Optional instruction for instruction-tuned models.
            options: Adapter options to override model config defaults.
            request_id: Optional request ID for logging/tracing.
            timing: Optional RequestTiming object to track timing for this request.

        Returns:
            Future that resolves to WorkerResult with extraction results and timing.

        Raises:
            RuntimeError: If worker is not running.
            QueueFullError: If queue is full and cannot accept more items.
        """
        self._check_queue_capacity(len(prepared_items))
        if self._extract_admission is not None:
            self._extract_admission(
                items, labels=labels, output_schema=output_schema, instruction=instruction, options=options
            )

        future, request_timing = self._create_future_and_timing(timing)

        metadata = RequestMetadata(
            future=future,
            items=items,
            timing=request_timing,
            request_id=request_id,
            operation="extract",
            labels=labels,
            output_schema=output_schema,
            instruction=instruction,
            options=options,
        )

        lora = options.get("lora") if options else None
        return await self._submit_to_batcher(prepared_items, metadata, lora)

    async def submit_score(
        self,
        prepared_items: Sequence[HasCost],
        query: Item,
        items: list[Item],
        *,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        request_id: str | None = None,
        timing: RequestTiming | None = None,
    ) -> asyncio.Future[WorkerResult]:
        """Submit items for scoring (reranking) against a query.

        Items are batched with other score requests for efficient GPU utilization.
        (query, doc) pairs from different requests can batch together if they
        share the same LoRA, instruction, and options.

        Args:
            prepared_items: Pre-processed items with cost for batching (ScorePreparedItem).
            query: Query item to score all docs against.
            items: Document items to score.
            instruction: Optional instruction for instruction-tuned rerankers.
            options: Optional runtime options (resolved from profile + overrides).
            request_id: Optional request ID for logging/tracing.
            timing: Optional RequestTiming object to track timing for this request.

        Returns:
            Future that resolves to WorkerResult with score results and timing.
            Each result dict has {"score": float}.

        Raises:
            RuntimeError: If worker is not running.
            QueueFullError: If queue is full and cannot accept more items.
        """
        self._check_queue_capacity(len(prepared_items))
        lora = self._score_lora(options)

        future, request_timing = self._create_future_and_timing(timing)

        metadata = RequestMetadata(
            future=future,
            items=items,
            timing=request_timing,
            request_id=request_id,
            operation="score",
            query=query,
            instruction=instruction,
            options=options,
        )

        return await self._submit_to_batcher(prepared_items, metadata, lora)

    async def submit_preformed(
        self,
        prepared_items: Sequence[HasCost],
        items: list[Item],
        output_types: list[str],
        *,
        instruction: str | None = None,
        is_query: bool = False,
        options: dict[str, Any] | None = None,
        request_id: str | None = None,
        timing: RequestTiming | None = None,
    ) -> asyncio.Future[WorkerResult]:
        """Run a caller-formed encode batch directly.

        Used by the worker-sidecar IPC path after Rust has already handled
        queue pull, scheduling, batching, and adaptive control. Direct HTTP
        callers should continue to use :meth:`submit` so local single-instance
        serving retains Python batching.
        """
        self._check_running()

        future, request_timing = self._create_future_and_timing(timing)
        metadata = RequestMetadata(
            future=future,
            items=items,
            output_types=output_types,
            timing=request_timing,
            instruction=instruction,
            is_query=is_query,
            options=options,
            request_id=request_id,
        )
        lora = options.get("lora") if options else None
        return await self._submit_preformed_batch(prepared_items, metadata, lora)

    async def submit_extract_preformed(
        self,
        prepared_items: Sequence[HasCost],
        items: list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        request_id: str | None = None,
        timing: RequestTiming | None = None,
    ) -> asyncio.Future[WorkerResult]:
        """Run a caller-formed extract batch directly for sidecar IPC."""
        self._check_running()
        if self._extract_admission is not None:
            self._extract_admission(
                items, labels=labels, output_schema=output_schema, instruction=instruction, options=options
            )

        future, request_timing = self._create_future_and_timing(timing)
        metadata = RequestMetadata(
            future=future,
            items=items,
            timing=request_timing,
            request_id=request_id,
            operation="extract",
            labels=labels,
            output_schema=output_schema,
            instruction=instruction,
            options=options,
        )
        lora = options.get("lora") if options else None
        return await self._submit_preformed_batch(prepared_items, metadata, lora)

    async def submit_extract_preformed_batch(
        self,
        requests: Sequence[PreformedExtractRequest],
        *,
        lora: str | None,
    ) -> list[asyncio.Future[WorkerResult]]:
        """Run caller-formed extract requests as one sidecar IPC batch.

        The caller has already decided the queue batch. We preserve that
        grouping and let ``_process_batch`` split only on adapter config.
        ``lora`` is explicit because adapter LoRA state is global for the
        forward pass and must be homogeneous for the synthetic batch.
        """
        self._check_running()

        entries: list[tuple[Sequence[HasCost], RequestMetadata]] = []
        guarded_futures: list[asyncio.Future[WorkerResult]] | None = [] if self._extract_admission is not None else None
        for req in requests:
            future, request_timing = self._create_future_and_timing(req.timing)
            if guarded_futures is not None:
                guarded_futures.append(future)
            if self._extract_admission is not None:
                try:
                    self._extract_admission(
                        req.items,
                        labels=req.labels,
                        output_schema=req.output_schema,
                        instruction=req.instruction,
                        options=req.options,
                    )
                except Exception as error:  # noqa: BLE001 - preserve each request's independent outcome
                    future.set_exception(error)
                    continue
            entries.append(
                (
                    req.prepared_items,
                    RequestMetadata(
                        future=future,
                        items=req.items,
                        timing=request_timing,
                        request_id=req.request_id,
                        operation="extract",
                        labels=req.labels,
                        output_schema=req.output_schema,
                        instruction=req.instruction,
                        options=req.options,
                    ),
                )
            )

        admitted = await self._submit_preformed_metadata_batch(entries, lora)
        return admitted if guarded_futures is None else guarded_futures

    async def submit_score_preformed(
        self,
        prepared_items: Sequence[HasCost],
        query: Item,
        items: list[Item],
        *,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        request_id: str | None = None,
        timing: RequestTiming | None = None,
    ) -> asyncio.Future[WorkerResult]:
        """Run a caller-formed score batch directly for sidecar IPC."""
        self._check_running()
        lora = self._score_lora(options)

        future, request_timing = self._create_future_and_timing(timing)
        metadata = RequestMetadata(
            future=future,
            items=items,
            timing=request_timing,
            request_id=request_id,
            operation="score",
            query=query,
            instruction=instruction,
            options=options,
        )
        return await self._submit_preformed_batch(prepared_items, metadata, lora)

    async def submit_score_preformed_batch(
        self,
        requests: Sequence[PreformedScoreRequest],
    ) -> list[asyncio.Future[WorkerResult]]:
        """Run caller-formed score requests grouped by LoRA.

        Each forward pass shares one active adapter. Preserve caller grouping
        within each LoRA and return futures in the original request order.
        """
        self._check_running()

        grouped_entries: dict[str | None, list[tuple[Sequence[HasCost], RequestMetadata]]] = {}
        futures: list[asyncio.Future[WorkerResult]] = []
        for req in requests:
            future, request_timing = self._create_future_and_timing(req.timing)
            futures.append(future)
            try:
                lora = self._score_lora(req.options)
            except InvalidInputError as exc:
                future.set_exception(exc)
                continue
            grouped_entries.setdefault(lora, []).append(
                (
                    req.prepared_items,
                    RequestMetadata(
                        future=future,
                        items=req.items,
                        timing=request_timing,
                        request_id=req.request_id,
                        operation="score",
                        query=req.query,
                        instruction=req.instruction,
                        options=req.options,
                    ),
                )
            )

        for lora, entries in grouped_entries.items():
            await self._submit_preformed_metadata_batch(entries, lora)
        return futures

    # =========================================================================
    # Internal Helpers
    # =========================================================================

    def _score_lora(self, options: dict[str, Any] | None) -> str | None:
        """Select a profile-authorized LoRA, including legacy ``lora_id`` defaults.

        HTTP and queue ingress validate the selected profile's allowed sources.
        An explicit ``lora`` (including null for base) takes precedence here.
        """
        if not options:
            return None
        lora = options.get("lora", options.get("lora_id"))
        if lora is None:
            return None
        if not isinstance(lora, str) or not lora.strip():
            raise InvalidInputError("Score LoRA selection must be a non-empty string or null")
        supports_lora = getattr(self._adapter, "supports_lora", None)
        if not callable(supports_lora) or not supports_lora():
            raise LoraSelectionError("This adapter does not support LoRA scoring")
        return lora

    def _check_lora_support(self, lora: str | None) -> None:
        """Refuse a LoRA for an adapter that has none: it would answer with the base weights."""
        supports_lora = getattr(self._adapter, "supports_lora", None)
        if lora is not None and callable(supports_lora) and not supports_lora():
            raise LoraSelectionError("This model does not support LoRA adapters")

    def _get_batcher(self, lora: str | None) -> BatchFormer[HasCost, RequestMetadata]:
        """Get or create batcher for a LoRA.

        Args:
            lora: LoRA adapter name, or None for base model.

        Returns:
            BatchFormer for the specified LoRA.
        """
        if lora not in self._batchers:
            self._batchers[lora] = self._batcher_type(self._batch_config)
            logger.debug("Created batcher for LoRA '%s'", lora)
        return self._batchers[lora]

    def queue_full_error(self, n_items: int) -> QueueFullError | None:
        """The refusal that ``n_items`` more items would meet now, or ``None`` when the queue takes them."""
        max_queue = self._config.max_queue_size
        if max_queue <= 0:
            return None
        current_pending = self.pending_count
        if current_pending + n_items <= max_queue:
            return None
        msg = f"Queue full: {current_pending} items pending, cannot add {n_items} more (limit: {max_queue})"
        return QueueFullError(msg, pending=current_pending, requested=n_items, limit=max_queue)

    def _check_queue_capacity(self, n_items: int) -> None:
        """Check if queue can accept n_items, raise QueueFullError if not.

        Args:
            n_items: Number of items to add to the queue.

        Raises:
            QueueFullError: If queue is full and cannot accept more items.
        """
        self._check_running()
        error = self.queue_full_error(n_items)
        if error is not None:
            raise error

    def _create_future_and_timing(
        self,
        timing: RequestTiming | None,
    ) -> tuple[asyncio.Future[WorkerResult], RequestTiming]:
        """Create a future and initialize timing for a request.

        Args:
            timing: Optional existing RequestTiming object.

        Returns:
            Tuple of (future, timing) ready for use.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[WorkerResult] = loop.create_future()
        request_timing = timing or RequestTiming()
        request_timing.start_queue()
        return future, request_timing

    async def _submit_to_batcher(
        self,
        prepared_items: Sequence[HasCost],
        metadata: RequestMetadata,
        lora: str | None,
    ) -> asyncio.Future[WorkerResult]:
        """Submit prepared items to the appropriate batcher.

        Args:
            prepared_items: Items to submit.
            metadata: Request metadata (contains the future).
            lora: LoRA adapter name, or None for base model.

        Returns:
            The future from metadata that will resolve to WorkerResult.
        """
        self._check_lora_support(lora)
        batcher = self._get_batcher(lora)
        await batcher.submit_many([(item, metadata) for item in prepared_items])
        self._work_available.set()
        self._ensure_process_loop_started()
        return metadata.future

    def _ensure_process_loop_started(self) -> None:
        if self._process_task is None:
            self._process_task = asyncio.create_task(
                self._process_loop(),
                name="model-worker-process",
            )

    def _check_running(self) -> None:
        if self._running:
            return
        if self._stopping:
            raise WorkerDrainedError(self._drained_message())
        msg = "ModelWorker is not running"
        raise RuntimeError(msg)

    async def _submit_preformed_batch(
        self,
        prepared_items: Sequence[HasCost],
        metadata: RequestMetadata,
        lora: str | None,
    ) -> asyncio.Future[WorkerResult]:
        await self._submit_preformed_metadata_batch([(prepared_items, metadata)], lora)
        return metadata.future

    async def _submit_preformed_metadata_batch(
        self,
        entries: Sequence[tuple[Sequence[HasCost], RequestMetadata]],
        lora: str | None,
    ) -> list[asyncio.Future[WorkerResult]]:
        """Run a caller-formed batch without the internal BatchFormer.

        Builds a synthetic ``FormattedBatch`` directly from ``prepared_items``
        — bypassing the BatchFormer / FCFS / adaptive controller entirely
        — and dispatches it through the existing ``_process_batch`` path so
        operation handlers, postprocessors and timing instrumentation all
        keep working unchanged.

        Concurrency: held under ``_adapter_dispatch_lock`` so concurrent calls
        to different LoRAs cannot interleave the (``set_active_lora`` →
        ``_process_batch``) pair, which otherwise races on the adapter's
        active-LoRA state. The single-thread inference executor would
        already serialise the GPU work — the lock specifically protects
        the LoRA-set-then-forward atomicity. A worker with a dispatch width
        above 1 has no such state and bounds batches in flight with its
        dispatch slots instead.
        """
        self._check_lora_support(lora)
        items_list: list[HasCost] = []
        metadata_per_item: list[RequestMetadata] = []
        futures: list[asyncio.Future[WorkerResult]] = []
        total_cost = 0

        # Cost is a sequence-of-protocol read, no I/O — safe outside the lock.
        for prepared_items, metadata in entries:
            request_items = list(prepared_items)
            if not request_items:
                metadata.future.set_exception(ValueError("preformed request contains no prepared items"))
                futures.append(metadata.future)
                continue
            items_list.extend(request_items)
            total_cost += sum(item.cost for item in request_items)
            # ``_process_batch`` keys metadata identity by ``id(metadata)`` so a
            # single shared metadata reference (one per request, N items) is
            # fine; the existing ``_complete_requests`` only fires the future
            # once all items have results regardless of how many slots share it.
            metadata_per_item.extend([metadata] * len(request_items))
            futures.append(metadata.future)

        if not items_list:
            return futures

        synthetic_batch: FormattedBatch[HasCost, RequestMetadata] = FormattedBatch(
            items=items_list,
            metadata=metadata_per_item,
            total_cost=total_cost,
        )

        if self._dispatch_width > 1:
            # No LoRA state to protect (see ``_dispatch_width``); bound the
            # batches in flight instead of serialising them.
            if self._max_loras_per_batch is not None and not self._select_lora(synthetic_batch, lora):
                return futures
            async with self._dispatch_slots:
                await self._process_batch(synthetic_batch)
            return futures

        # #1136: group before taking the adapter lock, so a waiting batch's
        # grouping overlaps the running forward instead of queueing behind
        # it; complete after releasing the lock, yielding once so a waiting
        # batch is submitted first. Completion work on the event loop while
        # the lock is held starves the inference thread of the GIL between
        # forwards. Grouping first only changes which error a request that
        # is both ungroupable and unselectable-LoRA sees; either way it
        # fails without running.
        config_groups = self._group_by_inference_config(synthetic_batch)
        async with self._adapter_dispatch_lock:
            if not self._select_lora(synthetic_batch, lora):
                return futures
            await self._process_batch(
                synthetic_batch,
                precomputed_groups=config_groups,
                defer_completion=True,
            )

        # Yield before completing (#1136 review): a batch waiting on the
        # lock resumes and submits its forward before this batch's
        # completion work (which can include array concatenation in the
        # handlers) runs on the event loop and delays it. Only reached
        # when dispatch succeeded — a cancellation above propagates
        # without completing, preserving the in-flight registration
        # handoff in ``_process_batch`` — and completion is preserved if
        # the yield itself is cancelled (drain/stop) via the finally.
        try:
            await asyncio.sleep(0)
        finally:
            self._complete_requests(synthetic_batch)
        return futures

    # =========================================================================
    # Batch Processing
    # =========================================================================

    async def _get_next_batch_fcfs(
        self, was_idle: bool = True
    ) -> tuple[str | None, FormattedBatch[HasCost, RequestMetadata], bool]:
        """Get next batch using FCFS (First-Come-First-Serve) selection.

        Selects the batcher whose first pending request has waited the longest.
        This ensures fairness across LoRAs - no LoRA starves even with low traffic.

        When the worker was idle and the selected batcher holds one pending
        request (however many items it carries), that request dispatches
        immediately (#373) after one event-loop checkpoint that lets
        already-runnable submissions join it. Two or more pending requests on
        the selected batcher are a burst tail and coalesce for up to
        ``idle_coalesce_ms`` (#2874). ``idle_coalesce_ms=0`` dispatches every
        idle arrival immediately.

        Args:
            was_idle: Whether the worker was idle before this call. When True,
                one pending request dispatches immediately and two or more on
                the selected batcher use the capped idle window. When False,
                uses the normal timeout/coalesce mechanism to accumulate a
                proper batch.

        Returns:
            Tuple of (lora_name, batch, was_idle) where lora_name is None for
            base model and was_idle indicates whether the worker had to wait
            (was truly idle).
        """
        while True:
            oldest_lora: str | None = None
            oldest_time: float = float("inf")

            # Find batcher with oldest first-request time
            for lora, batcher in self._batchers.items():
                if batcher.pending_count > 0:
                    first_time = batcher._first_request_time
                    if first_time is not None and first_time < oldest_time:
                        oldest_time = first_time
                        oldest_lora = lora

            if oldest_lora is not None or (oldest_lora is None and self._batchers[None].pending_count > 0):
                # Found a batcher with pending items - get batch from it
                selected_lora = oldest_lora if oldest_lora is not None else None
                selected = self._batchers[selected_lora]
                idle_window_ms = self._config.idle_coalesce_ms
                if was_idle and idle_window_ms > 0 and selected.pending_request_count == 1:
                    await _yield_ready_callbacks()
                    if not self._running:
                        return None, FormattedBatch(items=[], metadata=[], total_cost=0), was_idle
                if was_idle and idle_window_ms > 0 and selected.pending_request_count > 1:
                    batch = await selected.get_batch(coalesce_cap_ms=idle_window_ms)
                else:
                    batch = await selected.get_batch(immediate=was_idle)
                return selected_lora, batch, was_idle

            # No batchers have pending items - worker is idle
            was_idle = True
            # Admission latches the signal even if it precedes this wait.
            # Re-scan every batcher after clearing; queue state owns the work.
            await self._work_available.wait()
            self._work_available.clear()

            # Check if we should stop
            if not self._running:
                # Return empty batch to exit gracefully
                return None, FormattedBatch(items=[], metadata=[], total_cost=0), was_idle

    async def _drain_active_batcher(self, active_lora: str | None) -> bool:
        """Continuous-batching drain of ``active_lora``'s batcher.

        Bounded to the backlog present at entry: a saturated LoRA whose
        ``submit()`` coroutines keep refilling its own batcher during each GPU
        forward pass would otherwise never let this loop exit, starving sibling
        LoRAs / the base model (they are only re-examined once control returns
        to ``_get_next_batch_fcfs``). Draining at most the entry backlog and
        then returning restores the oldest-first FCFS fairness the docstring
        there advertises. See #1606.

        Returns True if any items were drained.
        """
        batcher = self._batchers.get(active_lora)
        if batcher is None:
            return False

        # Snapshot the backlog at entry; items that arrive mid-drain wait for
        # the next FCFS selection instead of extending the drain indefinitely.
        # Cap every drain to the remaining budget so a batch formed late in the
        # loop can't sweep in post-snapshot arrivals and overshoot the backlog.
        drain_budget = batcher.pending_count
        drained = False
        while drain_budget > 0:
            drain_batch = await batcher.try_drain(max_items=drain_budget)
            if drain_batch is None or drain_batch.size == 0:
                break
            drained = True
            drain_budget -= drain_batch.size
            await self._process_batch(drain_batch, engine_queue_owned=True)
            self._record_runtime_batch(drain_batch)
        return drained

    def _record_runtime_batch(self, batch: FormattedBatch[HasCost, RequestMetadata]) -> None:
        """Emit one engine-owned batch event after a successful dispatch."""
        if not worker_telemetry_enabled():
            return
        worker_telemetry().batch_formed(
            operation="other",
            model=self._model_name or "other",
            profile="default",
            size=batch.size,
            cost=batch.total_cost,
            capacity=self._batch_config.max_batch_cost,
        )

    async def _process_loop(self) -> None:
        """Background loop that processes batches using FCFS across LoRAs."""
        logger.debug("Process loop started")
        if self._dispatch_width > 1:
            await self._process_loop_concurrent()
            return

        # Track idle state across iterations. An idle worker dispatches a lone
        # pending request immediately and coalesces a tail of two or more for
        # idle_coalesce_ms. When busy (just finished inference + drain), we let
        # BatchFormer's timeout/coalesce mechanism accumulate a proper batch.
        was_idle = True

        while self._running:
            try:
                # Track time waiting for batch
                batch_wait_start = time.monotonic()

                # Wait for next batch using FCFS selection across LoRA batchers
                active_lora, batch, was_idle = await self._get_next_batch_fcfs(was_idle)

                # Skip empty batches (can happen during shutdown)
                if batch.size == 0:
                    continue

                telemetry = worker_telemetry() if worker_telemetry_enabled() else None
                if telemetry is not None:
                    pending_after_pull = sum(batcher.pending_count for batcher in self._batchers.values())
                    telemetry.queue_depth_changed(
                        operation="other",
                        model=self._model_name or "other",
                        profile="default",
                        depth=pending_after_pull,
                    )
                    telemetry.queue_pending_observed(
                        operation="other",
                        model=self._model_name or "other",
                        profile="default",
                        pending=pending_after_pull,
                    )

                batch_wait_ms = (time.monotonic() - batch_wait_start) * 1000

                inference_start = time.monotonic()
                drained = False
                async with self._adapter_dispatch_lock:
                    # Set active LoRA before processing the batch and any
                    # immediate drains. The lock also excludes sidecar
                    # pre-formed batches from interleaving a different LoRA
                    # selection between set_active_lora and adapter inference.
                    if not self._select_lora(batch, active_lora):
                        was_idle = True
                        continue

                    # Process the batch and track inference time.
                    await self._process_batch(batch, engine_queue_owned=True)
                    self._record_runtime_batch(batch)

                    # Continuous batching: immediately drain items that accumulated
                    # during GPU inference, bypassing the coalesce/timeout wait —
                    # bounded to the backlog present at entry so a saturated LoRA
                    # can't starve sibling LoRAs / the base model (#1606).
                    drained = await self._drain_active_batcher(active_lora)

                # Determine idle state for next iteration.
                # Worker was busy if we drained items or processed a multi-item
                # batch — meaning requests are actively arriving and the next
                # batch should use timeout/coalesce to accumulate properly.
                was_idle = not drained and batch.size <= 1

                inference_ms = (time.monotonic() - inference_start) * 1000

                # Record instrumentation if enabled
                if self._stats.instrumentation_enabled:
                    # Series are guaranteed to exist when instrumentation is enabled.
                    # Each is a bounded deque, so these appends evict the oldest
                    # sample instead of growing for the life of the process.
                    assert self._stats.batch_sizes is not None
                    assert self._stats.batch_tokens is not None
                    assert self._stats.batch_wait_ms is not None
                    assert self._stats.inference_ms is not None
                    assert self._stats.requests_per_batch is not None

                    self._stats.batch_sizes.append(batch.size)
                    self._stats.batch_tokens.append(batch.total_tokens)
                    self._stats.batch_wait_ms.append(batch_wait_ms)
                    self._stats.inference_ms.append(inference_ms)
                    # Count unique requests in this batch
                    unique_requests = len({id(m) for m in batch.metadata})
                    self._stats.requests_per_batch.append(unique_requests)

                self._step_adaptive_controller(batch, telemetry)

                # Log every 10 batches at INFO level for visibility
                if self._stats.batches_processed % 10 == 0:
                    lora_info = f", lora={active_lora}" if active_lora else ""
                    logger.info(
                        "Batch #%d: items=%d, tokens=%d, requests=%d, wait=%.1fms, inference=%.1fms, pending=%d%s",
                        self._stats.batches_processed,
                        batch.size,
                        batch.total_tokens,
                        len({id(m) for m in batch.metadata}),
                        batch_wait_ms,
                        inference_ms,
                        self.pending_count,
                        lora_info,
                    )

            except asyncio.CancelledError:
                logger.debug("Process loop cancelled")
                break
            except Exception:
                logger.exception("Error in process loop")
                # Continue processing despite errors

        # Log summary on shutdown
        if self._stats.instrumentation_enabled:
            logger.info("Worker stats summary:\n%s", self._stats.summary())

        logger.debug("Process loop stopped")

    def _step_adaptive_controller(self, batch: FormattedBatch[HasCost, RequestMetadata], telemetry: Any) -> None:
        """Record a finished batch's efficiency and step the adaptive controller.

        Runs on the worker's event loop after each dispatched batch, in both the
        single-batch loop and concurrent dispatch. ``apply_step`` owns the
        controller-output to ``_batch_config`` write-back (see
        AdaptiveBatchController); it is synchronous, so the in-place mutation
        stays safe against BatchFormer's async lock, which cannot interleave
        with it.
        """
        if self._efficiency_tracker is not None:
            self._efficiency_tracker.record(batch.total_cost, self._batch_config.max_batch_cost)
        if self._adaptive_controller is not None and self._latency_tracker is not None:
            observed_p50 = self._latency_tracker.p50()
            fill_ratio = self._efficiency_tracker.mean_fill_ratio() if self._efficiency_tracker else None
            starvation_resets_before = self._adaptive_controller.starvation_resets
            self._adaptive_controller.apply_step(self._batch_config, observed_p50, fill_ratio, batch_size=batch.size)
            if telemetry is not None:
                telemetry.adaptive_snapshot(
                    model=self._model_name or "other",
                    profile="default",
                    wait_ms=self._adaptive_controller.current_wait_ms,
                    cost=self._adaptive_controller.current_batch_cost,
                    observed_p50_ms=observed_p50,
                    target_p50_ms=self._adaptive_controller.target_p50_ms,
                    starvation_resets_delta=(self._adaptive_controller.starvation_resets - starvation_resets_before),
                )

    async def _process_loop_concurrent(self) -> None:
        """Dispatch batches as soon as they form, up to ``_dispatch_width`` at once.

        Used only for adapters that declare ``max_concurrent_dispatch() > 1``
        and keep no active-LoRA state: either no LoRA support, or LoRA
        selected per request, where ``set_active_lora`` only checks each
        batch's LoRA and batches for different LoRAs run side by side. Each
        batch is pulled as an idle worker would, without waiting to coalesce:
        the engine behind the adapter does the batching. A slot is taken only
        once a batch exists, so an idle direct queue never holds a slot the
        pre-formed (sidecar) path needs.
        While a pulled batch waits for a slot it is registered in flight, so
        ``stop()`` fails its requests instead of losing them.
        """
        while self._running:
            try:
                active_lora, batch, _ = await self._get_next_batch_fcfs(True)
                if batch.size == 0:
                    continue
                if self._max_loras_per_batch is not None and not self._select_lora(batch, active_lora):
                    continue
                waiting = self._register_in_flight(batch)
                try:
                    await self._dispatch_slots.acquire()
                except asyncio.CancelledError:
                    waiting.orphaned = not self._running
                    if not waiting.orphaned:
                        self._in_flight.pop(waiting.token, None)
                    raise
                self._in_flight.pop(waiting.token, None)
                task = asyncio.create_task(self._dispatch_concurrently(batch))
                self._dispatch_tasks.add(task)
                task.add_done_callback(self._dispatch_tasks.discard)
            except asyncio.CancelledError:
                logger.debug("Process loop cancelled")
                break
            except Exception:
                logger.exception("Error in process loop")

        if self._stats.instrumentation_enabled:
            logger.info("Worker stats summary:\n%s", self._stats.summary())
        logger.debug("Process loop stopped")

    async def _dispatch_concurrently(self, batch: FormattedBatch[HasCost, RequestMetadata]) -> None:
        """Run one batch in its own task and free its dispatch slot after."""
        try:
            await self._process_batch(batch, engine_queue_owned=True)
            self._record_runtime_batch(batch)
            self._step_adaptive_controller(batch, worker_telemetry() if worker_telemetry_enabled() else None)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Error dispatching batch")
        finally:
            self._dispatch_slots.release()

    async def _process_batch(
        self,
        batch: FormattedBatch[HasCost, RequestMetadata],
        *,
        engine_queue_owned: bool = False,
        precomputed_groups: dict[
            tuple[Any, ...],
            tuple[list[Item], list[RequestMetadata], list[int], list[HasCost]],
        ]
        | None = None,
        defer_completion: bool = False,
    ) -> None:
        """Process a single batch, tracking it as in flight while it runs.

        The tracking is the whole point of this wrapper. Once a batch has
        been extracted from its ``BatchFormer`` its metadata exists nowhere
        else, so ``stop()``'s drain cannot reach it. A cancellation here —
        the eviction path, where ``stop()`` cancels the process loop — is a
        ``BaseException``: it unwinds past ``BatchExecutor``'s ``except
        Exception`` fan-out without failing a single future, and the awaiter
        hangs (design proposal ``settlement-and-queue-scalability.md``, B6).

        So when the worker is stopping, the registration is deliberately
        *not* popped on the cancellation path. That is an ownership handoff:
        this dispatch is over and will complete nothing, and ``stop()``'s
        ``_fail_queued_requests`` — which runs after the cancellation
        finishes unwinding — becomes responsible for the futures.

        The handoff is conditional on a stop actually being in progress, and
        that condition is load-bearing rather than decorative. The sidecar's
        pre-formed path reaches here on an IPC request task, and
        ``IpcServer`` cancels its in-flight request tasks when its own drain
        deadline expires (``ipc_server.py``). A cancellation on a *live*
        worker has no ``stop()`` coming to collect after it, so retaining the
        registration would pin an ``_InFlightBatch``, its metadata, the
        prepared items and the future for the life of the process, once per
        cancelled request. ``stop()`` clears ``_running`` before it cancels
        anything, so the flag is already false for every cancellation the
        handoff is meant to cover.
        """
        if batch.size == 0:
            return

        registration = self._register_in_flight(batch)
        try:
            await self._dispatch_batch(
                batch,
                engine_queue_owned=engine_queue_owned,
                precomputed_groups=precomputed_groups,
                defer_completion=defer_completion,
            )
        except asyncio.CancelledError:
            registration.orphaned = not self._running
            raise
        finally:
            if not registration.orphaned:
                self._in_flight.pop(registration.token, None)

    async def _dispatch_batch(
        self,
        batch: FormattedBatch[HasCost, RequestMetadata],
        *,
        engine_queue_owned: bool = False,
        precomputed_groups: dict[
            tuple[Any, ...],
            tuple[list[Item], list[RequestMetadata], list[int], list[HasCost]],
        ]
        | None = None,
        defer_completion: bool = False,
    ) -> None:
        """Run one batch: group, dispatch per config, fan results out.

        Items from different requests are batched together for inference if they
        share the same configuration. Delegates to operation handlers for the
        actual inference and result fan-out.

        Args:
            batch: Formatted batch ready for inference.
            precomputed_groups: Groups already computed by the caller (the
                width-1 pre-formed path groups before taking the adapter
                lock, #1136); grouped here when ``None``.
            defer_completion: Skip the final ``_complete_requests`` fan-out;
                the caller completes the batch after releasing the adapter
                lock (width-1 pre-formed path only, #1136).
        """
        logger.debug(
            "Processing batch: size=%d, tokens=%d",
            batch.size,
            batch.total_tokens,
        )

        # Group items by inference configuration
        config_groups = precomputed_groups if precomputed_groups is not None else self._group_by_inference_config(batch)

        # Mark inference start for all requests in this batch
        telemetry = worker_telemetry() if engine_queue_owned and worker_telemetry_enabled() else None
        seen_metadata: set[int] = set()
        for metadata in batch.metadata:
            meta_id = id(metadata)
            if meta_id not in seen_metadata:
                seen_metadata.add(meta_id)
                if metadata.timing._inference_start is None:
                    metadata.timing.start_inference()
                    if telemetry is not None:
                        telemetry.queue_released(
                            operation=metadata.operation,
                            model=self._model_name or "other",
                            profile="default",
                            duration_s=metadata.timing.queue_ms / 1_000.0,
                        )

        await self._prime_extract_groups(config_groups)

        # Run ONE inference call per unique configuration using handlers.
        # The BatchExecutor wraps dispatch with reactive OOM recovery —
        # cache_clear → evict_lru → split_batch → terminal failure. On
        # success it populates ``metadata._partial_results`` exactly as the
        # in-line code did before. On non-OOM exception or terminal OOM it
        # sets the exception on all affected futures.
        #
        # Counter semantics under recovery (preserved across this PR):
        # - ``inference_errors`` bumps once per config group whose dispatch
        #   either OOMed-and-recovered or surfaced any exception. This keeps
        #   pre-existing dashboards meaningful: an OOM that the recovery
        #   layer absorbed still counts as an error event (use
        #   ``oom_recoveries.recoveries_succeeded`` to distinguish recovered
        #   from terminal).
        # - ``items_processed`` counts items whose future completed *without*
        #   an exception, so partial-success splits don't overcount.
        for config_key, group_data in config_groups.items():
            operation = config_key[0]
            items_list, metadata_list, original_indices_list, prepared_items_list = group_data
            handler = self._handlers[operation]

            # Snapshot recovery counters and per-future done-state so we can
            # attribute changes to *this* group only.
            recoveries_before = self._stats.oom_recoveries.recoveries_attempted
            done_before = {id(m): m.future.done() for m in metadata_list}

            # Build a per-group dispatch closure: it captures the config_key
            # (operation params) so the executor can re-invoke dispatch on
            # halved sub-batches without re-deriving config from metadata.
            handler_config_key = config_key[1:]

            async def _dispatch(
                h: OperationHandler[Any],
                group: tuple[list[Item], list[RequestMetadata], list[int], list[HasCost]],
            ) -> Any:
                sub_items, sub_metadata, _sub_indices, sub_prepared = group
                try:
                    return await self._run_handler_inference(
                        h,
                        sub_items,
                        handler_config_key,
                        sub_prepared,
                        sub_metadata,
                    )
                except LoraUnavailableError as error:
                    # A per-request-LoRA adapter leases the LoRA when the call
                    # runs; it can start draining after the batch's
                    # ``_select_lora`` check, while the batch waited for a slot.
                    options = sub_metadata[0].options if sub_metadata else None
                    lora = options.get("lora") if options else None
                    failure = self._unselectable_lora_failure(lora, error)()
                    raise failure from error

            try:
                await self._batch_executor.run(
                    handler,
                    (items_list, metadata_list, original_indices_list, prepared_items_list),
                    _dispatch,
                )
            except Exception as exc:
                # Defensive fan-out: BatchExecutor.run is supposed to fail
                # every per-request future on any exception (see
                # ``_fail_group``), but a bug in recovery primitives could
                # let an exception escape unannotated. Without this fan-out,
                # callers would hang until the HTTP-layer / queue-layer
                # timeout fires. Set the exception on every distinct,
                # not-yet-done future so callers see the failure
                # immediately rather than waiting on a leaked promise.
                logger.exception("Unexpected exception escaping BatchExecutor for %s", config_key)
                _seen: set[int] = set()
                for metadata in metadata_list:
                    mid = id(metadata)
                    if mid in _seen:
                        continue
                    _seen.add(mid)
                    if not metadata.future.done():
                        metadata.future.set_exception(exc)

            # Accounting: ``newly_failed`` is the count of *distinct*
            # request metadata objects whose future transitioned to
            # done-with-exception in this group (terminal failure even
            # under recovery). Multi-item requests appear N times in
            # ``metadata_list`` (one per item); we dedup by ``id(metadata)``
            # so a single 5-item request that fails counts as one error
            # event, not five. ``items_with_partial`` counts items whose
            # partial result was populated by a successful sub-batch
            # dispatch — these are the items that *were* successfully
            # processed, including under split-recovery, regardless of
            # whether their parent metadata future is done yet (the future
            # only completes after assemble in ``_complete_requests``).
            failed_metadata_ids: set[int] = set()
            for metadata in metadata_list:
                meta_id = id(metadata)
                if done_before.get(meta_id) is True:
                    continue  # was done before — not our responsibility
                if meta_id in failed_metadata_ids:
                    continue  # already counted this request
                if metadata.future.done() and metadata.future.exception() is not None:
                    failed_metadata_ids.add(meta_id)
            newly_failed = len(failed_metadata_ids)

            items_with_partial = sum(
                1
                for metadata, original_idx in zip(metadata_list, original_indices_list, strict=True)
                if metadata._partial_results is not None and original_idx in metadata._partial_results
            )

            recovery_engaged = self._stats.oom_recoveries.recoveries_attempted > recoveries_before
            if newly_failed > 0 or recovery_engaged:
                # One error event per config group, regardless of how many
                # futures failed and regardless of whether recovery succeeded.
                # This matches pre-PR dashboard semantics for "an OOM
                # happened on this batch".
                self._stats.inference_errors += 1
                if newly_failed > 0:
                    logger.warning(
                        "Inference error for batch config %s: %d future(s) failed",
                        config_key,
                        newly_failed,
                    )

            # Count successfully-dispatched items (partial result present).
            self._stats.items_processed += items_with_partial

        # Complete requests that have all their results (deferred to the
        # caller on the width-1 pre-formed path, #1136: completion runs
        # after the adapter lock is released, off the inference thread's
        # critical path to the next forward).
        if not defer_completion:
            self._complete_requests(batch)

        self._report_eager_forwards()

        # Update batch stats
        self._stats.batches_processed += 1
        self._stats.total_tokens_processed += batch.total_tokens

    def _report_eager_forwards(self) -> None:
        """Report the forwards an adapter with CUDA graphs ran without one since the last report."""
        total = getattr(self._adapter, "eager_forwards", 0)
        if type(total) is not int or total <= self._eager_forwards_reported:
            return
        worker_telemetry().eager_forwards_run(
            model=self._model_name or "other", forwards=total - self._eager_forwards_reported
        )
        self._eager_forwards_reported = total

    async def _prime_extract_groups(
        self,
        config_groups: dict[
            tuple[Any, ...],
            tuple[list[Item], list[RequestMetadata], list[int], list[HasCost]],
        ],
    ) -> None:
        """Let the adapter see every extract configuration of a batch before the per-configuration calls.

        Only for a batch that holds more than one extract configuration, and
        only when the worker runs one batch at a time, so what the adapter
        keeps belongs to this batch, or when the adapter keys what it keeps to
        each batch's own items (``extract_groups_share_one_call``). It is an
        optimisation: whatever goes wrong here, each configuration's own call
        still runs and reports.
        """
        if len(config_groups) < 2:
            return
        if self._dispatch_width != 1 and not _extract_groups_share_one_call(self._adapter):
            return
        prime = getattr(self._handlers.get("extract"), "prime", None)
        if not callable(prime) or not callable(getattr(self._adapter, "prime_extract_groups", None)):
            return
        groups = [
            (items_list, config_key[1:], metadata_list)
            for config_key, (items_list, metadata_list, _indices, _prepared) in config_groups.items()
            if config_key[0] == "extract"
        ]
        if len(groups) < 2:
            return
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self._inference_executor, functools.partial(prime, self._adapter, groups))
        except Exception:  # noqa: BLE001 -- best effort; every configuration still gets its own call
            logger.warning(
                "Priming %d extract configurations failed; running them one by one", len(groups), exc_info=True
            )

    def _config_key_or_fail(self, metadata: RequestMetadata) -> tuple[Any, ...] | None:
        """Batching key for one request, or None after failing that request alone.

        The key is built from caller-supplied fields. A value that cannot be
        hashed must fail only the request that sent it, never the requests
        batched with it.
        """
        try:
            handler = self._handlers[metadata.operation]
            config_key = (metadata.operation, *handler.make_config_key(metadata))
            hash(config_key)
        except Exception as exc:  # noqa: BLE001 -- isolate one malformed request from its batch
            logger.warning("Rejecting request with an unbatchable configuration: %s", exc)
            if not metadata.future.done():
                metadata.future.set_exception(InvalidInputError(f"Request options cannot be processed: {exc}"))
            return None
        return config_key

    def _group_by_inference_config(
        self,
        batch: FormattedBatch[HasCost, RequestMetadata],
    ) -> dict[
        tuple[Any, ...],
        tuple[list[Item], list[RequestMetadata], list[int], list[HasCost]],
    ]:
        """Group batch items by inference configuration for cross-request batching.

        Items with the same configuration can be batched together in a single
        inference call, even if they come from different requests.

        Delegates config key creation to operation handlers.

        Args:
            batch: The batch to group.

        Returns:
            Dict mapping config tuple to (items_list, metadata_list, original_indices_list, prepared_items_list).
        """
        # Fast path: if all metadata objects are identical (same request),
        # they share the same config — skip per-item hashing
        metadata_list = batch.metadata
        if len(metadata_list) > 1 and all(m is metadata_list[0] for m in metadata_list):
            first_meta = metadata_list[0]
            config_key = self._config_key_or_fail(first_meta)
            if config_key is None:
                return {}

            items_list: list[Item] = []
            indices_list: list[int] = []
            for prepared_item in batch.items:
                original_idx = prepared_item.original_index
                items_list.append(first_meta.items[original_idx])
                indices_list.append(original_idx)

            return {config_key: (items_list, list(metadata_list), indices_list, list(batch.items))}

        groups: dict[
            tuple[Any, ...],
            tuple[list[Item], list[RequestMetadata], list[int], list[HasCost]],
        ] = {}

        failed: set[int] = set()
        for prepared_item, metadata in zip(batch.items, metadata_list, strict=True):
            if id(metadata) in failed:
                continue
            config_key = self._config_key_or_fail(metadata)
            if config_key is None:
                failed.add(id(metadata))
                continue

            if config_key not in groups:
                groups[config_key] = ([], [], [], [])

            group_items, group_metadata, group_indices, group_prepared = groups[config_key]

            # Get the original Item from the request
            original_idx = prepared_item.original_index
            item = metadata.items[original_idx]

            group_items.append(item)
            group_metadata.append(metadata)
            group_indices.append(original_idx)
            group_prepared.append(prepared_item)

        return groups

    async def _run_handler_inference(
        self,
        handler: OperationHandler[Any],
        items: list[Item],
        config_key: tuple[Any, ...],
        prepared_items: list[HasCost] | None,
        metadata_list: list[RequestMetadata],
    ) -> Any:
        """Run inference via handler in thread pool.

        Args:
            handler: The operation handler.
            items: Items to process.
            config_key: Config key (without operation prefix).
            prepared_items: Pre-processed items.
            metadata_list: Request metadata.

        Returns:
            Typed output from handler.

        Raises:
            WorkerDrainedError: If the worker stopped before this part of the
                batch ran: ``stop()`` waits for a running forward, not for the
                next one of the same batch or of its memory recovery.
        """
        if not self._running:
            raise WorkerDrainedError(self._drained_message())
        loop = asyncio.get_running_loop()

        inference_fn = functools.partial(
            handler.run_inference,
            self._adapter,
            items,
            config_key,
            prepared_items,
            metadata_list,
        )

        return await loop.run_in_executor(
            self._inference_executor,
            inference_fn,
        )

    def _complete_requests(self, batch: FormattedBatch[HasCost, RequestMetadata]) -> None:
        """Complete requests that have all their results.

        Uses handlers to assemble partial results into full outputs.

        Args:
            batch: The batch being processed.
        """
        completed_metadata: set[int] = set()
        for metadata in batch.metadata:
            meta_id = id(metadata)
            if meta_id in completed_metadata:
                continue
            completed_metadata.add(meta_id)

            # Check if we have all results for this request
            if metadata._partial_results is not None and len(metadata._partial_results) == len(metadata.items):
                metadata.timing.end_inference()

                # Assemble partial outputs using handler
                handler = self._handlers[metadata.operation]
                output = handler.assemble_output(metadata._partial_results, len(metadata.items))

                # Set result on future with timing
                if not metadata.future.done():
                    worker_result = WorkerResult(output=output, timing=metadata.timing)
                    metadata.future.set_result(worker_result)

                    # Feed latency sample to adaptive controller
                    if self._latency_tracker is not None:
                        self._latency_tracker.record(metadata.timing.total_ms)

                    # Feed inference-only sample for auto-calibration.
                    # Uses inference_ms (GPU forward pass) not total_ms to
                    # avoid a feedback loop where queue/batch wait inflates
                    # the calibration target.
                    if self._adaptive_controller is not None and not self._adaptive_controller.calibrated:
                        self._adaptive_controller.record_inference_sample(metadata.timing.inference_ms)
