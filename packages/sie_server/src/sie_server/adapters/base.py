"""Base model adapter interface."""

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from sie_server.types.inputs import Item

if TYPE_CHECKING:
    from sie_server.adapters.lora import LoraCapability, LoraRuntimeConfig
    from sie_server.core.inference_output import EncodeOutput, ExtractOutput, ScoreOutput

logger = logging.getLogger(__name__)


def released_bytes(value: object) -> int:
    """Normalize a ``release_optional_memory`` count. A bool is not a byte count.

    ``bool`` is a subclass of ``int``, so ``True`` would otherwise count as one
    byte. Non-integers and non-positive values release nothing.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return 0
    return value


class ModelCapabilities(BaseModel):
    """Capabilities supported by a model adapter."""

    model_config = ConfigDict(extra="forbid")

    inputs: list[Literal["text", "image", "audio", "video", "document"]] = Field(
        description="Input modalities supported"
    )
    outputs: list[Literal["dense", "sparse", "multivector", "score", "json", "tokens"]] = Field(
        description="Output types the adapter can produce"
    )


class ModelDims(BaseModel):
    """Dimension information for model outputs."""

    model_config = ConfigDict(extra="forbid")

    dense: int | None = Field(default=None, description="Dense vector dimensionality")
    sparse: int | None = Field(default=None, description="Sparse vector vocabulary size")
    multivector: int | None = Field(default=None, description="Per-token dimension for multi-vector")


class ModelAdapter(ABC):
    """Abstract base class for model adapters.

    Each model adapter wraps a specific model architecture and provides
    a consistent interface for loading, inference, and unloading.

    Adapters are resolved in this order:
    1. base_model: inherit adapter from another model's config
    2. adapter: adapter.py:ClassName (file in model directory)
    3. adapter: sie_server.adapters.module:ClassName (built-in adapter)

    Memory Management Contract:
        Adapters are responsible for fully releasing GPU memory in unload().
        After unload() returns, the device memory should be reclaimable.

        For PyTorch-based adapters, this means:
        1. Delete model references (del self._model, etc.)
        2. Run gc.collect() to force Python to release objects
        3. Call torch.cuda.empty_cache() or torch.mps.empty_cache()

        Non-PyTorch adapters (e.g., SGLang) should use their own cleanup
        mechanism (e.g., engine.shutdown()) that fully releases memory.

        Replay caches such as CUDA graphs are not weights. They keep device
        memory that ``gc.collect()`` and ``empty_cache()`` cannot reclaim
        while the graphs are alive. ``release_optional_memory()`` drops those
        caches without unloading the model. The default returns 0.
        ``has_releasable_memory()`` is the cheap check callers use first, so
        an adapter with nothing cached is never locked just to free 0 bytes.

    Main Thread Requirement:
        Some adapters may use parent-process signal handlers that only work in
        the main thread. Set requires_main_thread = True for these adapters.
        The registry will run load() directly in the event loop instead of
        in a thread pool, which blocks but ensures main thread execution.

    Adapter-Owned Load Timeout:
        Subprocess-backed adapters may own a cleanup-safe startup timeout. Set
        manages_own_load_timeout = True for those adapters so the registry runs
        the load + warmup marker path in the model-load executor without
        wrapping it in the generic Python wait_for timeout, which cannot kill
        the underlying thread.

    Adapter-Owned Load Headroom:
        Adapters that reserve device memory during load can override
        load_required_memory_bytes() to tell the registry how much free memory
        should be available before load() starts. The registry may use that
        engine-agnostic estimate to evict non-pinned LRU models before loading.

    Device-Aware Factory Method:
        Adapters can override create_for_device() to return different adapter
        implementations based on device compatibility. Flash adapters inherit
        from FlashBaseAdapter which provides declarative fallback via ClassVar
        properties (fallback_adapter_path, fallback_kwargs_overrides).
    """

    # Set to True only for adapters that need parent-process main-thread execution.
    requires_main_thread: bool = False

    # Set to True for adapters with their own cleanup-safe load/warmup timeout.
    manages_own_load_timeout: bool = False

    @classmethod
    def create_for_device(cls, device: str, **kwargs: Any) -> "ModelAdapter":
        """Factory method for device-aware adapter instantiation.

        Default implementation creates the adapter normally. Flash adapters
        override this to check device compatibility and return fallback adapters
        when flash-attention is unavailable or device is not CUDA.

        Args:
            device: Target device (e.g., "cuda:0", "mps", "cpu").
            **kwargs: Adapter initialization parameters.

        Returns:
            Adapter instance (may be fallback adapter for incompatible devices).

        Example (Flash adapter with declarative fallback):
            class MyFlashCrossEncoder(FlashBaseAdapter):
                fallback_adapter_path = "cross_encoder:CrossEncoderAdapter"
                fallback_kwargs_overrides = {"attn_implementation": "sdpa"}
        """
        return cls(**kwargs)

    @classmethod
    def reject_unservable_device(cls, device: str, loadtime: Mapping[str, Any], *, model_name: str) -> None:
        """Raise if this adapter can never serve the model on ``device``.

        The registry calls this before it downloads any weights, but only for
        the adapters that ``core.loader.reject_unservable_device`` asks. The
        default accepts every device. A refusal is a ``ModelConfigurationError``.

        Args:
            device: Target device (e.g., "cuda:0", "mps", "cpu").
            loadtime: Load-time options of the model's profile.
            model_name: Model name for the error message.
        """

    @property
    @abstractmethod
    def capabilities(self) -> ModelCapabilities:
        """Return the model's capabilities.

        Returns:
            ModelCapabilities describing what the model can do.
        """

    @property
    @abstractmethod
    def dims(self) -> ModelDims:
        """Return the model's output dimensions.

        Returns:
            ModelDims with dimension info for each output type.
        """

    @abstractmethod
    def load(self, device: str) -> None:
        """Load the model onto the specified device.

        Args:
            device: Device string (e.g., "cuda:0", "cpu").
        """

    def warmup(self) -> None:
        """Run a warmup forward pass on the loaded model.

        Called by the model loader after ``load()`` has completed. The default
        implementation is a no-op for adapters that do not need warmup. Adapters
        that compile kernels on first call (e.g. flash-attention) or otherwise
        benefit from a priming pass should override this and run a single
        inference pass against a tiny synthetic input.

        Splitting this from ``load()`` lets the cold-start instrumentation
        attribute deserialize and warmup time separately.
        """
        return

    @abstractmethod
    def unload(self) -> None:
        """Unload the model and free resources.

        Must release GPU memory and any other resources. After this method
        returns, the device memory should be reclaimable by the system.

        See class docstring for the memory management contract.
        """

    def memory_footprint(self) -> int:
        """Return the GPU memory usage in bytes.

        Default implementation sums the memory of all parameters and buffers
        in the PyTorch model. This gives the actual memory used by the model's
        tensors, not an estimate.

        Looks for self._model or self.model attributes. Adapters can override
        this to provide custom implementations.

        Returns:
            Memory usage in bytes.
        """
        # Try to find a model attribute
        model = getattr(self, "_model", None) or getattr(self, "model", None)
        if model is None:
            return 0

        try:
            import torch

            # Handle wrapped models (e.g., FlagEmbedding's BGEM3FlagModel)
            if hasattr(model, "model"):
                model = model.model

            total_bytes = 0

            # Sum parameters
            if hasattr(model, "parameters"):
                for param in model.parameters():
                    if isinstance(param, torch.Tensor):
                        total_bytes += param.numel() * param.element_size()

            # Sum buffers (non-parameter tensors like BatchNorm running stats)
            if hasattr(model, "buffers"):
                for buf in model.buffers():
                    if isinstance(buf, torch.Tensor):
                        total_bytes += buf.numel() * buf.element_size()

            return total_bytes
        except (AttributeError, TypeError, RuntimeError):
            pass

        return 0

    def load_required_memory_bytes(self, *, device_type: str, device_total_bytes: int) -> int | None:
        """Return minimum free device memory recommended before ``load()``.

        This is an optional load-staging hook for adapters whose startup
        reserves memory outside the parent process or whose footprint cannot be
        inferred from ``memory_footprint()`` before load. ``None`` means the
        registry should fall back to pressure-only eviction.

        Args:
            device_type: Memory tracker device type, such as ``"cuda"``.
            device_total_bytes: Total bytes reported for the target device.

        Returns:
            Minimum free bytes preferred before load, or ``None`` if the
            adapter has no additional load-headroom requirement.
        """
        _ = (device_type, device_total_bytes)
        return None

    def has_releasable_memory(self) -> bool:
        """Whether ``release_optional_memory`` would drop anything.

        Lock-free and cheap: the memory monitor calls it on every tick and
        must not take the inference lock when this is false. The default is
        false, including SGLang and every other adapter whose release is a
        no-op.

        Returns:
            True only when a later ``release_optional_memory`` can free memory.
        """
        return False

    def release_optional_memory(self) -> int:
        """Release device memory that can be dropped without unloading weights.

        Called under memory pressure and during OOM recovery, before a model
        is evicted. Callers ask ``has_releasable_memory`` first and skip this
        when it is false. Adapters with nothing to release must return 0 so
        callers still evict when pressure remains. Must not require a GPU when
        the adapter has nothing cached.

        Returns:
            Best-effort count of bytes released. Zero means nothing was released.
        """
        return 0

    def engine_exit_code(self) -> int | None:
        """Return the exit code of this adapter's engine process once it has exited.

        An adapter that serves through a child engine process reports the
        child's exit code after the child dies, so the registry can unload the
        model and load it again. ``None`` means the engine is running, is not
        started, or the adapter has no separate engine process.
        """
        return None

    def encode(
        self,
        items: list[Item],
        output_types: list[str],
        *,
        instruction: str | None = None,
        is_query: bool = False,
        prepared_items: list[Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> "EncodeOutput":
        """Encode items into embeddings, returning standardized batched output.

        This is the canonical method for encoding. Returns EncodeOutput
        with batched results suitable for postprocessing. All embedding adapters
        must implement this method.

        For LoRA support: an adapter whose LoRA selection is adapter-global
        (``max_loras_per_batch()`` is ``None``) reads the LoRA the worker set
        with set_active_lora() before encode(). One that selects per request
        reads ``options["lora"]``.

        Args:
            items: List of items to encode.
            output_types: Which outputs to compute ("dense", "sparse", "multivector").
            instruction: Optional instruction for instruction-tuned models.
            is_query: Whether items are queries (True) or documents (False).
            prepared_items: Optional preprocessed items from PreprocessorRegistry.
            options: Runtime adapter options (merged from config, profile, and
                request overrides). Includes query_template, doc_template,
                default_instruction, etc. Adapters may use these to customize
                encoding behavior per-request.

        Returns:
            EncodeOutput with batched embeddings.

        Raises:
            NotImplementedError: If adapter hasn't implemented encode().
        """
        msg = f"{self.__class__.__name__} does not implement encode()"
        raise NotImplementedError(msg)

    def score(
        self,
        query: Item,
        items: list[Item],
        *,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> list[float]:
        """Score items against a query using a reranker.

        Args:
            query: Query item.
            items: List of items to score against the query.
            instruction: Optional instruction.
            options: Runtime options (config defaults -> profile -> request overrides).

        Returns:
            List of scores, one per item.

        Raises:
            NotImplementedError: If model doesn't support score.
        """
        msg = f"{self.__class__.__name__} does not support score()"
        raise NotImplementedError(msg)

    def score_pairs(
        self,
        queries: list[Item],
        docs: list[Item],
        *,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> "ScoreOutput":
        """Score (query, doc) pairs in a batch.

        This is the batched version of score() used by the worker for
        cross-request batching. Pairs from different requests can be
        batched together for GPU efficiency.

        Args:
            queries: Query items (parallel to docs).
            docs: Document items to score.
            instruction: Optional instruction.
            options: Runtime options (config defaults -> profile -> request overrides).

        Returns:
            ScoreOutput with batched scores.

        Raises:
            NotImplementedError: If model doesn't support score.
        """
        msg = f"{self.__class__.__name__} does not support score_pairs()"
        raise NotImplementedError(msg)

    def extract(
        self,
        items: list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        prepared_items: list[Any] | None = None,
    ) -> "ExtractOutput":
        """Extract structured data from items.

        Args:
            items: List of items to extract from.
            labels: Entity labels for NER (e.g., ["person", "organization"]).
            output_schema: Schema for structured extraction.
            instruction: Optional instruction.
            options: Adapter options to override model config defaults.
                    Common options: threshold, top_k, flat_ner, multi_label.
            prepared_items: Pre-processed items with payloads ready for inference.
                    Used by vision adapters (Florence-2, Donut) for CPU/GPU overlap.

        Returns:
            ExtractOutput with batched extraction results.

        Raises:
            NotImplementedError: If model doesn't support extract.
        """
        msg = f"{self.__class__.__name__} does not support extract()"
        raise NotImplementedError(msg)

    def extract_item_costs(
        self,
        items: list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> list[int] | None:
        """Per-item batching cost for an extract request, or ``None`` for the default.

        The default extract cost is each item's text length (document byte size
        for documents; see ``core.extract_cost``), which assumes one forward
        row per item. Adapters that expand one item into several model rows —
        e.g. one encoder pass per (item, question) pair — override this so the
        batcher does not over-pack their batches. Must not raise.
        """
        _ = (items, labels, output_schema, instruction, options)
        return None

    def count_input_tokens(self, items: list[Item]) -> list[int] | None:
        """Authoritative per-item input-token counts for the unit meter (§7.3).

        Shared metering seam for adapters that own their tokenization (flash
        packers, library wrappers) and therefore leave the encode preprocessor
        blind: returning the real per-item ``len(input_ids)`` here lets the
        encode/extract result path bill $/1M input tokens (§7.1) off the same
        ground-truth basis the pipeline records for adapters that tokenize in
        the preprocessor (§P3.5), with no per-adapter code.

        Default: ``None`` — leaving ``ItemOutcome.units`` unset, so the count is
        absent rather than an approximation. Concrete adapters with an
        in-process tokenizer override this (see :class:`BaseAdapter`);
        server-backed / image adapters keep the ``None`` default.
        """
        _ = items
        return None

    def count_pair_input_tokens(
        self,
        query: Item,
        docs: list[Item],
        *,
        instruction: str | None = None,
    ) -> list[int] | None:
        """Authoritative per-pair input-token counts for reranker metering (§7.3).

        Reranker analogue of :meth:`count_input_tokens`: a cross-encoder
        tokenizes each ``(query, doc)`` pair jointly, so the pair's billable
        input is the length of that joint encoding — the same basis the in-tree
        ``cross_encoder`` adapter surfaces on its ``ScoreOutput``. Lets rerankers
        that own their tokenization (flash cross-encoders) surface real counts
        without per-adapter code.

        Default ``None`` (no count); overridden by :class:`BaseAdapter`.
        """
        _ = (query, docs, instruction)
        return None

    def count_input_images(self, items: list[Item]) -> list[int] | None:
        """Authoritative per-item input-IMAGE counts for the unit meter (§7).

        Vision analogue of :meth:`count_input_tokens` for the "$ per image"
        price dimension (§7). Unlike tokens, an image count needs no model or
        tokenizer — it is simply the number of image inputs the adapter
        consumed for the item — so the default counts them straight off the
        wire ``Item`` and EVERY vision adapter (CLIP/SigLIP encode, Florence-2
        extract, …) inherits authoritative per-image metering with no
        per-adapter code.

        Returns per-item ``len(item.images)`` (``0`` for text-only items). The
        encode/extract result seam treats an all-zero total as absent so a
        pure-text request never emits a spurious ``images=0`` — the meter then
        stays on its token/reserve basis. Best-effort: never raises, since
        metering must not fail inference. Adapters that expand one input image
        into several billable tiles/crops may override this to bill the real
        count.
        """
        counts: list[int] = []
        for item in items:
            images = getattr(item, "images", None)
            counts.append(len(images) if images else 0)
        return counts

    def get_preprocessor(self) -> Any | None:
        """Get the preprocessor for this adapter if available.

        Adapters can return a preprocessor to control how preprocessing is done:

        1. **Text preprocessor** (modality="text"): For text models.
           - Flash adapters can return a TextPreprocessor that wraps their tokenizer.
             This enables using prepared_items directly without re-tokenization.
           - Library-wrapped adapters can return a CharCountPreprocessor that uses
             character count for cost estimation without actual tokenization overhead.

        2. **Image preprocessor** (modality="image"): For vision models.
           - Vision adapters (Florence-2, Donut, NemoColEmbed) return their processor
             for CPU/GPU overlap - heavy preprocessing runs in a thread pool.

        If None is returned, the default behavior applies:
        - Text models: Tokenizer is loaded from model path and registered
        - Image models: Falls back to adapter._processor attribute sniffing

        Returns:
            Preprocessor instance with `modality` property, or None for defaults.
        """
        return None

    def get_postprocessors(self) -> dict[str, Any] | None:
        """Get postprocessors for output transforms.

        Adapters can return postprocessors for converting between output types.
        For example, a ColBERT adapter might return a MUVERA postprocessor that
        converts multivector embeddings to dense vectors.

        Postprocessors are keyed by option name (e.g., "muvera", "quantize").
        The worker checks runtime options for these keys and applies the
        postprocessor if the option is present and not null.

        Example:
            {"muvera": MuveraPostprocessor(token_dim=128, config=...)}

        The MUVERA config (num_repetitions, etc.) should come from loadtime
        options to ensure projection matrices are fixed across requests.

        Returns:
            Dict mapping option names to Postprocessor instances, or None.
        """
        return None

    def max_concurrent_dispatch(self) -> int:
        """Return how many batches the worker may run through this adapter at once.

        The default of 1 keeps the worker's single-batch dispatch: one forward
        pass at a time on the inference thread. An adapter whose inference runs
        in an out-of-process engine with its own continuous batching (SGLang)
        can return more, so a batch that waits on its longest sequence does not
        hold back every request queued behind it. The worker honours values
        above 1 only when no LoRA selection is adapter-global state: for an
        adapter without LoRA support, or one that selects LoRA per request
        (see :meth:`max_loras_per_batch`).
        """
        return 1

    def extract_items_share_batches(self) -> bool:
        """Return whether extract items may share a batch while several batches are in flight.

        With :meth:`max_concurrent_dispatch` above 1 the worker and the sidecar send each
        extract item in a batch of its own, because a shared batch answers only when its
        slowest item does. An adapter whose batch is one engine call that answers every item
        together, such as short rows of one forward each, can return True: queued items then
        share a batch, which saves a call per item without making any wait for a longer one.
        """
        return False

    def extract_groups_share_one_call(self) -> bool:
        """Return whether one extract batch's configurations, LoRAs included, may be handed over together.

        An adapter that returns True implements ``prime_extract_groups`` so that it
        answers every configuration of a batch in one engine call, whatever LoRA each
        selects, and keeps each answer for the call with that configuration's own
        ``items``. The queue path then keeps a mixed-LoRA batch whole instead of
        running one batch per LoRA, and the worker primes at any dispatch width.
        """
        return False

    def max_loras_per_batch(self) -> int | None:
        """Return how many distinct LoRA selections one batch may carry, or ``None``.

        ``None``, the default, means LoRA selection is adapter-global state
        (in-process PEFT): the worker calls :meth:`set_active_lora` before
        each batch, and every batch carries one LoRA. An integer means the
        adapter selects the LoRA per request (an out-of-process engine such as
        SGLang, which takes the adapter with each call): each call reads its
        LoRA from ``options["lora"]``, :meth:`set_active_lora` only checks that
        a LoRA can be selected, and batches may mix LoRAs, up to this many
        distinct ones with the base model counting as one, as the engine's own
        per-batch limit counts them.
        """
        return None

    # -------------------------------------------------------------------------
    # LoRA Support (optional - adapters opt-in by overriding these methods)
    # -------------------------------------------------------------------------

    def supports_lora(self) -> bool:
        """Return True if this adapter supports LoRA adapters.

        Adapters that support LoRA should override this to return True and
        implement load_lora(), unload_lora(), and set_active_lora().

        Returns:
            True if LoRA is supported, False otherwise.
        """
        return False

    def lora_capability(self) -> "LoraCapability | None":
        """Return this adapter as a :class:`LoraCapability` when it supports
        LoRA, else ``None``.

        One accessor callers use in place of checking :meth:`supports_lora` and
        then calling the individual hooks. PEFT and SGLang implement this
        capability; adapters that cannot load a LoRA at runtime return ``None``.
        """
        return self if self.supports_lora() else None

    def supports_hot_lora_reload(self) -> bool:
        """Return True for background fetch and immediate ``LORA_LOADING`` retry.

        Attachment still runs under the adapter's mutation guard and can
        briefly pause inference. False waits for loading in the caller.
        """
        return False

    def lora_runtime_config(self) -> "LoraRuntimeConfig | None":
        """Describe engine-owned startup LoRAs, or use the ordinary PEFT preload path."""
        return None

    def fetch_lora(self, lora_path: str, revision: str | None = None) -> str:
        """Bring a LoRA adapter's files to one local directory, outside inference.

        Runtime LoRA adapters download and validate here, so that
        :meth:`load_lora` only attaches from local files.

        Args:
            lora_path: HuggingFace path (e.g., "org/lora-name") or local path.
            revision: Pinned 40-hex commit SHA, or ``None`` for the default branch.

        Returns:
            The local directory to pass to :meth:`load_lora` as ``source``.

        Raises:
            NotImplementedError: If adapter doesn't support LoRA.
        """
        msg = f"{self.__class__.__name__} does not support LoRA (supports_lora=False)"
        raise NotImplementedError(msg)

    def discard_lora_source(self, lora_path: str) -> None:
        """Release an unused temporary source view; ordinary shared caches stay intact."""

    def load_lora(self, lora_path: str, revision: str | None = None, *, source: str | None = None) -> int:
        """Load a LoRA adapter.

        This is called by the LoRA manager to load a new adapter. The adapter
        should be ready for use after this method returns.

        For PEFT adapters: Uses PeftModel.from_pretrained() or load_adapter().
        For SGLang adapters: Calls /load_lora_adapter HTTP endpoint.

        Args:
            lora_path: HuggingFace path (e.g., "org/lora-name") or local path.
            revision: Pinned 40-hex commit SHA from the config's
                ``loadtime.lora_paths`` dict form (#2113); ``None`` resolves
                the Hub's default branch, as before.
            source: Local directory from :meth:`fetch_lora`; ``None`` fetches first.

        Returns:
            Memory usage of the loaded LoRA in bytes.

        Raises:
            NotImplementedError: If adapter doesn't support LoRA.
            RuntimeError: If loading fails.
        """
        msg = f"{self.__class__.__name__} does not support LoRA (supports_lora=False)"
        raise NotImplementedError(msg)

    def unload_lora(self, lora_name: str) -> None:
        """Unload a LoRA adapter.

        Called during LRU eviction when max_loras is exceeded.

        For PEFT adapters: Calls peft_model.delete_adapter().
        For SGLang adapters: Calls /unload_lora_adapter HTTP endpoint.

        Args:
            lora_name: The LoRA adapter name to unload.

        Raises:
            NotImplementedError: If adapter doesn't support LoRA.
        """
        msg = f"{self.__class__.__name__} does not support LoRA (supports_lora=False)"
        raise NotImplementedError(msg)

    def set_active_lora(self, lora_name: str | None) -> None:
        """Set the active LoRA for the next inference call.

        Called before each batch to switch to the appropriate LoRA adapter.

        For PEFT adapters: Calls peft_model.set_adapter(lora_name).
        For adapters that select LoRA per request (``max_loras_per_batch()``
        is not ``None``, such as SGLang): keeps no state and raises when the
        LoRA cannot be selected now; each call reads its own LoRA.

        Args:
            lora_name: LoRA adapter name, or None for base model.
        """
        # Default is no-op - adapters that need switching should override
