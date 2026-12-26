"""SentenceTransformer-based model adapters.

This module provides adapters for models compatible with the sentence-transformers library:
- SentenceTransformerDenseAdapter: For dense embedding models (SentenceTransformer class)
- SentenceTransformerSparseAdapter: For sparse embedding models (SparseEncoder class)

For models that output both dense and sparse (like BGE-M3), use BGEM3Adapter.
"""

from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, SparseEncoder
from sentence_transformers.base.modules import Transformer

from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._sentence_transformer_input import text_input
from sie_server.adapters._sentence_transformer_trust import load_sentence_transformer
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._types import ERR_NOT_LOADED, ERR_REQUIRES_TEXT, ComputePrecision
from sie_server.core.inference_output import EncodeOutput, SparseVector
from sie_server.types.inputs import InvalidInputError, Item


def _library_max_seq_length(model: Any) -> int | None:
    """Window a loaded sentence-transformers model truncates every input to.

    Known only when the library's own ``Transformer`` module tokenizes with its
    default settings, which truncate. A router, a static embedding, a
    checkpoint's own module or custom ``processing_kwargs`` may not cut there.
    """
    if model is None:
        return None
    module = model[0]
    if getattr(type(module), "preprocess", None) is not Transformer.preprocess or module.processing_kwargs:
        return None
    value = module.max_seq_length
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


class SentenceTransformerDenseAdapter(BaseAdapter):
    """Adapter for dense sentence-transformers models.

    Uses the SentenceTransformer class for models like BGE, E5, GTE, all-MiniLM, etc.
    These models output dense (fixed-dimension) vector embeddings.
    """

    spec = AdapterSpec(
        inputs=("text",),
        outputs=("dense",),
        unload_fields=("_model", "_dense_dim"),
    )

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        trust_remote_code: bool = True,
        normalize: bool = True,
        max_seq_length: int | None = None,
        compute_precision: ComputePrecision = "float16",
        config_kwargs: dict[str, Any] | None = None,
        revision: str | None = None,
        **kwargs: Any,  # Accept extra args from loader (e.g., pooling)
    ) -> None:
        """Initialize the adapter.

        Args:
            model_name_or_path: HuggingFace model ID or local path.
            trust_remote_code: Whether to trust remote code in model files.
            normalize: Whether to L2-normalize embeddings.
            max_seq_length: Override default max sequence length.
            compute_precision: Compute precision (ignored, sentence-transformers handles internally).
            config_kwargs: Additional kwargs passed to model config (e.g., for models
                with custom code that need specific settings like
                {"use_memory_efficient_attention": False, "unpad_inputs": False}).
            revision: Optional HuggingFace revision/branch/commit SHA to pin when
                loading model artifacts.
            **kwargs: Additional arguments (ignored, for compatibility).
        """
        _ = kwargs  # Unused, but accepted for loader compatibility
        self._model_name_or_path = str(model_name_or_path)
        self._trust_remote_code = trust_remote_code
        self._normalize = normalize
        self._max_seq_length = max_seq_length
        self._config_kwargs = config_kwargs
        self._revision = revision

        self._model: SentenceTransformer | None = None
        self._device: str | None = None
        self._dense_dim: int | None = None

    def load(self, device: str) -> None:
        """Load the model onto the specified device.

        Args:
            device: Device string (e.g., "cuda:0", "cpu").
        """
        self._device = device
        load_kwargs: dict[str, Any] = {
            "device": device,
            "trust_remote_code": self._trust_remote_code,
            "config_kwargs": self._config_kwargs,
        }
        # Omit revision unless pinned so the library default (main) is unchanged.
        if self._revision is not None:
            load_kwargs["revision"] = self._revision
        self._model = load_sentence_transformer(SentenceTransformer, self._model_name_or_path, **load_kwargs)

        if self._max_seq_length is not None:
            self._model.max_seq_length = self._max_seq_length

        self._dense_dim = self._model.get_embedding_dimension()

    # The wrapped library model owns the tokenizer and the window it
    # truncates to; expose both for input-window detection only. Metering
    # hooks stay untouched, so usage reporting does not change.
    def _truncation_tokenizer(self) -> Any | None:
        return getattr(self._model, "tokenizer", None) if self._model is not None else None

    def _truncation_max_length(self) -> int | None:
        return _library_max_seq_length(self._model)

    def warmup(self) -> None:
        if self._model is None:
            return
        _ = self._model.encode(["warmup"], convert_to_numpy=True, show_progress_bar=False)

    def encode(
        self,
        items: list[Item],
        output_types: list[str],
        *,
        instruction: str | None = None,
        is_query: bool = False,
        prepared_items: Any = None,
        options: dict[str, Any] | None = None,
    ) -> EncodeOutput:
        """Run inference returning standardized batched output.

        Args:
            items: List of items to encode.
            output_types: Should contain "dense".
            instruction: Optional instruction prefix for instruction-tuned models.
            is_query: Whether items are queries. If True and model has a "query" prompt,
                uses it. If False and model has a "document" prompt, uses it.
            prepared_items: Not used by this adapter.

        Returns:
            EncodeOutput with dense embeddings.

        Raises:
            RuntimeError: If model not loaded.
            ValueError: If output_types contains unsupported types.
        """
        self._check_loaded()
        if self._model is None:
            raise RuntimeError(ERR_NOT_LOADED)

        unsupported = set(output_types) - {"dense"}
        if unsupported:
            msg = f"Unsupported output types: {unsupported}. This model only supports 'dense'."
            raise ValueError(msg)

        # Resolve runtime options (query_template / doc_template)
        opts = options or {}
        query_template = opts.get("query_template")
        doc_template = opts.get("doc_template")
        default_instruction = opts.get("default_instruction")
        template_instruction = instruction if instruction is not None else default_instruction
        normalize = bool(opts.get("normalize", self._normalize))

        texts = [self._extract_text(item) for item in items]

        # Apply query/doc template from runtime options if provided
        template = query_template if is_query else doc_template
        if template:
            texts = [template.format(text=text, instruction=template_instruction or "") for text in texts]
            prompt_name = None
        else:
            # Determine prompt_name based on is_query and model's available prompts
            prompt_name = None
            if self._model.prompts:
                if is_query and "query" in self._model.prompts:
                    prompt_name = "query"
                elif not is_query and "document" in self._model.prompts:
                    prompt_name = "document"

            # A configured default instruction is query-specific. Explicit
            # per-request instructions retain the existing fallback behavior.
            fallback_instruction = instruction
            if fallback_instruction is None and is_query:
                fallback_instruction = default_instruction
            if fallback_instruction is not None and prompt_name is None:
                texts = [f"{fallback_instruction} {text}" for text in texts]

        with torch.inference_mode():
            embeddings: np.ndarray = self._model.encode(
                [text_input(self._model, text) for text in texts],
                prompt_name=prompt_name,
                normalize_embeddings=normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        return EncodeOutput(
            dense=embeddings,
            batch_size=len(items),
            is_query=is_query,
            dense_dim=self._dense_dim,
        )

    def _extract_text(self, item: Item) -> str:
        """Extract text from an item."""
        if item.text is None:
            raise InvalidInputError(ERR_REQUIRES_TEXT.format(adapter_name="SentenceTransformer adapters"))
        return item.text


class SentenceTransformerSparseAdapter(BaseAdapter):
    """Adapter for sparse sentence-transformers models.

    Uses the SparseEncoder class for models like SPLADE that output sparse
    (variable-dimension, mostly-zero) vector embeddings.
    """

    spec = AdapterSpec(
        inputs=("text",),
        outputs=("sparse",),
        unload_fields=("_model", "_sparse_dim"),
    )

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        trust_remote_code: bool = True,
        max_seq_length: int | None = None,
        compute_precision: ComputePrecision = "float16",
        revision: str | None = None,
        **kwargs: Any,  # Accept extra args from loader (e.g., pooling)
    ) -> None:
        """Initialize the adapter.

        Args:
            model_name_or_path: HuggingFace model ID or local path.
            trust_remote_code: Whether to trust remote code in model files.
            max_seq_length: Override default max sequence length.
            compute_precision: Compute precision (ignored, sentence-transformers handles internally).
            revision: Optional HuggingFace revision/branch/commit SHA to pin when
                loading model artifacts.
            **kwargs: Additional arguments (ignored, for compatibility).
        """
        _ = kwargs  # Unused, but accepted for loader compatibility
        self._model_name_or_path = str(model_name_or_path)
        self._trust_remote_code = trust_remote_code
        self._max_seq_length = max_seq_length
        self._revision = revision

        self._model: SparseEncoder | None = None
        self._device: str | None = None
        self._sparse_dim: int | None = None

    def load(self, device: str) -> None:
        """Load the model onto the specified device.

        Args:
            device: Device string (e.g., "cuda:0", "cpu").
        """
        self._device = device
        load_kwargs: dict[str, Any] = {
            "device": device,
            "trust_remote_code": self._trust_remote_code,
        }
        # Omit revision unless pinned so the library default (main) is unchanged.
        if self._revision is not None:
            load_kwargs["revision"] = self._revision
        self._model = load_sentence_transformer(SparseEncoder, self._model_name_or_path, **load_kwargs)

        if self._max_seq_length is not None:
            self._model.max_seq_length = self._max_seq_length

        # Sparse dim is vocabulary size
        self._sparse_dim = self._model.get_embedding_dimension()

    # The wrapped library model owns the tokenizer and the window it
    # truncates to; expose both for input-window detection only. Metering
    # hooks stay untouched, so usage reporting does not change.
    def _truncation_tokenizer(self) -> Any | None:
        return getattr(self._model, "tokenizer", None) if self._model is not None else None

    def _truncation_max_length(self) -> int | None:
        return _library_max_seq_length(self._model)

    def encode(
        self,
        items: list[Item],
        output_types: list[str],
        *,
        instruction: str | None = None,
        is_query: bool = False,
        prepared_items: Any = None,
        options: dict[str, Any] | None = None,
    ) -> EncodeOutput:
        """Run inference returning standardized batched output.

        Args:
            items: List of items to encode.
            output_types: Should contain "sparse".
            instruction: Optional instruction/prompt for the encoder.
            is_query: Whether items are queries (uses encode_query vs encode_document).
            prepared_items: Not used by this adapter.

        Returns:
            EncodeOutput with sparse embeddings.

        Raises:
            RuntimeError: If model not loaded.
            ValueError: If output_types contains unsupported types.
        """
        self._check_loaded()
        if self._model is None:
            raise RuntimeError(ERR_NOT_LOADED)

        unsupported = set(output_types) - {"sparse"}
        if unsupported:
            msg = f"Unsupported output types: {unsupported}. This model only supports 'sparse'."
            raise ValueError(msg)

        texts = [self._extract_text(item) for item in items]

        with torch.inference_mode():
            # SparseEncoder has separate methods for query vs document
            # Use sparse COO tensor output for efficiency
            if is_query:
                embeddings = self._model.encode_query(
                    [text_input(self._model, text, task="query") for text in texts],
                    prompt=instruction,
                    convert_to_tensor=True,
                    convert_to_sparse_tensor=True,
                )
            else:
                embeddings = self._model.encode_document(
                    [text_input(self._model, text, task="document") for text in texts],
                    prompt=instruction,
                    convert_to_tensor=True,
                    convert_to_sparse_tensor=True,
                )

        # Convert sparse COO tensor to our format (indices + values per item)
        # embeddings is a sparse COO tensor with shape [batch, vocab_size]
        # indices[0] = row indices, indices[1] = column indices (token IDs)
        embeddings = cast("torch.Tensor", embeddings)
        sparse_indices = embeddings._indices()
        sparse_values = embeddings._values()

        sparse_list = []
        for i in range(len(items)):
            # Get entries for this item (where row index == i)
            item_mask = sparse_indices[0] == i
            token_ids = sparse_indices[1][item_mask].cpu().numpy().astype(np.int32)
            weights = sparse_values[item_mask].cpu().numpy().astype(np.float32)
            sparse_list.append(SparseVector(indices=token_ids, values=weights))

        return EncodeOutput(
            sparse=sparse_list,
            batch_size=len(items),
            is_query=is_query,
        )

    def _extract_text(self, item: Item) -> str:
        """Extract text from an item."""
        if item.text is None:
            raise InvalidInputError(ERR_REQUIRES_TEXT.format(adapter_name="SentenceTransformer adapters"))
        return item.text
