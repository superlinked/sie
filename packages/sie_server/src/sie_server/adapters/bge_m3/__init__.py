"""BGE-M3 model adapter.

BGE-M3 is a multi-functional embedding model that supports:
- Dense embeddings (1024 dims)
- Sparse embeddings (lexical, SPLADE-like)
- Multi-vector embeddings (ColBERT-like)

Note: BGE-M3 uses XLMRoberta architecture which does NOT support Flash Attention 2.
This adapter always uses SDPA (Scaled Dot-Product Attention).

See: https://huggingface.co/BAAI/bge-m3
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from huggingface_hub import snapshot_download
from torch import nn
from torch.nn import functional

from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ERR_NOT_LOADED, ERR_REQUIRES_TEXT, ComputePrecision
from sie_server.adapters.bge_m3_score_mixin import BGEM3ScoreMixin
from sie_server.core.inference_output import EncodeOutput, SparseVector
from sie_server.types.inputs import InvalidInputError, Item

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast, XLMRobertaModel

logger = logging.getLogger(__name__)


class BGEM3Adapter(BGEM3ScoreMixin, BaseAdapter):
    """Adapter for BAAI/bge-m3 model.

    This adapter uses direct PyTorch inference with Flash Attention 2
    for optimal performance (dense, sparse, and multi-vector outputs).

    Scoring (`/v1/score`) is supported via :class:`BGEM3ScoreMixin`, which
    composes scores from the encoder outputs (dense / sparse / multivector).
    """

    spec = AdapterSpec(
        inputs=("text",),
        outputs=("dense", "sparse", "multivector", "score"),
        dense_dim=1024,
        sparse_dim=250002,
        multivector_dim=1024,
        unload_fields=("_model", "_tokenizer", "_colbert_linear", "_sparse_linear"),
    )

    # BGE-M3 specific dimensions
    DENSE_DIM = 1024
    SPARSE_DIM = 250002  # Vocabulary size
    MULTIVECTOR_DIM = 1024  # Per-token dimension

    def __init__(
        self,
        model_name_or_path: str | Path = "BAAI/bge-m3",
        *,
        normalize: bool = True,
        max_seq_length: int = 8192,
        compute_precision: ComputePrecision | None = None,
        revision: str | None = None,
        **kwargs: Any,  # Accept extra args from loader (e.g., pooling)
    ) -> None:
        """Initialize the adapter.

        Args:
            model_name_or_path: HuggingFace model ID or local path.
            normalize: Whether to L2-normalize dense embeddings.
            max_seq_length: Maximum sequence length (default 8192).
            compute_precision: Compute precision. None (default) selects fp32 off-CUDA
                (safe on MPS) and bfloat16 on CUDA; set explicitly to override (e.g.
                float16 to opt a curated model into fp16 on MPS).
            revision: Optional HuggingFace revision/branch/commit SHA to pin when
                loading model artifacts. Forwarded to ``from_pretrained(..., revision=...)``.
            **kwargs: Additional arguments (ignored, for compatibility).
        """
        _ = kwargs  # Unused, but accepted for loader compatibility
        self._model_name_or_path = str(model_name_or_path)
        self._normalize = normalize
        self._max_seq_length = max_seq_length
        self._compute_precision = compute_precision
        self._revision = revision

        self._model: XLMRobertaModel | None = None
        self._tokenizer: PreTrainedTokenizerFast | None = None
        self._colbert_linear: nn.Linear | None = None
        self._sparse_linear: nn.Linear | None = None
        self._device: str | None = None

    def load(self, device: str) -> None:
        """Load the model onto the specified device.

        Args:
            device: Device string (e.g., "cuda:0", "cpu").
        """
        from transformers import AutoModel, AutoTokenizer

        self._device = device

        # Determine dtype and attention implementation
        dtype, attn_impl = self._resolve_dtype_and_attn(device)

        logger.info(
            "Loading %s on device=%s with dtype=%s, attn=%s",
            self._model_name_or_path,
            device,
            dtype,
            attn_impl,
        )

        shared_kwargs: dict[str, Any] = {}
        if self._revision is not None:
            shared_kwargs["revision"] = self._revision

        # Load tokenizer (fast Rust tokenizer)
        install_transformers_security_fixes()
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name_or_path, **shared_kwargs)

        # Load base model with Flash Attention 2 if available
        self._model = AutoModel.from_pretrained(
            self._model_name_or_path,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
            **shared_kwargs,
        )
        self._model.to(device)
        self._model.eval()

        # Load colbert and sparse linear layers
        self._load_linear_layers(self._model_name_or_path, dtype, device)

    def _resolve_dtype_and_attn(self, device: str) -> tuple[torch.dtype, str]:
        """Resolve dtype and attention implementation based on device and config.

        Note: BGE-M3 uses XLMRoberta architecture which does NOT support Flash Attention 2.
        This method always returns "sdpa" for attention implementation.

        Returns:
            Tuple of (torch.dtype, attention_implementation string).
        """
        # Map precision to dtype
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        # Default fp32 off-CUDA (safe on CPU/MPS); honor an explicit compute_precision
        # everywhere so curated Mac models can opt into fp16 on MPS. CUDA keeps bf16.
        precision = self._compute_precision
        if precision is None:
            precision = "bfloat16" if device.startswith("cuda") else "float32"
        # NOTE: bf16 is coerced to fp16 on MPS at the loader (MPS bf16 is incomplete
        # in torch and hangs XLM-RoBERTa load), so ``precision`` is never bf16 here on
        # MPS via the serving path. See core/loader.load_adapter.
        dtype = dtype_map.get(precision, torch.float32)

        # XLMRoberta (BGE-M3) does not support Flash Attention 2, always use SDPA
        return dtype, "sdpa"

    def _load_linear_layers(self, model_path: str, dtype: torch.dtype, device: str) -> None:
        """Load the colbert and sparse linear layers from checkpoint.

        BGE-M3 has additional linear layers for multi-vector and sparse outputs.
        """
        hidden_size = self._model.config.hidden_size  # type: ignore

        # Resolve the actual directory: could be a local path or HF model ID
        base_path = Path(model_path)
        if not base_path.is_dir():
            base_path = Path(
                snapshot_download(
                    model_path,
                    revision=self._revision,
                    allow_patterns=["colbert_linear.pt", "sparse_linear.pt"],
                )
            )

        # ColBERT linear: hidden_size -> hidden_size (1024 -> 1024)
        colbert_path = base_path / "colbert_linear.pt"
        if colbert_path.exists():
            self._colbert_linear = nn.Linear(hidden_size, hidden_size)
            state_dict = torch.load(colbert_path, map_location=device, weights_only=True)
            self._colbert_linear.load_state_dict(state_dict)
            self._colbert_linear.to(device=device, dtype=dtype)
            self._colbert_linear.eval()
        else:
            logger.warning("colbert_linear.pt not found at %s", base_path)

        # Sparse linear: hidden_size -> 1 (for token weights)
        sparse_path = base_path / "sparse_linear.pt"
        if sparse_path.exists():
            self._sparse_linear = nn.Linear(hidden_size, 1)
            state_dict = torch.load(sparse_path, map_location=device, weights_only=True)
            self._sparse_linear.load_state_dict(state_dict)
            self._sparse_linear.to(device=device, dtype=dtype)
            self._sparse_linear.eval()
        else:
            logger.warning("sparse_linear.pt not found at %s", base_path)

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
            output_types: Which outputs to return ("dense", "sparse", "multivector").
            instruction: Optional instruction (not commonly used with BGE-M3).
            is_query: Whether items are queries (affects instruction handling).
            prepared_items: Not used by this adapter.

        Returns:
            EncodeOutput with requested output types.
        """
        self._check_loaded()
        if self._model is None or self._tokenizer is None:
            raise RuntimeError(ERR_NOT_LOADED)

        self._validate_output_types(output_types)

        # Resolve runtime options (config defaults -> profile -> request overrides)
        opts = options or {}
        normalize = opts.get("normalize", self._normalize)

        texts = self._extract_texts(items, instruction)

        # Tokenize
        inputs = self._tokenizer(
            texts,
            max_length=self._max_seq_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self._device)

        # Forward pass
        with torch.inference_mode():
            outputs = self._model(**inputs, return_dict=True)
            last_hidden_state = outputs.last_hidden_state

            results = self._compute_embeddings(
                last_hidden_state,
                inputs["input_ids"],
                inputs["attention_mask"],
                output_types,
                normalize=normalize,
            )

        output = self._to_encode_output(results, output_types, len(items), is_query)
        # Unit-meter seam (same rationale as bge_m3_flash): this adapter owns
        # tokenization, so the real per-item token counts exist only here.
        # ``padding=True`` pads input_ids, so per-item counts come from the
        # attention mask (identical to the unpadded tokenizer length).
        output.extra["input_token_counts"] = [int(n) for n in inputs["attention_mask"].sum(dim=1).tolist()]
        return output

    def _validate_output_types(self, output_types: list[str]) -> None:
        """Validate that output types are supported."""
        unsupported = set(output_types) - {"dense", "sparse", "multivector"}
        if unsupported:
            msg = f"Unsupported output types: {unsupported}"
            raise ValueError(msg)

    def _extract_texts(self, items: list[Item], instruction: str | None) -> list[str]:
        """Extract texts from items, optionally prepending instruction."""
        texts = []
        for item in items:
            if item.text is None:
                raise InvalidInputError(ERR_REQUIRES_TEXT.format(adapter_name="BGEM3Adapter"))
            text = item.text
            if instruction is not None:
                text = f"{instruction} {text}"
            texts.append(text)
        return texts

    def _compute_embeddings(
        self,
        last_hidden_state: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_types: list[str],
        *,
        normalize: bool | None = None,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | list[dict[int, float]]]:
        """Compute requested embeddings from the model output."""
        normalize = normalize if normalize is not None else self._normalize
        results: dict[str, torch.Tensor | list[torch.Tensor] | list[dict[int, float]]] = {}

        if "dense" in output_types:
            # CLS pooling
            dense_vecs = last_hidden_state[:, 0]
            if normalize:
                dense_vecs = functional.normalize(dense_vecs, p=2, dim=-1)
            results["dense"] = dense_vecs

        if "sparse" in output_types and self._sparse_linear is not None:
            # Token weights via sparse linear
            token_weights = torch.relu(self._sparse_linear(last_hidden_state)).squeeze(-1)
            results["sparse"] = self._compute_sparse_weights(token_weights, input_ids)

        if "multivector" in output_types and self._colbert_linear is not None:
            # ColBERT vectors (skip CLS token)
            colbert_vecs = self._colbert_linear(last_hidden_state[:, 1:])
            # Mask padding tokens
            mask = attention_mask[:, 1:].unsqueeze(-1).float()
            colbert_vecs = colbert_vecs * mask
            if normalize:
                colbert_vecs = functional.normalize(colbert_vecs, p=2, dim=-1)
            results["multivector"] = colbert_vecs

        return results

    def _compute_sparse_weights(
        self,
        token_weights: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> list[dict[int, float]]:
        """Compute sparse lexical weights per item.

        Returns list of {token_id: weight} dicts.
        """
        # Get special token IDs to exclude
        self._check_loaded()
        if self._tokenizer is None:
            raise RuntimeError(ERR_NOT_LOADED)
        special_tokens = {
            self._tokenizer.cls_token_id,
            self._tokenizer.eos_token_id,
            self._tokenizer.pad_token_id,
            self._tokenizer.unk_token_id,
        }
        special_tokens.discard(None)

        batch_size = token_weights.shape[0]
        results = []

        for i in range(batch_size):
            weights = token_weights[i].float().cpu().numpy()
            ids = input_ids[i].cpu().numpy()

            # Build sparse dict: max weight per unique token
            sparse_dict: dict[int, float] = {}
            for tid, weight in zip(ids, weights, strict=True):
                if tid in special_tokens or weight <= 0:
                    continue
                tid_int = int(tid)
                if tid_int not in sparse_dict or weight > sparse_dict[tid_int]:
                    sparse_dict[tid_int] = float(weight)

            results.append(sparse_dict)

        return results

    def _to_encode_output(
        self,
        embeddings: dict[str, Any],
        output_types: list[str],
        batch_size: int,
        is_query: bool,
    ) -> EncodeOutput:
        """Convert embeddings dict to EncodeOutput."""
        dense_np = None
        sparse_list = None
        multivector_list = None

        if "dense" in output_types and "dense" in embeddings:
            dense_np = embeddings["dense"].float().cpu().numpy()

        if "sparse" in output_types and "sparse" in embeddings:
            sparse_list = []
            for weights in embeddings["sparse"]:
                if weights:
                    indices = np.array(list(weights.keys()), dtype=np.int32)
                    values = np.array(list(weights.values()), dtype=np.float32)
                else:
                    indices = np.array([], dtype=np.int32)
                    values = np.array([], dtype=np.float32)
                sparse_list.append(SparseVector(indices=indices, values=values))

        if "multivector" in output_types and "multivector" in embeddings:
            multivec_tensor = embeddings["multivector"]
            multivector_list = []
            for i in range(batch_size):
                vecs = multivec_tensor[i].float().cpu().numpy()
                # Remove zero-padded vectors
                non_zero = np.any(vecs != 0, axis=-1)
                multivector_list.append(vecs[non_zero])

        return EncodeOutput(
            dense=dense_np,
            sparse=sparse_list,
            multivector=multivector_list,
            batch_size=batch_size,
            is_query=is_query,
            dense_dim=self.DENSE_DIM if dense_np is not None else None,
            multivector_token_dim=self.MULTIVECTOR_DIM if multivector_list is not None else None,
        )
