from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
from torch.nn import functional

from sie_server.adapters._flash_base import FlashBaseAdapter
from sie_server.adapters._modernbert_flash import (
    modernbert_rope_cos_sin,
    modernbert_rope_theta,
    parse_fused_rope,
    run_modernbert_flash_layers,
)
from sie_server.adapters._modernbert_flash_graphs import (
    VarlenGraphRunner,
    graph_runner,
    modernbert_encoder,
    parse_graph_mode,
)
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ERR_NOT_LOADED, ComputePrecision, PoolingStrategy
from sie_server.adapters._utils import (
    extract_texts,
    resolve_embedding_options,
    resolve_query_instruction,
    validate_output_types,
)
from sie_server.adapters.peft_lora_mixin import PEFTLoRAMixin
from sie_server.core.inference_output import EncodeOutput
from sie_server.types.inputs import Item

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

_ERR_CPU_NOT_SUPPORTED = "ModernBERTFlashAdapter requires CUDA for Flash Attention."


class ModernBERTFlashAdapter(PEFTLoRAMixin, FlashBaseAdapter):
    """Dense embedding adapter for ModernBERT with RoPE and Flash Attention 2 varlen.

    Combines the ModernBERT forward pass (pre-norm, fused QKV, RoPE,
    tok_embeddings) from ColBERTModernBERTFlashAdapter with dense output
    pooling (CLS/mean + normalize + runtime options) from BertFlashAdapter.

    Works with ModernBERT-based dense embedding models (gte-modernbert-base,
    granite-embedding-english-r2, granite-embedding-small-english-r2).
    """

    fallback_adapter_path: ClassVar[str | None] = "sentence_transformer:SentenceTransformerDenseAdapter"

    spec = AdapterSpec(
        inputs=("text",),
        outputs=("dense",),
        unload_fields=("_model", "_tokenizer", "_dense_dim", "_graphs"),
    )

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        normalize: bool = True,
        max_seq_length: int = 8192,
        compute_precision: ComputePrecision = "bfloat16",
        pooling: PoolingStrategy = "cls",
        query_template: str | None = None,
        doc_template: str | None = None,
        trust_remote_code: bool = True,
        revision: str | None = None,
        cuda_graphs: str | bool = "off",
        fused_rope: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the adapter.

        Args:
            model_name_or_path: HuggingFace model ID or local path.
            normalize: Whether to L2-normalize dense embeddings.
            max_seq_length: Maximum sequence length.
            compute_precision: Compute precision (bfloat16 recommended).
            pooling: Pooling strategy - "cls" or "mean".
            query_template: Optional template for queries, e.g. "query: {text}".
            doc_template: Optional template for documents, e.g. "passage: {text}".
            trust_remote_code: Whether to trust remote code for model/tokenizer.
            revision: Optional HuggingFace revision/branch/commit SHA to pin when
                loading model artifacts. Forwarded to ``from_pretrained(..., revision=...)``.
            cuda_graphs: "off" (the default) or "bucketed": whether forwards
                replay the encoder as CUDA graphs (see
                ``sie_server.adapters._modernbert_flash_graphs``). An operator
                setting, fixed at load.
            fused_rope: Whether queries and keys are rotated by one fused kernel
                on CUDA (see ``run_modernbert_flash_layers``) instead of
                PyTorch elementwise operations. An operator setting, fixed at
                load; a model's profile enables it only where it is at least as
                accurate against float32 (see the server README).
            **kwargs: Additional arguments (ignored, for compatibility).

        Raises:
            ValueError: If ``cuda_graphs`` is not "off" or "bucketed", or
                ``fused_rope`` is not a boolean.
        """
        _ = kwargs
        self._cuda_graphs = parse_graph_mode(cuda_graphs, adapter="ModernBERTFlashAdapter")
        self._fused_rope = parse_fused_rope(fused_rope, adapter="ModernBERTFlashAdapter")
        self._model_name_or_path = str(model_name_or_path)
        self._normalize = normalize
        self._max_seq_length = max_seq_length
        self._compute_precision = compute_precision
        self._pooling = pooling
        self._query_template = query_template
        self._doc_template = doc_template
        self._trust_remote_code = trust_remote_code
        self._revision = revision

        self._model: Any = None
        self._tokenizer: PreTrainedTokenizerFast | None = None
        self._device: str | None = None
        self._dense_dim: int | None = None
        # Replays the encoder as CUDA graphs, when the operator enabled them.
        self._graphs: VarlenGraphRunner | None = None

    def load(self, device: str) -> None:
        """Load the model onto the specified device.

        Args:
            device: Device string (must be "cuda" or "cuda:X").

        Raises:
            RuntimeError: If device is not CUDA.
        """
        if not device.startswith("cuda"):
            raise RuntimeError(_ERR_CPU_NOT_SUPPORTED)

        from transformers import AutoModel, AutoTokenizer

        self._device = device
        dtype = self._resolve_dtype()

        logger.info(
            "Loading ModernBERT %s on device=%s with dtype=%s, pooling=%s",
            self._model_name_or_path,
            device,
            dtype,
            self._pooling,
        )

        shared_kwargs: dict[str, Any] = {"trust_remote_code": self._trust_remote_code}
        if self._revision is not None:
            shared_kwargs["revision"] = self._revision

        install_transformers_security_fixes()
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_name_or_path,
            **shared_kwargs,
        )

        # Load model with eager attention — we handle flash attention manually
        self._model = AutoModel.from_pretrained(
            self._model_name_or_path,
            torch_dtype=dtype,
            attn_implementation="eager",
            **shared_kwargs,
        )
        self._model.to(device)
        self._model.eval()

        self._dense_dim = self._model.config.hidden_size

        logger.debug("ModernBERT hidden_size: %d", self._dense_dim)

        # Clamp configured max_seq_length to whatever the tokenizer/model
        # actually support to avoid OOB position embeddings on long inputs.
        self._max_seq_length = self._resolve_tokenizer_ceiling(
            self._tokenizer,
            self._model,
            self._max_seq_length,
        )
        self._graphs = self._graph_runner(dtype)

    def _graph_runner(self, dtype: torch.dtype) -> VarlenGraphRunner | None:
        """The CUDA graph runner for the loaded model; None when graphs are off."""
        if self._device is None or self._tokenizer is None:
            return None
        model, window, fused_rope = self._model, self._max_seq_length, self._fused_rope
        return graph_runner(
            lambda: modernbert_encoder(model, window=window, dtype=dtype, fused_rope=fused_rope),
            mode=self._cuda_graphs,
            device=self._device,
            hidden_size=model.config.hidden_size,
            dtype=dtype,
            window=window,
            pad_token_id=self._tokenizer.pad_token_id,
            name=self._model_name_or_path,
        )

    def warmup(self) -> None:
        # Warmup flash attention kernels
        logger.info("Warming up CUDA kernels...")
        warmup_items = [Item(text="warmup")]
        self.encode(warmup_items, ["dense"])
        logger.info("Warmup complete")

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
        """Run inference returning dense embeddings.

        Args:
            items: List of items to encode.
            output_types: Which outputs to compute (only "dense" supported).
            instruction: Optional instruction prefix. For queries, ``None``
                falls back to the ``default_instruction`` runtime option.
            is_query: Whether items are queries (affects template selection).
            prepared_items: Not used by this adapter.
            options: Runtime options for normalize, pooling, templates.

        Returns:
            EncodeOutput with dense embeddings.
        """
        self._check_loaded()
        if self._tokenizer is None:
            raise RuntimeError(ERR_NOT_LOADED)

        validate_output_types(output_types, {"dense"}, "ModernBERTFlashAdapter")

        # Resolve runtime options (config defaults -> profile -> request overrides)
        normalize, pooling, query_template, doc_template = resolve_embedding_options(
            options,
            default_normalize=self._normalize,
            default_pooling=self._pooling,
            default_query_template=self._query_template,
            default_doc_template=self._doc_template,
        )

        texts = extract_texts(
            items,
            resolve_query_instruction(instruction, options, is_query=is_query),
            is_query=is_query,
            query_template=query_template,
            doc_template=doc_template,
            err_msg="ModernBERTFlashAdapter requires text input",
        )

        # Batch tokenization — single call instead of per-text loop
        batch_encoding = self._tokenizer(
            texts,
            max_length=self._max_seq_length,
            truncation=True,
            padding=False,
            return_attention_mask=False,
        )

        # Extract input_ids as lists and compute seq_lengths
        input_ids_lists = batch_encoding["input_ids"]
        seq_lengths = [len(ids) for ids in input_ids_lists]

        dense_np = self._encode_graphed(input_ids_lists, seq_lengths, normalize=normalize, pooling=pooling)
        if dense_np is None:
            dense_np = self._encode_eager(input_ids_lists, seq_lengths, normalize=normalize, pooling=pooling)
        output = EncodeOutput(
            dense=dense_np,
            batch_size=len(items),
            is_query=is_query,
            dense_dim=self._dense_dim,
        )
        # Unit-meter seam (§7.3): this adapter owns tokenization (the registry
        # preprocessor for flash adapters is a char-count ESTIMATOR) AND applies
        # the model's query/doc template before tokenizing (e.g. modernbert-embed's
        # ``search_query:``/``search_document:``), so the real post-template,
        # post-truncation per-item token counts exist only here. ``seq_lengths``
        # is the exact ``len(input_ids)`` the model processed; expose it through
        # ``EncodeOutput.extra`` (the designated adapter-extension point) aligned
        # 1:1 with ``items``. The encode pipeline forwards these for metering, in
        # preference to the base ``count_input_tokens`` fallback which re-tokenizes
        # raw ``item.text`` and would undercount by the template's tokens (a no-op
        # for templateless models like gte-modernbert/granite). Mirrors ``bert_flash``.
        output.extra["input_token_counts"] = [int(n) for n in seq_lengths]
        return output

    def _encode_graphed(
        self,
        input_ids_lists: list[list[int]],
        seq_lengths: list[int],
        *,
        normalize: bool,
        pooling: str,
    ) -> np.ndarray | None:
        """Dense vectors from a replayed CUDA graph; None when the forward runs eagerly.

        A request with a LoRA adapter active runs eagerly, and records no
        graph. Loaded adapters that are not active run only their base
        layers, so base requests replay the graphs.
        """
        if self._graphs is None or self._active_lora is not None:
            return None
        flat_ids = [token for ids in input_ids_lists for token in ids]
        with torch.inference_mode():
            return self._graphs.run(
                flat_ids,
                seq_lengths,
                lambda packed: self._pool_to_numpy(
                    packed.hidden, packed.cu_seqlens, seq_lengths, None, normalize=normalize, pooling=pooling
                ),
            )

    def _encode_eager(
        self,
        input_ids_lists: list[list[int]],
        seq_lengths: list[int],
        *,
        normalize: bool,
        pooling: str,
    ) -> np.ndarray:
        """Dense vectors from an eager forward over the packed rows."""
        total_tokens = sum(seq_lengths)
        max_seqlen = max(seq_lengths)

        # Pack input_ids — build flat list first, create one tensor
        all_input_ids: list[int] = []
        for ids in input_ids_lists:
            all_input_ids.extend(ids)
        input_ids_packed = torch.tensor(all_input_ids, dtype=torch.long, device=self._device)

        # Build cu_seqlens with vectorized cumsum
        seq_lengths_tensor = torch.tensor(seq_lengths, dtype=torch.int32, device=self._device)
        cu_seqlens = torch.zeros(len(seq_lengths) + 1, dtype=torch.int32, device=self._device)
        cu_seqlens[1:] = torch.cumsum(seq_lengths_tensor, dim=0)

        with torch.inference_mode():
            # Build position IDs for RoPE
            position_ids_packed = self._build_position_ids(seq_lengths_tensor, total_tokens)

            # Run embeddings (tok_embeddings -> norm -> drop)
            hidden = self._run_embeddings(input_ids_packed)

            # Pre-compute RoPE cos/sin for global and local layers
            global_cos, global_sin = self._compute_rope(position_ids_packed, use_global=True)
            local_cos, local_sin = self._compute_rope(position_ids_packed, use_global=False)

            # Run transformer layers with flash attention and RoPE
            hidden = self._run_transformer_flash(
                hidden,
                cu_seqlens,
                max_seqlen,
                total_tokens,
                global_cos,
                global_sin,
                local_cos,
                local_sin,
            )

            # Apply final layer norm (ModernBERT has a final_norm after all layers)
            if hasattr(self._model, "final_norm"):
                hidden = self._model.final_norm(hidden)

            # Pool to get dense embeddings
            return self._pool_to_numpy(
                hidden, cu_seqlens, seq_lengths, seq_lengths_tensor, normalize=normalize, pooling=pooling
            )

    def _pool_to_numpy(
        self,
        hidden: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seq_lengths: list[int],
        seq_lengths_tensor: torch.Tensor | None,
        *,
        normalize: bool,
        pooling: str,
    ) -> np.ndarray:
        """Pool packed hidden states and bring the vectors to the host as float32."""
        dense_vecs = self._pool_embeddings(
            hidden,
            cu_seqlens,
            seq_lengths,
            seq_lengths_tensor=seq_lengths_tensor,
            normalize=normalize,
            pooling=pooling,
        )
        # Transfer 16-bit to CPU first, then upcast to float32 — halves GPU->CPU bandwidth
        return dense_vecs.cpu().float().numpy()

    def _build_position_ids(self, seq_lengths_tensor: torch.Tensor, total_tokens: int) -> torch.Tensor:
        """Build position IDs for packed sequences (vectorized).

        Args:
            seq_lengths_tensor: Tensor of sequence lengths on device.
            total_tokens: Total number of tokens.
        """
        offsets = torch.zeros_like(seq_lengths_tensor)
        offsets[1:] = torch.cumsum(seq_lengths_tensor[:-1], dim=0)
        flat_offsets = torch.repeat_interleave(offsets, seq_lengths_tensor)
        return (torch.arange(total_tokens, device=self._device) - flat_offsets).long()

    def _compute_rope(
        self,
        position_ids: torch.Tensor,
        *,
        use_global: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute RoPE cos/sin values for packed positions.

        ModernBERT uses different rope_theta values for global vs local attention
        layers: ``global_rope_theta`` (default 160000) for global layers and
        ``local_rope_theta`` (default 10000) for local (sliding-window) layers.
        A transformers>=5 nested ``rope_parameters`` declaration takes
        precedence over the flat attrs when present (see
        ``sie_server.adapters._modernbert_flash.nested_rope_theta``).

        Args:
            position_ids: Packed position IDs [total_tokens].
            use_global: If True, use global_rope_theta; otherwise local_rope_theta.

        Returns:
            cos, sin tensors of shape [total_tokens, head_dim].
        """
        cfg = self._model.config
        return modernbert_rope_cos_sin(
            position_ids,
            head_dim=cfg.hidden_size // cfg.num_attention_heads,
            theta=modernbert_rope_theta(cfg, use_global=use_global),
            dtype=self._resolve_dtype(),
        )

    def _run_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute embeddings for packed input (no position embeddings — RoPE in attention)."""
        embeddings = self._model.embeddings

        # ModernBERT: tok_embeddings -> norm -> drop
        hidden = embeddings.tok_embeddings(input_ids)
        if hasattr(embeddings, "norm"):
            hidden = embeddings.norm(hidden)
        if hasattr(embeddings, "drop"):
            hidden = embeddings.drop(hidden)

        return hidden

    def _run_transformer_flash(
        self,
        hidden: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        total_tokens: int,
        global_cos: torch.Tensor,
        global_sin: torch.Tensor,
        local_cos: torch.Tensor,
        local_sin: torch.Tensor,
    ) -> torch.Tensor:
        """Run transformer layers using flash_attn_varlen_func with RoPE.

        See ``sie_server.adapters._modernbert_flash.run_modernbert_flash_layers``.
        """
        return run_modernbert_flash_layers(
            self._model,
            hidden,
            cu_seqlens,
            max_seqlen,
            total_tokens,
            global_cos,
            global_sin,
            local_cos,
            local_sin,
            fused_rope=self._fused_rope,
        )

    def _pool_embeddings(
        self,
        hidden: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seq_lengths: list[int],
        *,
        seq_lengths_tensor: torch.Tensor | None = None,
        normalize: bool | None = None,
        pooling: str | None = None,
    ) -> torch.Tensor:
        """Pool hidden states to get sequence embeddings."""
        normalize = normalize if normalize is not None else self._normalize
        pooling = pooling if pooling is not None else self._pooling
        num_seqs = len(seq_lengths)

        if pooling == "cls":
            # Vectorized CLS extraction — index directly with cu_seqlens
            pooled = hidden[cu_seqlens[:-1].long()]
        else:  # mean pooling — vectorized with scatter_add in float32
            if seq_lengths_tensor is None:
                seq_lengths_tensor = torch.tensor(seq_lengths, dtype=torch.int32, device=hidden.device)
            # Create segment IDs for each token
            seg_ids = torch.repeat_interleave(
                torch.arange(num_seqs, device=hidden.device),
                seq_lengths_tensor,
            )
            # Accumulate in float32 to match torch.mean() precision behavior
            segment_sums = torch.zeros(num_seqs, hidden.shape[-1], device=hidden.device, dtype=torch.float32)
            segment_sums.scatter_add_(0, seg_ids.unsqueeze(-1).expand_as(hidden), hidden.float())
            pooled = (segment_sums / seq_lengths_tensor.unsqueeze(-1).float()).to(hidden.dtype)

        if normalize:
            pooled = functional.normalize(pooled, p=2, dim=-1)

        return pooled
