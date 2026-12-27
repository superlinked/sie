r"""PyTorch-based embedding model adapter.

This adapter provides direct PyTorch/transformers inference for embedding models,
with configurable pooling strategies and attention implementations.

Supports:
- Decoder-based models (Qwen3-Embedding, Mistral-embed, NV-Embed, etc.)
- Encoder-based models (when using CLS or mean pooling)
- Configurable attention: SDPA (default) or Flash Attention 2

Performance notes:
- SDPA is 20-25% faster for sequences <512 tokens
- FA2 is faster for sequences >512 tokens
- Default is SDPA since standard retrieval workloads have short texts

Example configurations:

    # Qwen3-Embedding (decoder, last-token pooling, instruction template)
    PyTorchEmbeddingAdapter(
        model_name_or_path="Qwen/Qwen3-Embedding-0.6B",
        pooling="last_token",
        query_template="Instruct: {instruction}\nQuery: {text}",
    )

    # Mistral-embed (decoder, last-token pooling, no template)
    PyTorchEmbeddingAdapter(
        model_name_or_path="intfloat/e5-mistral-7b-instruct",
        pooling="last_token",
    )

    # Generic encoder model (CLS pooling)
    PyTorchEmbeddingAdapter(
        model_name_or_path="BAAI/bge-base-en-v1.5",
        pooling="cls",
    )
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch.nn import functional
from transformers import AutoConfig, AutoModel, AutoTokenizer

from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ERR_NOT_LOADED, ERR_REQUIRES_TEXT, ComputePrecision
from sie_server.adapters.peft_lora_mixin import PEFTLoRAMixin
from sie_server.core.inference_output import EncodeOutput
from sie_server.types.inputs import InvalidInputError, Item

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

AttnImplementation = Literal["sdpa", "flash_attention_2", "eager"]
PoolingStrategy = Literal["last_token", "cls", "mean"]


class PyTorchEmbeddingAdapter(PEFTLoRAMixin, BaseAdapter):
    """Generic PyTorch adapter for embedding models.

    This adapter uses direct PyTorch/transformers inference with configurable
    pooling strategies and attention implementations. Works with both encoder
    and decoder architectures.

    LoRA Support:
        This adapter inherits from PEFTLoRAMixin, providing PEFT-based LoRA
        support. LoRAs are loaded via load_lora() and switched via set_active_lora().
        See peft_lora_mixin.py for implementation details.
    """

    spec = AdapterSpec(
        inputs=("text",),
        outputs=("dense",),
        unload_fields=("_model", "_tokenizer", "_dense_dim"),
    )

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        pooling: PoolingStrategy = "last_token",
        normalize: bool = True,
        max_seq_length: int = 8192,
        compute_precision: ComputePrecision | None = None,
        attn_implementation: AttnImplementation = "sdpa",
        trust_remote_code: bool = True,
        revision: str | None = None,
        query_template: str | None = None,
        doc_template: str | None = None,
        default_instruction: str | None = None,
        forward_kwargs: dict[str, Any] | None = None,
        uses_legacy_transformers_cache: bool = False,
        use_model_encode: bool = False,
        dense_dim: int | None = None,
        config_overrides: dict[str, Any] | None = None,
        dense_dim_field: str = "hidden_size",
        matryoshka_dims: list[int] | None = None,
        float16_overflows: bool = False,
    ) -> None:
        r"""Initialize the adapter.

        Args:
            model_name_or_path: HuggingFace model ID or local path.
            pooling: Pooling strategy for embeddings:
                - "last_token": Use last non-padding token (decoder models)
                - "cls": Use [CLS] token at position 0 (encoder models)
                - "mean": Mean of all non-padding tokens
            normalize: Whether to L2-normalize embeddings.
            max_seq_length: Maximum sequence length.
            compute_precision: Compute precision. None (default) selects fp32 off-CUDA
                (safe on MPS) and bfloat16 on CUDA; set explicitly to override (e.g.
                float16 to opt a curated model into fp16 on MPS).
            attn_implementation: Attention implementation. Default "sdpa".
                Use "flash_attention_2" only if inputs are consistently >512 tokens.
                Use "eager" for models that don't support SDPA (e.g., Stella).
                For typical retrieval workloads, SDPA is 20-25% faster.
            trust_remote_code: Whether to trust remote code in model files.
            revision: Optional HuggingFace revision/branch/commit SHA to pin
                when loading the tokenizer and model. If None, the default
                branch is used. Forwarded to ``from_pretrained(..., revision=...)``.
            query_template: Template for formatting queries. Use {instruction} and
                {text} placeholders. Example: "Instruct: {instruction}\nQuery: {text}"
                If None, queries are passed as-is.
            doc_template: Template for formatting documents. Use {text} placeholder.
                If None, documents are passed as-is.
            default_instruction: Default instruction when query_template uses
                {instruction} but none is provided. Example: "Given a query,
                retrieve relevant passages"
            forward_kwargs: Extra keyword arguments to pass to the model's forward
                method. Useful for models with custom parameters like GritLM's
                `is_causal=False` for bidirectional attention in embedding mode.
            uses_legacy_transformers_cache: If True, disable the KV cache after
                loading by setting model.config.use_cache = False. Required for
                models that use the legacy transformers cache API (pre-4.54).
            use_model_encode: If True, delegate encoding to the checkpoint's own
                ``model.encode(prompts, instruction=...)`` method instead of the
                generic tokenize/forward/pool pipeline. For models whose recipe
                is not reproducible generically — e.g. NV-Embed-v2's instruction
                prepend + EOS append, right padding, and internal
                latent-attention pooling with instruction tokens masked out
                (#1692). The query/doc template's prefix (everything before
                ``{text}``) is rendered and passed as the ``instruction``.
            dense_dim: Catalog-declared dense embedding dimension. If provided,
                validated against the loaded model's ``dense_dim_field``.
            config_overrides: Fields set on the checkpoint's config before the
                model loads, e.g. ``{"vision_config": None}`` to skip a tower a
                text-only profile does not serve. A field the config lacks is
                refused.
            dense_dim_field: Dotted path of the config field that holds the
                output width, e.g. ``"text_config.embedding_dim"``.
            matryoshka_dims: Trained prefix widths. When set, the runtime
                option ``truncate_dim`` keeps that prefix before normalization.
            float16_overflows: The checkpoint overflows in float16. Half
                precision then runs as bfloat16 on CUDA and as float32 elsewhere.
        """
        if matryoshka_dims is not None and any(
            isinstance(width, bool) or not isinstance(width, int) or width <= 0 for width in matryoshka_dims
        ):
            msg = f"matryoshka_dims must be positive integers, got {matryoshka_dims!r}"
            raise ValueError(msg)
        self._model_name_or_path = str(model_name_or_path)
        self._pooling = pooling
        self._normalize = normalize
        self._max_seq_length = max_seq_length
        self._compute_precision = compute_precision
        self._attn_implementation = attn_implementation
        self._trust_remote_code = trust_remote_code
        self._revision = revision
        self._query_template = query_template
        self._doc_template = doc_template
        self._default_instruction = default_instruction
        self._forward_kwargs = forward_kwargs or {}
        self._uses_legacy_transformers_cache = uses_legacy_transformers_cache
        self._use_model_encode = use_model_encode
        self._configured_dense_dim = dense_dim
        self._config_overrides = dict(config_overrides or {})
        self._dense_dim_field = dense_dim_field
        self._matryoshka_dims = tuple(matryoshka_dims) if matryoshka_dims is not None else None
        self._float16_overflows = float16_overflows

        self._model: PreTrainedModel | None = None
        self._tokenizer: PreTrainedTokenizerFast | None = None
        self._device: str | None = None
        self._dense_dim: int | None = dense_dim

    def load(self, device: str) -> None:
        """Load the model onto the specified device.

        Args:
            device: Device string (e.g., "cuda:0", "cpu").
        """
        self._device = device

        # Determine dtype and attention implementation
        dtype, attn_impl = self._resolve_dtype_and_attn(device)

        logger.info(
            "Loading %s on device=%s with dtype=%s, attn=%s, pooling=%s, revision=%s",
            self._model_name_or_path,
            device,
            dtype,
            attn_impl,
            self._pooling,
            self._revision,
        )

        # Determine padding side based on pooling strategy
        padding_side = "left" if self._pooling == "last_token" else "right"

        hf_token = os.environ.get("HF_TOKEN")

        # Load tokenizer
        shared_kwargs: dict[str, Any] = {
            "trust_remote_code": self._trust_remote_code,
            "token": hf_token,
        }
        if self._revision is not None:
            shared_kwargs["revision"] = self._revision

        install_transformers_security_fixes()
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_name_or_path,
            padding_side=padding_side,
            **shared_kwargs,
        )

        model_kwargs: dict[str, Any] = {}
        if self._config_overrides:
            config = AutoConfig.from_pretrained(self._model_name_or_path, **shared_kwargs)
            for field, value in self._config_overrides.items():
                if not hasattr(config, field):
                    msg = f"{type(config).__name__} has no field {field!r} to override"
                    raise ValueError(msg)
                setattr(config, field, value)
            model_kwargs["config"] = config

        # Load model with configured attention implementation
        self._model = AutoModel.from_pretrained(
            self._model_name_or_path,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
            **model_kwargs,
            **shared_kwargs,
        )
        # Disable KV cache for models using the legacy transformers cache API
        if self._uses_legacy_transformers_cache:
            self._model.config.use_cache = False
        self._model.to(device)
        self._model.eval()

        observed: Any = self._model.config
        for field in self._dense_dim_field.split("."):
            observed = getattr(observed, field)
        self._dense_dim = self._validate_or_set_dense_dim(int(observed))

    def _validate_or_set_dense_dim(self, observed_dim: int) -> int:
        """Validate observed model width against configured dense_dim."""
        if self._configured_dense_dim is not None and observed_dim != self._configured_dense_dim:
            msg = (
                "PyTorch embedding dimension mismatch: "
                f"configured dense_dim={self._configured_dense_dim}, model {self._dense_dim_field}={observed_dim}"
            )
            raise ValueError(msg)
        return observed_dim

    def _resolve_dtype_and_attn(self, device: str) -> tuple[torch.dtype, str]:
        """Resolve dtype and attention implementation based on device and config.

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
        if self._float16_overflows and precision != "float32":
            safe = "bfloat16" if device.startswith("cuda") else "float32"
            if precision == "float16":
                logger.warning("%s overflows float16. Using %s instead.", self._model_name_or_path, safe)
            precision = safe
        # NOTE: bf16 is coerced to fp16 on MPS at the loader (MPS bf16 is incomplete in
        # torch and can hang model load). See core/loader.load_adapter.
        dtype = dtype_map.get(precision, torch.float32)

        if not device.startswith("cuda"):
            # Off-CUDA: respect an explicit eager request but default to SDPA.
            attn = self._attn_implementation if self._attn_implementation == "eager" else "sdpa"
            return dtype, attn

        # Use configured attention implementation directly
        return dtype, self._attn_implementation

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
            output_types: Which outputs to return (only "dense" supported).
            instruction: Optional instruction for queries.
            is_query: Whether items are queries (True) or documents (False).
            prepared_items: Not used by this adapter.

        Returns:
            EncodeOutput with dense embeddings.
        """
        self._check_loaded()
        if self._model is None or self._tokenizer is None:
            raise RuntimeError(ERR_NOT_LOADED)

        self._validate_output_types(output_types)

        # Resolve runtime options (config defaults -> profile -> request overrides)
        opts = options or {}
        query_template = opts.get("query_template", self._query_template)
        doc_template = opts.get("doc_template", self._doc_template)
        default_instruction = opts.get("default_instruction", self._default_instruction)
        normalize = opts.get("normalize", self._normalize)
        pooling = opts.get("pooling", self._pooling)
        truncate_dim = self._resolve_truncate_dim(opts.get("truncate_dim"))

        # Validate pooling safety: last_token requires left padding (set at load time)
        if pooling == "last_token" and self._pooling != "last_token":
            msg = (
                "Cannot use 'last_token' pooling at runtime when the model was loaded "
                f"with '{self._pooling}' pooling (right padding). last_token pooling "
                "requires left padding which is configured at load time."
            )
            raise ValueError(msg)

        if self._use_model_encode:
            return self._encode_via_model(
                items,
                instruction,
                is_query=is_query,
                query_template=query_template,
                doc_template=doc_template,
                default_instruction=default_instruction,
                normalize=normalize,
                truncate_dim=truncate_dim,
            )

        texts = self._format_texts(
            items,
            instruction,
            is_query=is_query,
            query_template=query_template,
            doc_template=doc_template,
            default_instruction=default_instruction,
        )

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
            outputs = self._model(**inputs, return_dict=True, **self._forward_kwargs)

            # Handle models that return sentence_embeddings dict (e.g. NV-Embed-v2)
            if isinstance(outputs, dict) and "sentence_embeddings" in outputs:
                hidden_state = outputs["sentence_embeddings"]
                attention_mask = inputs["attention_mask"]
                embeddings = self._apply_pooling(hidden_state, attention_mask, pooling=pooling)
            else:
                last_hidden_state = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"]
                embeddings = self._apply_pooling(last_hidden_state, attention_mask, pooling=pooling)

            if truncate_dim is not None:
                embeddings = embeddings[..., :truncate_dim]

            # L2 normalize if configured
            if normalize:
                embeddings = functional.normalize(embeddings, p=2, dim=-1)

        embeddings_np = embeddings.float().cpu().numpy()
        return EncodeOutput(
            dense=embeddings_np,
            batch_size=len(items),
            is_query=is_query,
            dense_dim=truncate_dim or self._dense_dim,
        )

    def _resolve_truncate_dim(self, value: object) -> int | None:
        """The Matryoshka prefix ``options.truncate_dim`` asks for, or ``None`` for the full vector."""
        if self._matryoshka_dims is None or value is None or value == self._dense_dim:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value not in self._matryoshka_dims:
            msg = f"truncate_dim must be one of {self._matryoshka_dims}, got {value!r}"
            raise ValueError(msg)
        return value

    def _apply_pooling(
        self,
        hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        pooling: str | None = None,
    ) -> torch.Tensor:
        """Apply the configured pooling strategy.

        Args:
            hidden_state: Model output [batch, seq_len, hidden_dim]
            attention_mask: Attention mask [batch, seq_len]
            pooling: Override pooling strategy (falls back to self._pooling).

        Returns:
            Pooled embeddings [batch, hidden_dim]
        """
        pooling = pooling if pooling is not None else self._pooling

        if pooling == "cls":
            # The first real token of each row. Padding is fixed at load time
            # from the load-time pooling, so a profile that picks "cls" only at
            # runtime runs on a left-padded batch, where position 0 is padding
            # for every row shorter than the longest.
            first = attention_mask.to(torch.int64).argmax(dim=1)
            rows = torch.arange(hidden_state.shape[0], device=hidden_state.device)
            return hidden_state[rows, first]

        if pooling == "mean":
            # Mean of non-padding tokens
            mask = attention_mask.unsqueeze(-1).float()
            sum_embeddings = (hidden_state * mask).sum(dim=1)
            sum_mask = mask.sum(dim=1).clamp(min=1e-9)
            return sum_embeddings / sum_mask

        # last_token pooling
        # With left padding (padding_side="left"), the last token is always
        # at the final position. Simply take hidden_state[:, -1].
        # Note: This assumes left padding which is set in load() when pooling="last_token"
        return hidden_state[:, -1]

    def _validate_output_types(self, output_types: list[str]) -> None:
        """Validate that output types are supported."""
        unsupported = set(output_types) - {"dense"}
        if unsupported:
            msg = f"Unsupported output types: {unsupported}. This model only supports 'dense'."
            raise ValueError(msg)

    def _truncation_max_length(self) -> int | None:
        # The checkpoint's own ``encode()`` tokenizes; whether and where it cuts is up to its code.
        return None if self._use_model_encode else super()._truncation_max_length()

    def _encode_via_model(
        self,
        items: list[Item],
        instruction: str | None,
        *,
        is_query: bool,
        query_template: str | None,
        doc_template: str | None,
        default_instruction: str | None,
        normalize: bool,
        truncate_dim: int | None = None,
    ) -> EncodeOutput:
        r"""Delegate the whole batch to the checkpoint's own ``encode()``.

        Models like NV-Embed-v2 ship an ``encode(prompts, instruction=...)``
        that reproduces their published recipe end-to-end: instruction
        prepend + EOS append, right padding, and internal latent-attention
        pooling with instruction tokens masked out of the mean. The generic
        tokenize/forward/pool pipeline cannot reproduce that (calling the
        forward without ``pool_mask`` yields the *unpooled* latent sequence
        — the #1692 fidelity gap), so this path hands the raw texts and the
        rendered template prefix to the model and only normalizes on top.
        """
        model_encode = getattr(self._model, "encode", None)
        if not callable(model_encode):
            msg = (
                f"use_model_encode is set but {type(self._model).__name__} has no "
                "callable .encode() — remove the option or fix the checkpoint."
            )
            raise RuntimeError(msg)

        template = query_template if is_query else doc_template
        if template:
            if not template.endswith("{text}"):
                msg = (
                    "use_model_encode requires a '<prefix>{text}'-shaped template "
                    f"(the prefix is passed as the model's instruction); got {template!r}"
                )
                raise ValueError(msg)
            instr = instruction or default_instruction or ""
            prefix = template.format(instruction=instr, text="")
        else:
            # Mirror _format_texts' no-template fallback: a caller-provided
            # instruction is still honored (model.encode prepends and masks it).
            prefix = instruction or ""

        texts = []
        for item in items:
            texts.append(_require_text_only(item))

        with torch.inference_mode():
            embeddings = model_encode(texts, instruction=prefix, max_length=self._max_seq_length)
            if truncate_dim is not None:
                embeddings = embeddings[..., :truncate_dim]
            if normalize:
                embeddings = functional.normalize(embeddings, p=2, dim=-1)

        embeddings_np = embeddings.float().cpu().numpy()
        return EncodeOutput(
            dense=embeddings_np,
            batch_size=len(items),
            is_query=is_query,
            dense_dim=truncate_dim or self._dense_dim,
        )

    def _format_texts(
        self,
        items: list[Item],
        instruction: str | None,
        *,
        is_query: bool,
        query_template: str | None = None,
        doc_template: str | None = None,
        default_instruction: str | None = None,
    ) -> list[str]:
        r"""Format texts using configured templates.

        For queries with query_template, formats using the template.
        For documents with doc_template, formats using the template.
        Otherwise returns text as-is.
        """
        query_template = query_template if query_template is not None else self._query_template
        doc_template = doc_template if doc_template is not None else self._doc_template
        default_instruction = default_instruction if default_instruction is not None else self._default_instruction
        texts = []
        for item in items:
            text = _require_text_only(item)

            if is_query and query_template:
                # Use provided instruction or default
                instr = instruction or default_instruction or ""
                text = query_template.format(instruction=instr, text=text)
            elif not is_query and doc_template:
                text = doc_template.format(text=text)
            elif instruction:
                # Fallback: prepend instruction if provided but no template
                text = f"{instruction} {text}"

            texts.append(text)
        return texts


def _require_text_only(item: Item) -> str:
    """The item's text. Media on the item is refused, never silently dropped."""
    media = [
        name
        for name, present in (
            ("image", bool(item.images)),
            ("audio", item.audio is not None),
            ("video", item.video is not None),
            ("document", item.document is not None),
        )
        if present
    ]
    if media:
        msg = f"PyTorchEmbeddingAdapter encodes text only; the item also carries {', '.join(media)}"
        raise InvalidInputError(msg)
    if item.text is None:
        raise InvalidInputError(ERR_REQUIRES_TEXT.format(adapter_name="PyTorchEmbeddingAdapter"))
    return item.text
