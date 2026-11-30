"""ColPali adapter for visual document retrieval.

This adapter supports ColPali-style models that encode document images into
multi-vector representations for late interaction retrieval.

ColPali models:
- Take document page images as input
- Return per-patch embeddings (multi-vector) for late interaction scoring
- Also support text query encoding for retrieval

Target model: vidore/colpali-v1.3-hf (PaliGemma-based, 3B params)

- Uses transformers ColPaliForRetrieval + ColPaliProcessor
- Optimization (FA2 varlen, SGLang) remains deferred

See: https://huggingface.co/vidore/colpali-v1.3-hf
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._multivector import maxsim_scores, muvera_on_device
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ComputePrecision
from sie_server.core.inference_output import EncodeOutput
from sie_server.core.postprocessor import MuveraConfig, MuveraPostprocessor
from sie_server.types.inputs import decode_image

if TYPE_CHECKING:
    from PIL import Image
    from transformers import ColPaliForRetrieval, ColPaliProcessor

    from sie_server.types.inputs import Item

logger = logging.getLogger(__name__)

_ERR_NO_INPUT = "ColPaliAdapter requires either text or images input"


class ColPaliAdapter(BaseAdapter):
    """Adapter for ColPali visual document retrieval models.

    ColPali encodes document page images into multi-vector representations
    (one 128-dim vector per image patch) for late interaction retrieval.
    Also supports text query encoding.

    Uses HuggingFace transformers ColPaliForRetrieval and ColPaliProcessor.
    """

    spec = AdapterSpec(
        inputs=("text", "image"),
        outputs=("multivector", "score"),
        multivector_dim=128,
        unload_fields=("_model", "_processor", "_muvera"),
        default_preprocessor="image",
    )

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        normalize: bool = True,
        compute_precision: ComputePrecision = "float32",
        trust_remote_code: bool = False,
        revision: str | None = None,
        max_seq_length: int | None = None,
        muvera_config: dict[str, Any] | None = None,
        token_dim: int | None = None,
    ) -> None:
        """Initialize the adapter.

        Args:
            model_name_or_path: HuggingFace model ID or local path.
            normalize: Whether to L2-normalize embeddings.
            compute_precision: Compute precision for inference.
                Note: ColPali with eager attention may require float32 due to
                attention mask dtype issues. flash_attention_2 allows fp16/bf16.
            trust_remote_code: Whether to trust remote code.
            revision: Optional HuggingFace revision/branch/commit SHA to pin when
                loading model artifacts. Forwarded to ``from_pretrained(..., revision=...)``.
            max_seq_length: Ignored - ColPali uses dynamic sequence length.
            muvera_config: Optional MUVERA configuration for converting
                multi-vector outputs to dense representations.
            token_dim: Optional token dimension override.
        """
        self._model_name_or_path = str(model_name_or_path)
        self._normalize = normalize
        self._compute_precision = compute_precision
        self._trust_remote_code = trust_remote_code
        self._revision = revision
        self._muvera_config = muvera_config
        self._token_dim = token_dim

        self._model: ColPaliForRetrieval | None = None
        self._processor: ColPaliProcessor | None = None
        self._muvera: MuveraPostprocessor | None = None
        # from_pretrained kwargs captured at load() so the preprocessor factory
        # can rebuild an identical processor per pool thread (#2098).
        self._processor_load_kwargs: dict[str, Any] = {}
        # HF fast tokenizers are NOT thread-safe: applying per-call padding/truncation
        # reconfigures the underlying Rust tokenizer (a mutable borrow). The direct
        # adapter path (encode_pipeline.py: asyncio.to_thread, no per-model lock) lets
        # concurrent requests race with RuntimeError: Already borrowed (#2098). Serialise
        # the processor call — microseconds vs the GPU forward. Matches CLIP/SigLIP.
        self._tokenizer_lock = threading.Lock()
        self._device: str | None = None
        self._multivector_dim: int = token_dim or 128  # ColPali uses 128-dim per patch
        # ColPaliForRetrieval.forward hardcodes output_hidden_states=True into
        # its inner vlm call, which makes transformers' output recorder
        # monkey-patch every decoder layer's ``forward`` for the duration of
        # the call and restore it afterwards — with no locking. Two concurrent
        # forwards interleave patch/restore and leave a capture wrapper
        # permanently installed; its closure then accumulates every later
        # layer output (~0.6 GiB per batch) until OOM (#2144). Serializing
        # forwards costs nothing — they serialize on the GPU anyway.
        self._forward_lock = threading.Lock()

    def load(self, device: str) -> None:
        """Load the model onto the specified device.

        Args:
            device: Device string (e.g., "cuda:0", "cpu").
        """
        from transformers import ColPaliConfig, ColPaliForRetrieval, ColPaliProcessor

        self._device = device

        # Determine dtype and attention implementation
        dtype = self._resolve_dtype()
        attn_impl = self._resolve_attn_implementation(device)

        logger.info(
            "Loading ColPali model %s on device=%s with dtype=%s, attn=%s",
            self._model_name_or_path,
            device,
            dtype,
            attn_impl,
        )

        shared_kwargs: dict[str, Any] = {"trust_remote_code": self._trust_remote_code}
        if self._revision is not None:
            shared_kwargs["revision"] = self._revision

        # Capture the exact processor-load kwargs so get_preprocessor() can build
        # an identical per-thread processor for each pool worker (#2098).
        self._processor_load_kwargs = dict(shared_kwargs)

        # Load processor
        install_transformers_security_fixes()
        self._processor = ColPaliProcessor.from_pretrained(
            self._model_name_or_path,
            **shared_kwargs,
        )

        # WORKAROUND: The ColPali model config on HuggingFace (vidore/colpali-v1.3-hf) has
        # text_config.torch_dtype set to "float32" even though the model uses bfloat16.
        # This causes flash_attention_2 to fail because PaliGemma uses text_config.torch_dtype
        # to create internal tensors (attention masks, etc.).
        # We fix this by loading the config first and overriding the text_config dtype.
        # Upstream bug: https://huggingface.co/vidore/colpali-v1.3-hf/blob/main/config.json
        # (text_config.torch_dtype should be "bfloat16", not "float32")
        config = ColPaliConfig.from_pretrained(
            self._model_name_or_path,
            **shared_kwargs,
        )
        self._fix_config_dtype(config, dtype)

        # Load model with device_map to ensure proper dtype propagation
        self._model = ColPaliForRetrieval.from_pretrained(
            self._model_name_or_path,
            config=config,
            torch_dtype=dtype,
            device_map=device,
            attn_implementation=attn_impl,
            trust_remote_code=self._trust_remote_code,
            revision=self._revision,
        ).eval()

        # Embeddings never need a KV cache. The runtime decision lives on the
        # inner Gemma config, which is ``config.vlm_config.text_config`` — the
        # same object as ``vlm.model.language_model.config`` (id-verified);
        # ``config.text_config`` does not exist on ColPaliConfig, so guard all
        # three spellings. The per-forward ``use_cache=False`` kwarg is the
        # belt to this suspenders (#2144).
        self._model.config.use_cache = False
        for cfg_parent in (self._model.config, getattr(self._model.config, "vlm_config", None)):
            text_config = getattr(cfg_parent, "text_config", None) if cfg_parent is not None else None
            if text_config is not None:
                text_config.use_cache = False

        # Get embedding dimension from model config
        # ColPali projects to 128-dim embeddings
        if hasattr(self._model.config, "embedding_dim"):
            self._multivector_dim = self._model.config.embedding_dim
        else:
            # Default ColPali dimension
            self._multivector_dim = 128

        # Cache input_ids/attention_mask for image encoding — ColPali requires
        # text placeholder tokens alongside pixel_values, but these are identical
        # for all 448×448 images. Computing once at load time saves ~15ms per batch.
        from PIL import Image as PILImage

        dummy = PILImage.new("RGB", (448, 448), color="white")
        cached = self._processor(images=[dummy], return_tensors="pt")
        self._cached_input_ids = cached["input_ids"]  # [1, seq_len]
        self._cached_attention_mask = cached["attention_mask"]  # [1, seq_len]

    def _resolve_dtype(self) -> torch.dtype:
        """Resolve dtype based on device and config."""
        # CPU should use FP32
        if not self._device or not str(self._device).startswith("cuda"):
            return torch.float32

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return dtype_map.get(self._compute_precision, torch.float32)

    def _resolve_attn_implementation(self, device: str) -> str:
        """Resolve attention implementation based on device and available libraries."""
        if not device.startswith("cuda"):
            return "eager"

        # Use flash_attention_2 if available for best performance
        try:
            import flash_attn  # ty: ignore[unresolved-import]

            return "flash_attention_2"
        except ImportError:
            logger.info("flash_attn not available, using sdpa attention")
            return "sdpa"

    def _fix_config_dtype(self, config: Any, dtype: torch.dtype) -> None:
        """Fix dtype settings throughout the model config.

        VLM model configs on HuggingFace may have incorrect torch_dtype settings
        in various config locations. Flash Attention requires fp16/bf16, so we need
        to ensure all config paths use the correct dtype.

        Config paths that may need fixing:
        - config.torch_dtype (root level)
        - config.text_config.torch_dtype
        - config.vision_config.torch_dtype
        - config.vlm_config.torch_dtype
        - config.vlm_config.text_config.torch_dtype
        - config.vlm_config.vision_config.torch_dtype
        """
        # Use actual torch.dtype objects — PaliGemma's _update_causal_mask
        # calls torch.finfo(self.text_config_dtype) which fails on strings.
        # Fix root-level dtype
        if hasattr(config, "torch_dtype"):
            config.torch_dtype = dtype

        # Fix text_config dtype
        if hasattr(config, "text_config") and config.text_config is not None:
            config.text_config.torch_dtype = dtype

        # Fix vision_config dtype
        if hasattr(config, "vision_config") and config.vision_config is not None:
            if hasattr(config.vision_config, "torch_dtype"):
                config.vision_config.torch_dtype = dtype

        # Fix vlm_config dtype (nested VLM config for PaliGemma)
        if hasattr(config, "vlm_config") and config.vlm_config is not None:
            if hasattr(config.vlm_config, "torch_dtype"):
                config.vlm_config.torch_dtype = dtype

            # Fix vlm_config.text_config dtype
            if hasattr(config.vlm_config, "text_config") and config.vlm_config.text_config is not None:
                config.vlm_config.text_config.torch_dtype = dtype

            # Fix vlm_config.vision_config dtype
            if hasattr(config.vlm_config, "vision_config") and config.vlm_config.vision_config is not None:
                if hasattr(config.vlm_config.vision_config, "torch_dtype"):
                    config.vlm_config.vision_config.torch_dtype = dtype

    def encode(
        self,
        items: list[Item],
        output_types: list[str],
        *,
        instruction: str | None = None,
        is_query: bool = False,
        prepared_items: list[Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> EncodeOutput:
        """Run inference returning standardized batched output.

        For document images: returns per-patch embeddings (~1030 vectors per page).
        For text queries: returns per-token embeddings.

        Args:
            items: List of items to encode (with text or images).
            output_types: Which outputs to return (only "multivector" supported).
            instruction: Optional instruction (not used by ColPali).
            is_query: Whether items are queries (True) or documents (False).
                For queries, expects text input.
                For documents, expects image input.
            prepared_items: Optional preprocessed items from PreprocessorRegistry.
                If provided with valid pixel_values, uses those instead of reprocessing.

        Returns:
            EncodeOutput with multivector embeddings.
        """
        self._check_loaded()

        self._validate_output_types(output_types)

        muvera = muvera_on_device(self._muvera, self._device, options)

        # Check if we have preprocessed items with pixel_values
        if prepared_items and not is_query and self._has_prepared_pixel_values(prepared_items):
            return self._encode_prepared_batch(items, prepared_items, is_query=is_query, muvera=muvera)

        # Fallback: process items individually (original behavior)
        multivector_list = []
        fdes = []
        for item in items:
            embedding, fde = self._encode_single_item(item, is_query=is_query, muvera=muvera)
            multivector_list.append(embedding)
            fdes.append(fde)

        output = EncodeOutput(
            multivector=multivector_list,
            batch_size=len(items),
            is_query=is_query,
            multivector_token_dim=self._multivector_dim,
        )
        if muvera is not None and items:
            output.dense = np.stack([fde for fde in fdes if fde is not None])
            output.dense_dim = muvera.target_dim
        return output

    def _encode_single_item(
        self, item: Any, *, is_query: bool, muvera: MuveraPostprocessor | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Encode a single item (text or image).

        Args:
            item: Item with text or images.
            is_query: Whether this is a query (text) or document (image).
            muvera: If given, also encode the item's MUVERA vector on the model's device.

        Returns:
            Numpy array of shape [num_tokens, 128], and the MUVERA vector or None.
        """
        # Item is a TypedDict (dict) - no instance check needed
        has_text = item.text is not None
        has_images = item.images is not None and len(item.images) > 0

        if not has_text and not has_images:
            raise ValueError(_ERR_NO_INPUT)

        # For queries, prefer text; for documents, prefer images. The top guard
        # guarantees has_text once we get past has_images.
        if is_query and has_text:
            return self._encode_text(item.text, is_query=is_query, muvera=muvera)
        if has_images:
            pil_images = self._load_images(item)
            return self._encode_images(pil_images, is_query=is_query, muvera=muvera)
        return self._encode_text(item.text, is_query=is_query, muvera=muvera)

    def _load_images(self, item: Any) -> list[Image.Image]:
        """Load images from item into PIL Images.

        Args:
            item: Item with images field.

        Returns:
            List of PIL Images.
        """
        # decode_image raises InvalidMediaError (-> 400 INVALID_INPUT) on
        # non-bytes or undecodable payloads, and converts to RGB.
        return [decode_image(img_input, image_index=j) for j, img_input in enumerate(item.images or [])]

    def _encode_images(
        self, images: list[Image.Image], *, is_query: bool = False, muvera: MuveraPostprocessor | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Encode document images into multi-vector embeddings.

        Args:
            images: List of PIL Images (document pages).
            is_query: Whether the item is a query (MUVERA sums rather than averages).
            muvera: If given, also encode the MUVERA vector on the model's device.

        Returns:
            Numpy array of shape [num_patches, 128] for first image.
            If multiple images, returns concatenated patches.
            Also the MUVERA vector of those patches, or None.
        """
        assert self._model is not None
        assert self._processor is not None

        from torch.nn import functional

        # Process images
        with self._tokenizer_lock:
            batch = self._processor(images=images, return_tensors="pt")
        batch = {k: v.to(self._device) for k, v in batch.items()}

        with self._forward_lock, torch.inference_mode():
            outputs = self._model(**batch, use_cache=False)
            embeddings = outputs.embeddings  # [batch, num_patches, 128]

            # L2 normalize if configured
            if self._normalize:
                embeddings = functional.normalize(embeddings, p=2, dim=-1)

        # One image gives [num_patches, 128]; several give their patches concatenated.
        patches = embeddings.flatten(0, 1).float()
        result = patches.cpu().numpy()
        fde = None if muvera is None else muvera.encode_device([patches], is_query=is_query)[0].cpu().numpy()

        # Free GPU memory from intermediate tensors to prevent OOM on
        # subsequent batches (L4 22GB GPUs are tight for VLM models).
        # `outputs` must be dropped too: it pins embeddings (and any
        # past_key_values), making empty_cache a no-op otherwise (#2144).
        del outputs, embeddings, batch, patches
        if self._device and self._device.startswith("cuda"):
            torch.cuda.empty_cache()

        return result, fde

    def _encode_text(
        self, text: str, *, is_query: bool = True, muvera: MuveraPostprocessor | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Encode text query into multi-vector embeddings.

        Args:
            text: Query text string.
            is_query: Whether the item is a query (MUVERA sums rather than averages).
            muvera: If given, also encode the MUVERA vector on the model's device.

        Returns:
            Numpy array of shape [num_tokens, 128], and its MUVERA vector or None.
        """
        assert self._model is not None
        assert self._processor is not None

        from torch.nn import functional

        # Process text
        with self._tokenizer_lock:
            batch = self._processor(text=[text], return_tensors="pt")
        batch = {k: v.to(self._device) for k, v in batch.items()}

        with self._forward_lock, torch.inference_mode():
            outputs = self._model(**batch, use_cache=False)
            embeddings = outputs.embeddings  # [1, num_tokens, 128]

            # L2 normalize if configured
            if self._normalize:
                embeddings = functional.normalize(embeddings, p=2, dim=-1)

        tokens = embeddings[0].float()
        result = tokens.cpu().numpy()
        fde = None if muvera is None else muvera.encode_device([tokens], is_query=is_query)[0].cpu().numpy()
        # Drop the ModelOutput before returning so no KV cache / activation
        # tensors outlive the request (#2144).
        del outputs, embeddings, batch, tokens
        return result, fde

    def _has_prepared_pixel_values(self, prepared_items: list[Any]) -> bool:
        """Check if prepared items have valid pixel_values for batched inference.

        Args:
            prepared_items: List of PreparedItem objects.

        Returns:
            True if all prepared items have pixel_values tensors.
        """
        if not prepared_items:
            return False

        for prepared_item in prepared_items:
            # Check if this is a PreparedItem with an ImagePayload
            payload = getattr(prepared_item, "payload", None)
            if payload is None:
                return False
            pixel_values = getattr(payload, "pixel_values", None)
            if pixel_values is None:
                return False

        return True

    def _encode_prepared_batch(
        self,
        items: list[Any],
        prepared_items: list[Any],
        *,
        is_query: bool,
        muvera: MuveraPostprocessor | None = None,
    ) -> EncodeOutput:
        """Encode a batch of images using preprocessed pixel_values.

        This enables CPU-parallel preprocessing in the PreprocessorRegistry
        thread pool, with batched GPU inference here.

        Args:
            items: Original Item objects (for IDs).
            prepared_items: PreparedItem objects with ImagePayload.pixel_values.
            is_query: Whether items are queries.
            muvera: If given, also encode the MUVERA vectors on the model's device.

        Returns:
            EncodeOutput with multivector embeddings.
        """
        assert self._model is not None
        assert self._processor is not None

        from PIL import Image
        from torch.nn import functional

        # Stack all pixel_values into a batch tensor
        pixel_values_list = []
        for prepared_item in prepared_items:
            pv = prepared_item.payload.pixel_values
            if pv.dim() == 3:
                pv = pv.unsqueeze(0)  # Add batch dimension if needed
            pixel_values_list.append(pv)

        # Concatenate into batch [N, C, H, W]
        batch_pixel_values = torch.cat(pixel_values_list, dim=0)
        batch_pixel_values = batch_pixel_values.to(self._device)

        # ColPali requires input_ids (placeholder tokens for image patches) in addition
        # to pixel_values. Use cached values from load() — these are identical for all
        # 448×448 images. Expand to batch size and move to device.
        batch_size = len(prepared_items)
        input_ids = self._cached_input_ids.expand(batch_size, -1).to(self._device)
        attention_mask = self._cached_attention_mask.expand(batch_size, -1).to(self._device)

        # Run batched inference
        with self._forward_lock, torch.inference_mode():
            outputs = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=batch_pixel_values,
                use_cache=False,
            )
            embeddings = outputs.embeddings  # [batch, num_patches, 128]

            # L2 normalize if configured
            if self._normalize:
                embeddings = functional.normalize(embeddings, p=2, dim=-1)

        # Build multivector list for each item
        tokens = [embeddings[i].float() for i in range(len(items))]
        multivector_list = [emb.cpu().numpy() for emb in tokens]
        dense = None if muvera is None else muvera.encode_device(tokens, is_query=is_query).cpu().numpy()

        # Free GPU memory from intermediate tensors to prevent OOM on
        # subsequent batches (L4 22GB GPUs are tight for VLM models).
        # `outputs` must be in the del: the ModelOutput pins embeddings (and
        # any past_key_values), so empty_cache reclaimed nothing while it was
        # live — the ~92 GiB accumulation of #2144.
        del outputs, embeddings, batch_pixel_values, input_ids, attention_mask, tokens
        if self._device and self._device.startswith("cuda"):
            torch.cuda.empty_cache()

        return EncodeOutput(
            multivector=multivector_list,
            batch_size=len(items),
            is_query=is_query,
            multivector_token_dim=self._multivector_dim,
            dense=dense,
            dense_dim=None if muvera is None else muvera.target_dim,
        )

    def score(
        self,
        query: Any,
        items: list[Any],
        *,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> list[float]:
        """Score document images against a text query using MaxSim.

        MaxSim computes the sum of maximum cosine similarities between
        each query token and all document patch embeddings.

        Args:
            query: Query item (with text).
            items: List of document items (with images).
            instruction: Optional instruction (not used).
            options: Optional options (not used).

        Returns:
            List of MaxSim scores, one per document.
        """
        self._check_loaded()

        # Encode query
        query_output = self.encode(
            [query],
            output_types=["multivector"],
            is_query=True,
        )
        if query_output.multivector is None:
            raise RuntimeError("Failed to encode query: no multivector output")
        query_vecs = query_output.multivector[0]  # [num_query_tokens, 128]

        # Encode documents
        doc_output = self.encode(
            items,
            output_types=["multivector"],
            is_query=False,
        )

        # MaxSim: per query token, max over doc patches, summed over query tokens.
        query_tensor = torch.from_numpy(query_vecs).to(self._device)
        assert doc_output.multivector is not None
        doc_tensors = [torch.from_numpy(d).to(self._device) for d in doc_output.multivector]
        return maxsim_scores(query_tensor, doc_tensors)

    def _validate_output_types(self, output_types: list[str]) -> None:
        """Validate that output types are supported."""
        unsupported = set(output_types) - {"multivector"}
        if unsupported:
            msg = f"Unsupported output types: {unsupported}. ColPaliAdapter only supports 'multivector'."
            raise ValueError(msg)

    def get_postprocessors(self) -> dict[str, Any]:
        """Return the configured MUVERA multivector-to-dense postprocessor."""
        config = MuveraConfig(**self._muvera_config) if self._muvera_config else MuveraConfig()
        self._muvera = MuveraPostprocessor(token_dim=self._multivector_dim, config=config)
        return {"muvera": self._muvera}

    def get_preprocessor(self) -> Any:
        """Return text AND image preprocessors (registered by modality).

        Registering ONLY the image preprocessor left text queries with no
        ``"text"`` preprocessor, so they fell through to the unbatched
        direct-call path in ``EncodePipeline`` — per-request threads
        serializing on ``_forward_lock``/``_tokenizer_lock`` with no batch
        formation, worse than serial under concurrency (#2874). The base
        ``CharCountPreprocessor`` (cost-only; the adapter still owns its own
        tokenization) routes text queries through ``ModelWorker`` batching,
        whose single inference thread makes the locks uncontended. Same
        pattern as NemoColEmbed (#1163).

        Returns:
            ``[CharCountPreprocessor, ImagePreprocessor]`` (the latter
            wrapping the ColPaliProcessor), or just the text preprocessor if
            the image processor is not loaded.
        """
        text_preprocessor = super().get_preprocessor()
        if self._processor is None:
            return text_preprocessor

        from transformers import ColPaliProcessor

        from sie_server.core.preprocessor import ImagePreprocessor

        model_name_or_path = self._model_name_or_path
        load_kwargs = self._processor_load_kwargs

        def _make_processor() -> ColPaliProcessor:
            # Built once per pool thread (HF-cache hit). The ColPali processor
            # invokes its Rust fast tokenizer even for image-only calls, so the
            # 8-worker preprocessor executor cannot share one instance without
            # racing on "Already borrowed" (#2098). A per-thread instance removes
            # the race without a pool-wide lock (which collapsed eval throughput).
            return ColPaliProcessor.from_pretrained(model_name_or_path, **load_kwargs)

        return [
            text_preprocessor,
            ImagePreprocessor(
                self._processor,
                self._model_name_or_path,
                processor_factory=_make_processor,
            ),
        ]
