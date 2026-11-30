"""ColQwen2.5 adapter for visual document retrieval.

This adapter supports ColQwen2.5-style models that encode document images into
multi-vector representations for late interaction retrieval.

ColQwen2.5 models:
- Take document page images as input
- Return per-patch embeddings (multi-vector) for late interaction scoring
- Also support text query encoding
- Based on Qwen2.5-VL architecture (3B params)

Target model: vidore/colqwen2.5-v0.2

ColQwen2.5 is NOT yet in native transformers. The model class (thin wrapper
around Qwen2_5_VLModel) is inlined here to avoid a colpali-engine dependency
which conflicts with our torch>=2.9 requirement.

Reference: https://github.com/illuin-tech/colpali
See: https://huggingface.co/vidore/colqwen2.5-v0.2
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
from torch import nn

from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._multivector import maxsim_scores, muvera_on_device
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ComputePrecision
from sie_server.adapters._vision_patch_embed import rebind_vision_patch_embed
from sie_server.core.inference_output import EncodeOutput
from sie_server.core.postprocessor import MuveraConfig, MuveraPostprocessor
from sie_server.types.inputs import decode_image

if TYPE_CHECKING:
    from PIL import Image

    from sie_server.types.inputs import Item

logger = logging.getLogger(__name__)

_ERR_NO_INPUT = "ColQwen2Adapter requires either text or images input"

# ColQwen2.5 processor constants (from colpali-engine)
_VISUAL_PROMPT_PREFIX = (
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|><|endoftext|>"
)
_QUERY_AUGMENTATION_TOKEN = "<|endoftext|>"  # noqa: S105 — model special token, not a password
_QUERY_AUGMENTATION_COUNT = 10


# ---------------------------------------------------------------------------
# Inlined ColQwen2_5 model class
# (from colpali-engine, avoids dependency conflict with torch>=2.9)
# ---------------------------------------------------------------------------


def _make_colqwen2_5_cls() -> type:
    """Lazily create the ColQwen2_5 model class.

    Defers the transformers import so the module can be loaded without
    transformers installed (for config-only operations).
    """
    from transformers.models.qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLModel

    class ColQwen2_5(Qwen2_5_VLModel):  # noqa: N801
        """ColQwen2.5: Qwen2.5-VL with ColBERT-style multi-vector projection.

        Adds a linear projection from hidden_size to 128-dim, L2 normalizes,
        and masks with attention_mask. LoRA adapter weights are loaded via peft.

        Inlined from colpali-engine to avoid torch version conflict.
        Reference: https://github.com/illuin-tech/colpali
        """

        main_input_name: ClassVar[str] = "doc_input_ids"

        def __init__(self, config: Qwen2_5_VLConfig) -> None:
            super().__init__(config=config)
            self.dim = 128
            self.custom_text_proj = nn.Linear(self.config.hidden_size, self.dim)
            self.padding_side = "left"
            self.post_init()

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> ColQwen2_5:
            key_mapping = kwargs.pop("key_mapping", None)
            if key_mapping is None:
                key_mapping = super()._checkpoint_conversion_mapping
            return super().from_pretrained(*args, **kwargs, key_mapping=key_mapping)

        def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            # Handle pixel_values unpadding for DDP compatibility
            if "pixel_values" in kwargs:
                offsets = kwargs["image_grid_thw"][:, 1] * kwargs["image_grid_thw"][:, 2]
                kwargs["pixel_values"] = torch.cat(
                    [pv[:off] for pv, off in zip(kwargs["pixel_values"], offsets)],
                    dim=0,
                )

            kwargs.pop("return_dict", True)
            kwargs.pop("output_hidden_states", None)
            kwargs.pop("use_cache", None)
            last_hidden_states = (
                super()
                .forward(
                    *args,
                    **kwargs,
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
                .last_hidden_state
            )  # (batch_size, sequence_length, hidden_size)

            proj = self.custom_text_proj(last_hidden_states)  # (batch, seq, 128)
            proj = proj / proj.norm(dim=-1, keepdim=True)  # L2 normalize
            proj = proj * kwargs["attention_mask"].unsqueeze(-1)  # mask padding
            return proj

    return ColQwen2_5


class ColQwen2Adapter(BaseAdapter):
    """Adapter for ColQwen2.5 visual document retrieval models.

    ColQwen2.5 encodes document page images into multi-vector representations
    (one 128-dim vector per image patch) for late interaction retrieval.
    Based on Qwen2.5-VL architecture.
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
        compute_precision: ComputePrecision = "bfloat16",
        trust_remote_code: bool = False,
        revision: str | None = None,
        max_seq_length: int | None = None,
        muvera_config: dict[str, Any] | None = None,
        token_dim: int = 128,
    ) -> None:
        """Initialize the adapter.

        Args:
            model_name_or_path: HuggingFace model ID or local path.
            normalize: Not used — ColQwen2.5 normalizes internally.
            compute_precision: Compute precision for inference.
            trust_remote_code: Whether to trust remote code.
            revision: Optional HuggingFace revision/branch/commit SHA to pin when
                loading model artifacts. Forwarded to ``from_pretrained(..., revision=...)``.
            max_seq_length: Ignored — ColQwen2.5 uses dynamic sequence length.
            muvera_config: MUVERA config (passed to postprocessor).
            token_dim: Token embedding dimension (fixed at 128).
        """
        self._model_name_or_path = str(model_name_or_path)
        self._normalize = normalize
        self._compute_precision = compute_precision
        self._trust_remote_code = trust_remote_code
        self._revision = revision

        self._model: Any = None
        self._processor: Any = None
        # HF fast tokenizers are NOT thread-safe: applying per-call padding/truncation
        # reconfigures the underlying Rust tokenizer (a mutable borrow). The direct
        # adapter path (encode_pipeline.py: asyncio.to_thread, no per-model lock) lets
        # concurrent requests race with RuntimeError: Already borrowed (#2098). Serialise
        # the processor call — microseconds vs the GPU forward. Matches CLIP/SigLIP.
        self._tokenizer_lock = threading.Lock()
        # ColQwen2_5.forward requests output_hidden_states=True, which makes
        # transformers' check_model_inputs monkey-patch every recordable layer's
        # forward for the call and restore it after — with no locking. This
        # adapter has no preprocessor, so every request runs on the unserialized
        # asyncio.to_thread path; two concurrent forwards interleave the
        # patch/restore and leave a capture wrapper installed permanently,
        # leaking layer outputs on GPU until OOM. Serialize forwards (#2144/#2204).
        self._forward_lock = threading.Lock()
        self._device: str | None = None
        self._muvera_config = muvera_config
        self._muvera: MuveraPostprocessor | None = None
        self._multivector_dim: int = token_dim

    def load(self, device: str) -> None:
        """Load the model onto the specified device."""
        from transformers.models.qwen2_vl.processing_qwen2_vl import Qwen2VLProcessor

        self._device = device

        dtype = self._resolve_dtype()
        attn_impl = self._resolve_attn_implementation(device)

        logger.info(
            "Loading ColQwen2.5 model %s on device=%s with dtype=%s, attn=%s",
            self._model_name_or_path,
            device,
            dtype,
            attn_impl,
        )

        # Load processor (Qwen2VLProcessor is the correct base for ColQwen2.5)
        # Reduce max_pixels to limit visual token count for faster inference.
        # Default 1280*28*28 produces 2000-4000 tokens through the 3B decoder;
        # 768*28*28 caps at ~768 tokens for a ~2-3x speedup with modest quality impact.
        proc_kwargs: dict[str, Any] = {
            "min_pixels": 256 * 28 * 28,
            "max_pixels": 768 * 28 * 28,
        }
        if self._revision is not None:
            proc_kwargs["revision"] = self._revision
        install_transformers_security_fixes()
        self._processor = Qwen2VLProcessor.from_pretrained(self._model_name_or_path, **proc_kwargs)
        tokenizer = self._processor.tokenizer  # ty: ignore[unresolved-attribute]
        tokenizer.padding_side = "left"

        # Load model using inlined ColQwen2_5 class
        ColQwen2_5 = _make_colqwen2_5_cls()

        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "device_map": device,
        }
        if attn_impl is not None:
            load_kwargs["attn_implementation"] = attn_impl
        if self._revision is not None:
            # The checkpoint is a PEFT adapter repo: transformers resolves
            # adapter_config.json, swaps the load target to its
            # base_model_name_or_path, and applies the TOP-LEVEL revision to
            # that base-weights download - where this repo's sha does not
            # exist (run 32963263930: "vidore/colqwen2.5-base does not appear
            # to have a file named ... model.safetensors"). adapter_kwargs
            # scopes the pin to the adapter repo's config and weights; the
            # base stays on its own default branch, exactly as it did before
            # the pin existed.
            load_kwargs["adapter_kwargs"] = {"revision": self._revision}

        self._model = ColQwen2_5.from_pretrained(  # ty: ignore[unresolved-attribute]
            self._model_name_or_path,
            **load_kwargs,
        ).eval()

        self._multivector_dim = getattr(self._model, "dim", 128)

        # FIX[#1151]: rebind the Qwen2.5-VL vision Conv3d patch-embed (kernel ==
        # stride, run per-patch) to its matmul equivalent. The non-overlapping
        # Conv3d hits a pathologically slow per-patch cuDNN path that dominates the
        # vision-tower forward; the rebind is numerically identical (same weights).
        rebind_vision_patch_embed(self._model, "colqwen2")

    def _resolve_dtype(self) -> torch.dtype:
        if not self._device or not str(self._device).startswith("cuda"):
            return torch.float32
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return dtype_map.get(self._compute_precision, torch.bfloat16)

    def _resolve_attn_implementation(self, device: str) -> str | None:
        """Return "flash_attention_2" if available, else "sdpa"."""
        if not device.startswith("cuda"):
            return None
        try:
            import flash_attn  # ty: ignore[unresolved-import]

            return "flash_attention_2"
        except ImportError:
            logger.info("flash_attn not available, using sdpa attention")
            return "sdpa"

    # ------------------------------------------------------------------
    # Encode
    # ------------------------------------------------------------------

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
        self._check_loaded()
        self._validate_output_types(output_types)
        muvera = muvera_on_device(self._muvera, self._device, options)

        # Separate text-only queries from image items for batched processing
        fdes: list[np.ndarray | None] = []
        if is_query:
            encoded = [self._encode_text(item.text, muvera=muvera) for item in items if item.text is not None]
            multivector_list = [multivector for multivector, _ in encoded]
            fdes = [fde for _, fde in encoded]
        else:
            # An item of several pages is encoded from their concatenation, so the postprocessor does it.
            if any(item.images is not None and len(item.images) > 1 for item in items):
                muvera = None

            results: list[np.ndarray | None] = [None] * len(items)
            fdes = [None] * len(items)
            all_images: list[Image.Image] = []
            image_slots: list[tuple[int, int]] = []  # (item_idx, image_count)
            for idx, item in enumerate(items):
                has_images = item.images is not None and len(item.images) > 0
                if has_images:
                    images = self._load_images(item)
                    all_images.extend(images)
                    image_slots.append((idx, len(images)))
                elif item.text is not None:
                    results[idx], fdes[idx] = self._encode_text(item.text, is_query=False, muvera=muvera)
                else:
                    raise ValueError(_ERR_NO_INPUT)

            if all_images:
                image_mvs, image_fdes = self._encode_images_batched(all_images, muvera=muvera)
                cursor = 0
                for idx, count in image_slots:
                    segment = image_mvs[cursor : cursor + count]
                    fdes[idx] = image_fdes[cursor]
                    cursor += count
                    results[idx] = segment[0] if count == 1 else np.concatenate(segment, axis=0)

            multivector_list = [mv for mv in results if mv is not None]
            assert len(multivector_list) == len(items)

        output = EncodeOutput(
            multivector=multivector_list,
            batch_size=len(items),
            is_query=is_query,
            multivector_token_dim=self._multivector_dim,
        )
        if muvera is not None and multivector_list:
            output.dense = np.stack([fde for fde in fdes if fde is not None])
            output.dense_dim = muvera.target_dim
        return output

    def _encode_single_item(self, item: Any, *, is_query: bool) -> np.ndarray:
        has_text = item.text is not None
        has_images = item.images is not None and len(item.images) > 0

        if not has_text and not has_images:
            raise ValueError(_ERR_NO_INPUT)

        if is_query and has_text:
            return self._encode_text(item.text)[0]
        if has_images:
            return self._encode_images(self._load_images(item))
        # The top guard guarantees has_text once we get here.
        return self._encode_text(item.text)[0]

    # ------------------------------------------------------------------
    # Image encoding
    # ------------------------------------------------------------------

    def _load_images(self, item: Any) -> list[Image.Image]:
        # decode_image raises InvalidMediaError (-> 400 INVALID_INPUT) on
        # non-bytes or undecodable payloads, and converts to RGB.
        return [decode_image(img_input, image_index=j) for j, img_input in enumerate(item.images or [])]

    def _encode_images(self, images: list[Image.Image]) -> np.ndarray:
        """Encode images using ColQwen2.5 visual prompt pattern."""
        assert self._model is not None
        assert self._processor is not None

        # Process images with visual prompt prefix (replicates ColQwen2_5_Processor.process_images)
        with self._tokenizer_lock:
            batch = self._processor(
                text=[_VISUAL_PROMPT_PREFIX] * len(images),
                images=images,
                padding="longest",
                return_tensors="pt",
            )

        # Pad pixel_values per-image for batched inference
        # (handles variable number of patches per image)
        offsets = batch["image_grid_thw"][:, 1] * batch["image_grid_thw"][:, 2]
        pixel_values = list(torch.split(batch["pixel_values"], offsets.tolist()))
        batch["pixel_values"] = torch.nn.utils.rnn.pad_sequence(
            pixel_values,
            batch_first=True,
        )

        batch = {k: v.to(self._device) for k, v in batch.items()}

        with self._forward_lock, torch.inference_mode():
            embeddings = self._model(**batch)  # (batch, seq, 128)

        if len(images) == 1:
            result = embeddings[0].float().cpu().numpy()
        else:
            result = np.concatenate(
                [embeddings[i].float().cpu().numpy() for i in range(len(images))],
                axis=0,
            )

        # Free GPU memory from intermediate tensors to prevent OOM on
        # subsequent encode calls (L4 22GB GPUs are tight for VLM models).
        del embeddings, batch
        if self._device and self._device.startswith("cuda"):
            torch.cuda.empty_cache()

        return result

    def _encode_images_batched(
        self, images: list[Image.Image], *, muvera: MuveraPostprocessor | None = None
    ) -> tuple[list[np.ndarray], list[np.ndarray | None]]:
        """Encode multiple images in a single batched forward pass, with their MUVERA vectors if ``muvera``."""
        assert self._model is not None
        assert self._processor is not None

        # Process all images with visual prompt prefix
        with self._tokenizer_lock:
            batch = self._processor(
                text=[_VISUAL_PROMPT_PREFIX] * len(images),
                images=images,
                padding="longest",
                return_tensors="pt",
            )

        # Pad pixel_values per-image for batched inference
        offsets = batch["image_grid_thw"][:, 1] * batch["image_grid_thw"][:, 2]
        pixel_values = list(torch.split(batch["pixel_values"], offsets.tolist()))
        batch["pixel_values"] = torch.nn.utils.rnn.pad_sequence(
            pixel_values,
            batch_first=True,
        )

        batch = {k: v.to(self._device) for k, v in batch.items()}

        with self._forward_lock, torch.inference_mode():
            embeddings = self._model(**batch)  # (batch, seq, 128)

        tokens = [embeddings[i].float() for i in range(len(images))]
        results = [row.cpu().numpy() for row in tokens]
        fdes: list[np.ndarray | None] = [None] * len(tokens)
        if muvera is not None:
            fdes = list(muvera.encode_device(tokens, is_query=False).cpu().numpy())

        # Free GPU memory from intermediate tensors to prevent OOM on
        # subsequent encode calls (L4 22GB GPUs are tight for VLM models).
        del embeddings, batch, tokens
        if self._device and self._device.startswith("cuda"):
            torch.cuda.empty_cache()

        return results, fdes

    # ------------------------------------------------------------------
    # Text encoding
    # ------------------------------------------------------------------

    def _encode_text(
        self, text: str, *, is_query: bool = True, muvera: MuveraPostprocessor | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Encode query text with augmentation suffix, and its MUVERA vector if ``muvera``."""
        assert self._model is not None
        assert self._processor is not None

        # Add query augmentation tokens (replicates ColQwen2_5_Processor.process_queries)
        augmented = text + _QUERY_AUGMENTATION_TOKEN * _QUERY_AUGMENTATION_COUNT

        with self._tokenizer_lock:
            batch = self._processor(
                text=[augmented],
                return_tensors="pt",
                padding="longest",
            )
        batch = {k: v.to(self._device) for k, v in batch.items()}

        with self._forward_lock, torch.inference_mode():
            embeddings = self._model(**batch)  # (1, seq, 128)

        tokens = embeddings[0].float()
        fde = None if muvera is None else muvera.encode_device([tokens], is_query=is_query)[0].cpu().numpy()
        return tokens.cpu().numpy(), fde

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score(
        self,
        query: Any,
        items: list[Any],
        *,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> list[float]:
        """Score documents against a text query using MaxSim."""
        self._check_loaded()

        query_output = self.encode([query], output_types=["multivector"], is_query=True)
        if query_output.multivector is None:
            raise RuntimeError("Failed to encode query: no multivector output")
        query_vecs = query_output.multivector[0]

        doc_output = self.encode(items, output_types=["multivector"], is_query=False)
        if doc_output.multivector is None:
            raise RuntimeError("Failed to encode documents: no multivector output")

        query_tensor = torch.from_numpy(query_vecs).to(self._device)
        doc_tensors = [torch.from_numpy(d).to(self._device) for d in doc_output.multivector]
        return maxsim_scores(query_tensor, doc_tensors)

    def _validate_output_types(self, output_types: list[str]) -> None:
        unsupported = set(output_types) - {"multivector"}
        if unsupported:
            msg = f"Unsupported output types: {unsupported}. ColQwen2Adapter only supports 'multivector'."
            raise ValueError(msg)

    def get_postprocessors(self) -> dict[str, Any]:
        """Return the configured MUVERA multivector-to-dense postprocessor."""
        config = MuveraConfig(**self._muvera_config) if self._muvera_config else MuveraConfig()
        self._muvera = MuveraPostprocessor(token_dim=self._multivector_dim, config=config)
        return {"muvera": self._muvera}

    def get_preprocessor(self) -> Any:
        # ColQwen2.5 handles image processing internally via _encode_images()
        # because Qwen2VLProcessor requires text alongside images (visual prompt prefix).
        # The generic ImagePreprocessor doesn't support this pattern; image
        # batches reach the worker through the pipeline's passthrough path.
        # The base CharCountPreprocessor (cost-only; the adapter still owns its
        # own tokenization) is required so TEXT queries route through
        # ModelWorker batching instead of the unbatched direct-call path that
        # serialized per-request threads on _forward_lock (#2874).
        return super().get_preprocessor()
