"""One precision rule: ``BaseAdapter._resolve_dtype``, with each adapter's exception declared, not re-implemented."""

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path

import pytest
import torch
from sie_server.adapters._base_adapter import BaseAdapter

_ADAPTERS = Path(__file__).resolve().parents[2] / "src" / "sie_server" / "adapters"

# The only bodies of ``_resolve_dtype`` left, and why each one differs from the shared rule.
_DECLARED_EXCEPTIONS = {
    "_base_adapter.py:BaseAdapter": "the shared rule",
    "glm_ocr/__init__.py:GlmOcrAdapter": "not a BaseAdapter, float16 on CUDA gives garbage output",
    "lighton_ocr/adapter.py:LightOnOCRAdapter": "not a BaseAdapter, float16 on CUDA gives garbage output",
}


def _definitions() -> set[str]:
    found = set()
    for path in sorted(_ADAPTERS.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for cls in ast.walk(tree):
            if isinstance(cls, ast.ClassDef) and any(
                isinstance(node, ast.FunctionDef) and node.name == "_resolve_dtype" for node in cls.body
            ):
                found.add(f"{path.relative_to(_ADAPTERS).as_posix()}:{cls.name}")
    return found


def test_only_the_declared_exceptions_define_resolve_dtype() -> None:
    assert _definitions() == set(_DECLARED_EXCEPTIONS)


def _probe(cls: type, device: str | None, precision: str) -> BaseAdapter:
    # The rule reads two attributes, so the adapter is never constructed or loaded.
    adapter = object.__new__(cls)
    adapter._device = device
    adapter._compute_precision = precision
    return adapter


class _Everywhere:
    half_precision_devices = None


class _CudaOnly:
    half_precision_devices = ("cuda",)


@pytest.mark.parametrize(
    ("cls", "device", "precision", "expected"),
    [
        (_Everywhere, "cpu", "bfloat16", torch.bfloat16),
        (_Everywhere, "mps", "float16", torch.float16),
        (_Everywhere, "cuda:0", "float32", torch.float32),
        (_CudaOnly, "cuda:0", "float16", torch.float16),
        (_CudaOnly, "cuda", "bfloat16", torch.bfloat16),
        (_CudaOnly, "cpu", "bfloat16", torch.float32),
        (_CudaOnly, "mps", "float16", torch.float32),
        (_CudaOnly, None, "float16", torch.float32),
    ],
)
def test_the_shared_rule_keeps_float32_off_the_declared_devices(
    cls: type, device: str | None, precision: str, expected: torch.dtype
) -> None:
    assert BaseAdapter._resolve_dtype(_probe(cls, device, precision)) == expected


F16, BF16, F32 = torch.float16, torch.bfloat16, torch.float32
RAISES = ValueError
_DEVICES = ("cpu", "mps", "cuda:0")
_PRECISIONS = ("float16", "bfloat16", "float32")

# What ``_resolve_dtype`` returned on main before the overrides were removed, for every adapter
# class that has it. Each row is (cpu, mps, cuda:0), each of those is (float16, bfloat16, float32)
# as the profile's precision. Recorded from the old per-adapter code. Do not regenerate it from
# the current code: a change here is a change in the precision a model is served in.
_PINNED = {
    "_base_adapter:BaseAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "_flash_base:FlashBaseAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "bert_flash:BertFlashAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "bert_flash_cross_encoder:BertFlashCrossEncoderAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "bge_m3:BGEM3Adapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "bge_m3_flag:BGEM3FlagAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "bge_m3_flash:BGEM3FlashAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "clip:CLIPAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "cohere_asr.adapter:CohereAsrAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "colbert:ColBERTAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "colbert_modernbert_flash.adapter:ColBERTModernBERTFlashAdapter": (
        (F16, BF16, F32),
        (F16, BF16, F32),
        (F16, BF16, F32),
    ),
    "colbert_rotary_flash:ColBERTRotaryFlashAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "colpali:ColPaliAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "colqwen2:ColQwen2Adapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "colqwen3:ColQwen3Adapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "colsmol:ColSmolAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "cross_encoder.runtime_lora:CrossEncoderLoraAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "cross_encoder:CrossEncoderAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "decision.base:DecisionBatchAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "decision.clef:ClefDecisionAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "decision.qwen:QwenDecisionAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "decision.qwen_label_token:QwenLabelTokenAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "decision.qwen_rule_reader:QwenRuleReaderAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "decision_lora.adapter:DecisionLoraAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "docling.adapter:DoclingAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "donut:DonutAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "fake.adapter:FakeAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "florence2:Florence2Adapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "gliclass.runtime_lora:GLiClassLoraAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "gliclass:GLiClassAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "gliformer.adapter:GLiFormerAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "gliner2.adapter:GLiNER2Adapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "gliner2.classification:GLiNER2ClassificationAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "gliner2.decide:GLiNER2DecideAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "gliner2.decide_lora:GLiNER2DecideLoraAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "gliner2.entities:GLiNER2EntitiesAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "gliner2.entity_lora:GLiNER2EntityLoraAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "gliner:GLiNERAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "gliner_bi:GLiNERBiAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "gliner_union.adapter:GLiNERUnionAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "glirel:GLiRELAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "glm_ocr:GlmOcrAdapter": ((F32, F32, F32), (F32, F32, F32), (RAISES, BF16, F32)),
    "granite_speech.adapter:GraniteSpeechAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "grounding_dino.adapter:GroundingDINOAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "gte_sparse_flash:GTESparseFlashAdapter": ((F32, F32, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "jina_flash_cross_encoder:JinaFlashCrossEncoderAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "kokoro.adapter:KokoroAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "laya.adapter:LayaAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "laya.runtime_lora:LayaLoraAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "lighton_ocr.adapter:LightOnOCR3Adapter": ((F32, F32, F32), (F32, F32, F32), (RAISES, BF16, F32)),
    "lighton_ocr.adapter:LightOnOCRAdapter": ((F32, F32, F32), (F32, F32, F32), (RAISES, BF16, F32)),
    "mineru_vl:MinerUVLAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "modernbert_flash:ModernBERTFlashAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "modernbert_flash_cross_encoder:ModernBertFlashCrossEncoderAdapter": (
        (F16, BF16, F32),
        (F16, BF16, F32),
        (F16, BF16, F32),
    ),
    "native_causal_cross_encoder.adapter:NativeCausalCrossEncoderAdapter": (
        (F16, BF16, F32),
        (F16, BF16, F32),
        (F16, BF16, F32),
    ),
    "nemo_colembed:NemoColEmbedAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "nli_classification:NLIClassificationAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "nli_classification_flash:NLIClassificationFlashAdapter": ((F32, F32, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "nomic_flash:NomicFlashAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "owlv2.adapter:Owlv2Adapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "paddleocr_vl:PaddleOCRVLAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "parakeet.adapter:ParakeetTDTAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "pplx_decider.adapter:PerplexityDecisionAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "pplx_decider.runtime_lora:PerplexityDecisionLoraAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "privacy_filter.adapter:PrivacyFilterAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "pytorch_embedding.adapter:PyTorchEmbeddingAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "pytorch_embedding_tf5.adapter:PyTorchEmbeddingTF5Adapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "qwen2_flash:Qwen2FlashAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "qwen2_flash_cross_encoder.adapter:Qwen2FlashCrossEncoderAdapter": (
        (F16, BF16, F32),
        (F16, BF16, F32),
        (F16, BF16, F32),
    ),
    "qwen3_vl_embedding:Qwen3VLEmbeddingAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "qwen3_vl_reranker.adapter:Qwen3VLRerankerAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "remote.openai:OpenAIUpstreamAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "remote.sie:SieUpstreamAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "rope_flash:RoPEFlashAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "sam3.adapter:Sam3Adapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "sentence_transformer:SentenceTransformerDenseAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "sentence_transformer:SentenceTransformerSparseAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "sentence_transformer_tf5.adapter:SentenceTransformerTF5DenseAdapter": (
        (F16, BF16, F32),
        (F16, BF16, F32),
        (F16, BF16, F32),
    ),
    "sequence_classification.adapter:SequenceClassificationAdapter": (
        (F32, F32, F32),
        (F16, BF16, F32),
        (F16, BF16, F32),
    ),
    "sglang.decision:SGLangDecisionAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "sglang.embedding:SGLangEmbeddingAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "sglang.label_token:SGLangLabelTokenAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "siglip.adapter:SiglipAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "splade_flash.adapter:SPLADEFlashAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "st_sparse_vision.adapter:SparseEncoderVisionAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "topk_embed.adapter:TopkEmbedAdapter": ((F16, BF16, F32), (F16, BF16, F32), (F16, BF16, F32)),
    "whisper.adapter:WhisperAdapter": ((F32, F32, F32), (F32, F32, F32), (F16, BF16, F32)),
    "xlm_roberta_flash:XLMRobertaFlashAdapter": ((F32, F32, F32), (F16, BF16, F32), (F16, BF16, F32)),
}


def _served(cls: type, device: str, precision: str) -> torch.dtype | type[Exception]:
    abstract = getattr(cls, "__abstractmethods__", frozenset())
    concrete = (
        type(f"_{cls.__name__}Probe", (cls,), dict.fromkeys(abstract, lambda *_a, **_k: None)) if abstract else cls
    )
    adapter = _probe(concrete, device, precision)
    takes_device = len(inspect.signature(cls._resolve_dtype).parameters) > 1
    try:
        return adapter._resolve_dtype(device) if takes_device else adapter._resolve_dtype()
    except ValueError:
        return RAISES


@pytest.mark.parametrize(("path", "pinned"), sorted(_PINNED.items()))
def test_each_adapter_keeps_the_dtype_main_served(path: str, pinned: tuple[tuple[object, ...], ...]) -> None:
    module, name = path.split(":")
    cls = getattr(importlib.import_module(f"sie_server.adapters.{module}"), name)
    served = tuple(tuple(_served(cls, device, precision) for precision in _PRECISIONS) for device in _DEVICES)
    assert dict(zip(_DEVICES, served, strict=True)) == dict(zip(_DEVICES, pinned, strict=True))
