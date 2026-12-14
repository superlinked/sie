"""One precision rule: ``BaseAdapter._resolve_dtype``, with each adapter's exception declared, not re-implemented."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest
import torch
from sie_server.adapters._base_adapter import BaseAdapter

_ADAPTERS = Path(__file__).resolve().parents[2] / "src" / "sie_server" / "adapters"

# The only bodies of ``_resolve_dtype`` left, and why each one differs from the shared rule.
_DECLARED_EXCEPTIONS = {
    "_base_adapter.py:BaseAdapter": "the shared rule",
    "embedding_gemma2/adapter.py:EmbeddingGemma2Adapter": "the model overflows float16",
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


# The dtype each adapter served before its own body was removed, on CPU, MPS and CUDA.
_ON_CUDA_ONLY = ("float32", "float32", "half")
_OFF_CPU_ONLY = ("float32", "half", "half")
_EVERYWHERE = ("half", "half", "half")
_SERVED = {
    "clip:CLIPAdapter": _ON_CUDA_ONLY,
    "colbert:ColBERTAdapter": _ON_CUDA_ONLY,
    "colpali:ColPaliAdapter": _ON_CUDA_ONLY,
    "colqwen2:ColQwen2Adapter": _ON_CUDA_ONLY,
    "colqwen3:ColQwen3Adapter": _ON_CUDA_ONLY,
    "colsmol:ColSmolAdapter": _ON_CUDA_ONLY,
    "donut:DonutAdapter": _ON_CUDA_ONLY,
    "florence2:Florence2Adapter": _ON_CUDA_ONLY,
    "granite_speech.adapter:GraniteSpeechAdapter": _ON_CUDA_ONLY,
    "grounding_dino.adapter:GroundingDINOAdapter": _ON_CUDA_ONLY,
    "nemo_colembed:NemoColEmbedAdapter": _ON_CUDA_ONLY,
    "owlv2.adapter:Owlv2Adapter": _ON_CUDA_ONLY,
    "parakeet.adapter:ParakeetTDTAdapter": _ON_CUDA_ONLY,
    "qwen3_vl_embedding:Qwen3VLEmbeddingAdapter": _ON_CUDA_ONLY,
    "qwen3_vl_reranker.adapter:Qwen3VLRerankerAdapter": _ON_CUDA_ONLY,
    "sam3.adapter:Sam3Adapter": _ON_CUDA_ONLY,
    "siglip.adapter:SiglipAdapter": _ON_CUDA_ONLY,
    "whisper.adapter:WhisperAdapter": _ON_CUDA_ONLY,
    "gte_sparse_flash:GTESparseFlashAdapter": _OFF_CPU_ONLY,
    "nli_classification_flash:NLIClassificationFlashAdapter": _OFF_CPU_ONLY,
    "sequence_classification.adapter:SequenceClassificationAdapter": _OFF_CPU_ONLY,
    "xlm_roberta_flash:XLMRobertaFlashAdapter": _OFF_CPU_ONLY,
    "colbert_modernbert_flash.adapter:ColBERTModernBERTFlashAdapter": _EVERYWHERE,
    "colbert_rotary_flash:ColBERTRotaryFlashAdapter": _EVERYWHERE,
    "jina_flash_cross_encoder:JinaFlashCrossEncoderAdapter": _EVERYWHERE,
    "modernbert_flash_cross_encoder:ModernBertFlashCrossEncoderAdapter": _EVERYWHERE,
    "qwen2_flash:Qwen2FlashAdapter": _EVERYWHERE,
    "qwen2_flash_cross_encoder.adapter:Qwen2FlashCrossEncoderAdapter": _EVERYWHERE,
    "splade_flash.adapter:SPLADEFlashAdapter": _EVERYWHERE,
}


@pytest.mark.parametrize(("path", "served"), sorted(_SERVED.items()))
@pytest.mark.parametrize("precision", ["float16", "bfloat16", "float32"])
def test_each_adapter_keeps_the_dtype_it_served(path: str, served: tuple[str, ...], precision: str) -> None:
    module, name = path.split(":")
    cls = getattr(importlib.import_module(f"sie_server.adapters.{module}"), name)
    half = getattr(torch, precision)
    for device, rule in zip(("cpu", "mps", "cuda:0"), served, strict=True):
        expected = half if rule == "half" else torch.float32
        assert _probe(cls, device, precision)._resolve_dtype() == expected, f"{path} on {device}"
