from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import yaml
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from sie_sdk.bundle_utils import match_bundle_models
from sie_server.adapters._types import ComputePrecision
from sie_server.adapters.cohere_asr.adapter import SUPPORTED_LANGUAGES, CohereAsrAdapter
from sie_server.core.loader import load_model_configs, reject_unknown_loadtime_options, resolve_adapter_class
from sie_server.core.prepared import AudioPayload, PreparedItem
from sie_server.core.preprocessor.audio import AudioPreprocessor
from sie_server.types.inputs import InvalidInputError, Item

SERVER_ROOT = Path(__file__).resolve().parents[2]
MODELS = SERVER_ROOT / "models"
BUNDLES = SERVER_ROOT / "bundles"
MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
SAMPLE_RATE = 16_000


def _payload(seconds: float, *, level: int = 0, sample_rate: int = SAMPLE_RATE) -> AudioPayload:
    """Constant PCM; ``level`` identifies the recording in the stand-in model."""
    samples = np.full(round(seconds * SAMPLE_RATE), level, dtype="<i2")
    return AudioPayload(
        pcm_s16le=samples.tobytes(),
        sample_rate=sample_rate,
        sample_count=samples.shape[0],
        duration_ms=round(seconds * 1_000),
        source_sample_rate=sample_rate,
        source_sample_count=samples.shape[0],
        source_channels=1,
        container="wav",
    )


def _prepared(*payloads: AudioPayload) -> list[PreparedItem[AudioPayload]]:
    return [
        PreparedItem(payload=payload, cost=payload.duration_ms, original_index=index)
        for index, payload in enumerate(payloads)
    ]


class _Inputs(dict[str, Any]):
    def to(self, device: str, dtype: torch.dtype) -> _Inputs:
        self.moved = (device, dtype)
        return self


class _Processor:
    """Turn each row into the sequence ``[level, seconds]`` and join texts like the real processor."""

    tokenizer = None

    def __init__(self) -> None:
        self.passes: list[list[float]] = []
        self.languages: list[str | None] = []
        self.chunk_index: list[tuple[int, int]] = []

    def apply_transcription_request(self, audio: list[np.ndarray], language: str | None) -> _Inputs:
        self.passes.append([row.shape[0] / SAMPLE_RATE for row in audio])
        self.languages.append(language)
        rows = [[round(float(row[0]) * 32_768), round(row.shape[0] / SAMPLE_RATE)] for row in audio]
        return _Inputs(input_features=torch.tensor(rows))

    def decode(
        self, sequences: list[list[int]], *, skip_special_tokens: bool, audio_chunk_index: list[tuple[int, int]]
    ) -> list[str]:
        assert skip_special_tokens is True
        self.chunk_index = audio_chunk_index
        texts: dict[int, list[str]] = {}
        for (request, _), (level, _) in zip(audio_chunk_index, sequences, strict=True):
            texts.setdefault(request, []).append(f"r{level}")
        return [" ".join(texts[request]) for request in sorted(texts)]


def _loaded_adapter(**kwargs: Any) -> tuple[CohereAsrAdapter, _Processor]:
    adapter = CohereAsrAdapter(MODEL_ID, **kwargs)
    processor = _Processor()
    adapter._processor = processor
    adapter._model = MagicMock()
    adapter._model.generate.side_effect = lambda input_features: input_features
    adapter._preprocessor = AudioPreprocessor()
    adapter._device = "cpu"
    return adapter, processor


def test_capabilities_and_encode_contract() -> None:
    adapter = CohereAsrAdapter(MODEL_ID)

    assert adapter.capabilities.inputs == ["audio"]
    assert adapter.capabilities.outputs == ["json"]
    assert adapter.get_preprocessor() is None
    with pytest.raises(NotImplementedError, match=r"Use extract\(\) instead"):
        adapter.encode([Item(text="hello")], ["dense"])
    with pytest.raises(ValueError, match="max_padded_batch_ms"):
        CohereAsrAdapter(MODEL_ID, max_padded_batch_ms=0)


def test_extract_requires_loaded_prepared_audio() -> None:
    with pytest.raises(RuntimeError, match="Model not loaded"):
        CohereAsrAdapter(MODEL_ID).extract([Item()])

    adapter, _ = _loaded_adapter()
    with pytest.raises(ValueError, match="Rust-prepared audio"):
        adapter.extract([Item()])
    with pytest.raises(ValueError, match="requires 16000 Hz audio"):
        adapter.extract([Item()], prepared_items=_prepared(_payload(1, sample_rate=8_000)))
    with pytest.raises(InvalidInputError, match="entity labels"):
        adapter.extract([Item()], labels=["person"], prepared_items=_prepared(_payload(1)))
    with pytest.raises(InvalidInputError, match="output_schema"):
        adapter.extract([Item()], output_schema={"type": "object"}, prepared_items=_prepared(_payload(1)))


@pytest.mark.parametrize(
    ("options", "instruction", "message"),
    [
        ({"transcript_mode": "clean"}, None, "unsupported Cohere transcription options: transcript_mode"),
        ({"language": "hu"}, None, "this model transcribes 14 languages"),
        ({"language": ""}, None, "is not supported"),
        ({"language": 7}, None, "is not supported"),
        ({}, "domain vocabulary", "does not accept a prompt"),
        ({"temperature": 0.2}, None, "temperature must be 0 or omitted"),
        ({"temperature": True}, None, "temperature must be 0 or omitted"),
        ({"timestamp_granularities": ["word"]}, None, "served without timestamps"),
    ],
)
def test_extract_rejects_invalid_options(options: dict[str, Any], instruction: str | None, message: str) -> None:
    adapter, processor = _loaded_adapter()

    with pytest.raises(InvalidInputError, match=message):
        adapter.extract([Item()], options=options, instruction=instruction, prepared_items=_prepared(_payload(1)))
    assert processor.passes == []


@pytest.mark.parametrize(
    ("options", "language"),
    [
        (None, None),
        ({"language": None, "temperature": 0.0, "timestamp_granularities": []}, None),
        ({"language": "en"}, "en"),
        ({"language": " JA ", "temperature": 0}, "ja"),
    ],
)
def test_language_steers_the_request_and_is_reported(options: dict[str, Any] | None, language: str | None) -> None:
    adapter, processor = _loaded_adapter()

    output = adapter.extract([Item()], options=options, instruction=" ", prepared_items=_prepared(_payload(1, level=5)))

    assert processor.languages == [language]
    assert output.data == [{"text": "r5", "language": language, "duration_ms": 1_000}]
    assert output.entities == [[]]


def test_batch_is_decoded_longest_first_within_the_budget_and_keeps_request_order() -> None:
    adapter, processor = _loaded_adapter(max_padded_batch_ms=20_000)

    output = adapter.extract(
        [Item()] * 4,
        prepared_items=_prepared(
            _payload(2, level=1), _payload(10, level=2), _payload(9, level=3), _payload(4, level=4)
        ),
    )

    assert processor.passes == [[10, 9], [4, 2]]
    assert output.data is not None
    assert [row["text"] for row in output.data] == ["r1", "r2", "r3", "r4"]


def test_long_recording_is_cut_at_the_quietest_moment_and_joined_by_the_processor() -> None:
    long = _payload(60, level=900)
    samples = np.frombuffer(long.pcm_s16le, dtype="<i2").copy()
    samples[32 * SAMPLE_RATE : 32 * SAMPLE_RATE + 1_600] = 0
    long = dataclasses.replace(long, pcm_s16le=samples.tobytes())
    adapter, processor = _loaded_adapter()

    output = adapter.extract([Item(), Item()], prepared_items=_prepared(_payload(3, level=7), long))

    # The cut is the middle of the silent 100 ms frame at 32 s.
    assert sorted(length for lengths in processor.passes for length in lengths) == [3, 27.95, 32.05]
    assert processor.chunk_index == [(0, 0), (1, 0), (1, 1)]
    assert output.data is not None
    assert output.data[0]["text"] == "r7"
    assert output.data[1]["text"].split()[0] == "r900"
    assert output.data[1]["duration_ms"] == 60_000


def test_clip_too_short_to_normalize_returns_no_text_beside_a_normal_one() -> None:
    adapter, processor = _loaded_adapter()

    output = adapter.extract([Item(), Item()], prepared_items=_prepared(_payload(0.01), _payload(2, level=3)))

    assert processor.passes == [[2]]
    assert processor.chunk_index == [(0, 0)]
    assert output.data == [
        {"text": "", "language": None, "duration_ms": 10},
        {"text": "r3", "language": None, "duration_ms": 2_000},
    ]
    only_short = adapter.extract([Item()], prepared_items=_prepared(_payload(0.01)))
    assert only_short.data == [{"text": "", "language": None, "duration_ms": 10}]


@pytest.mark.parametrize(
    ("device", "precision", "dtype"),
    [("cpu", "bfloat16", torch.float32), ("cuda:0", "bfloat16", torch.bfloat16), ("cuda", "float16", torch.float16)],
)
def test_load_pins_revision_and_reads_the_feature_extractor(
    monkeypatch: pytest.MonkeyPatch, device: str, precision: ComputePrecision, dtype: torch.dtype
) -> None:
    auto_processor, auto_model = MagicMock(), MagicMock()
    auto_processor.from_pretrained.return_value = SimpleNamespace(
        feature_extractor=SimpleNamespace(sampling_rate=16_000, hop_length=160)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(__version__="5.27.1", AutoProcessor=auto_processor, AutoModelForSpeechSeq2Seq=auto_model),
    )
    adapter = CohereAsrAdapter(MODEL_ID, compute_precision=precision, revision="abc123")

    adapter.load(device)

    auto_processor.from_pretrained.assert_called_once_with(MODEL_ID, revision="abc123")
    auto_model.from_pretrained.assert_called_once_with(MODEL_ID, dtype=dtype, use_safetensors=True, revision="abc123")
    auto_model.from_pretrained.return_value.to.assert_called_once_with(device)
    assert (adapter._sample_rate, adapter._min_samples) == (16_000, 320)
    assert isinstance(adapter.get_preprocessor(), AudioPreprocessor)
    adapter.unload()
    assert adapter._model is None
    assert adapter._processor is None


def test_model_config_is_pinned_audio_extract_and_routed_by_transformers5() -> None:
    config = load_model_configs(MODELS)[MODEL_ID]

    assert config.hf_id == MODEL_ID
    assert config.hf_revision == "d99838e261282b5198596c33d7a106ca66230ff0"
    assert config.inputs.audio is True
    assert config.inputs.text is False
    assert config.tasks.extract is not None
    profile = config.resolve_profile("default")
    # One 12-minute request (SIE's per-request audio cap) per extract call.
    assert profile.max_batch_tokens == 12 * 60 * 1_000
    adapter_class = resolve_adapter_class(config, MODELS)
    assert adapter_class is CohereAsrAdapter
    reject_unknown_loadtime_options(adapter_class, profile.loadtime, model_name=MODEL_ID)
    assert MODEL_ID in match_bundle_models(BUNDLES / "transformers5.yaml", MODELS)
    assert MODEL_ID not in match_bundle_models(BUNDLES / "default.yaml", MODELS)


def test_transformers5_bundle_admits_only_releases_with_the_architecture() -> None:
    bundle = yaml.safe_load((BUNDLES / "transformers5.yaml").read_text())

    assert "sie_server.adapters.cohere_asr.adapter" in bundle["adapters"]
    (floor,) = [spec for spec in SpecifierSet(bundle["deps"]["transformers"]) if spec.operator == ">="]
    assert Version(floor.version) >= Version("5.27.0")
    assert len(SUPPORTED_LANGUAGES) == 14
