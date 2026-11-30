from __future__ import annotations

import base64
import io
import json
import sys
import wave
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
from sie_sdk.bundle_utils import match_bundle_models
from sie_server.adapters.kokoro.adapter import SAMPLE_RATE, KokoroAdapter, wav_bytes
from sie_server.core.loader import load_model_configs, reject_unknown_loadtime_options, resolve_adapter_class
from sie_server.types.inputs import InvalidInputError, Item

SERVER_ROOT = Path(__file__).resolve().parents[2]
MODELS = SERVER_ROOT / "models"
BUNDLES = SERVER_ROOT / "bundles"
MODEL_ID = "hexgrad/Kokoro-82M"
# Samples the fake model returns per phoneme at speed 1.0.
SAMPLES_PER_PHONEME = 240
VOCAB = {letter: index for index, letter in enumerate("abcdefghijklmnopqrstuvwxyz", start=1)}


class _FakeKModel:
    instances: ClassVar[list[_FakeKModel]] = []

    def __init__(self, repo_id: str | None = None, config: str | None = None, model: str | None = None) -> None:
        self.repo_id = repo_id
        self.config = config
        self.model = model
        self.vocab = VOCAB
        self.device: str | None = None
        _FakeKModel.instances.append(self)

    def to(self, device: str) -> _FakeKModel:
        self.device = device
        return self

    def eval(self) -> _FakeKModel:
        return self


class _FakeKPipeline:
    instances: ClassVar[list[_FakeKPipeline]] = []

    def __init__(self, lang_code: str, repo_id: str | None = None, model: Any = True) -> None:
        self.lang_code = lang_code
        self.repo_id = repo_id
        self.model = model
        self.calls: list[tuple[str, str, float]] = []
        _FakeKPipeline.instances.append(self)

    def __call__(self, text: str, voice: str, speed: float = 1.0) -> Any:
        # One chunk per sentence; the "phonemes" are the sentence's characters,
        # so spaces and punctuation are outside the vocabulary.
        self.calls.append((text, voice, speed))
        for sentence in (part.strip() for part in text.split(".")):
            if not sentence:
                continue
            phonemes = sentence.lower()
            samples = round(len(phonemes) * SAMPLES_PER_PHONEME / speed)
            yield SimpleNamespace(phonemes=phonemes, audio=torch.full((samples,), 0.5))


@pytest.fixture
def kokoro_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = ModuleType("kokoro")
    module.KModel = _FakeKModel  # type: ignore[attr-defined]
    module.KPipeline = _FakeKPipeline  # type: ignore[attr-defined]
    _FakeKModel.instances.clear()
    _FakeKPipeline.instances.clear()
    monkeypatch.setitem(sys.modules, "kokoro", module)
    return module


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    (tmp_path / "config.json").write_text(json.dumps({"vocab": VOCAB}))
    (tmp_path / "kokoro-v1_0.pth").write_bytes(b"")
    (tmp_path / "voices").mkdir()
    for voice in ("af_heart", "bf_emma"):
        (tmp_path / "voices" / f"{voice}.pt").write_bytes(b"")
    return tmp_path


def _loaded(checkpoint: Path, **kwargs: Any) -> KokoroAdapter:
    adapter = KokoroAdapter(checkpoint, **kwargs)
    adapter.load("cpu")
    return adapter


def _pipeline(lang: str) -> _FakeKPipeline:
    return next(pipeline for pipeline in _FakeKPipeline.instances if pipeline.lang_code == lang)


def _decode_wav(entry: dict[str, Any]) -> tuple[wave._wave_params, np.ndarray]:
    with wave.open(io.BytesIO(base64.b64decode(entry["audio"])), "rb") as reader:
        params = reader.getparams()
        frames = np.frombuffer(reader.readframes(params.nframes), dtype="<i2")
    return params, frames


def test_load_builds_the_model_from_local_files_and_one_pipeline_per_english(
    kokoro_module: ModuleType, checkpoint: Path
) -> None:
    adapter = _loaded(checkpoint)

    (model,) = _FakeKModel.instances
    assert model.config == str(checkpoint / "config.json")
    assert model.model == str(checkpoint / "kokoro-v1_0.pth")
    assert model.device == "cpu"
    assert sorted(pipeline.lang_code for pipeline in _FakeKPipeline.instances) == ["a", "b"]
    assert all(pipeline.model is model for pipeline in _FakeKPipeline.instances)

    adapter.unload()
    with pytest.raises(RuntimeError, match="Model not loaded"):
        adapter.extract([Item(text="Hello.")])


def test_load_requires_the_default_voice(kokoro_module: ModuleType, checkpoint: Path) -> None:
    (checkpoint / "voices" / "af_heart.pt").unlink()
    with pytest.raises(FileNotFoundError, match="af_heart"):
        _loaded(checkpoint)


def test_extract_returns_one_pcm16_wav_per_item_and_counts_phoneme_ids(
    kokoro_module: ModuleType, checkpoint: Path
) -> None:
    adapter = _loaded(checkpoint)

    output = adapter.extract([Item(text="Hello world. Bye."), Item(text="Second item")])

    assert output.batch_size == 2
    assert output.errors is None
    assert output.entities == [[], []]
    assert output.data is not None
    first, second = output.data
    params, frames = _decode_wav(first)
    assert (params.nchannels, params.sampwidth, params.framerate) == (1, 2, SAMPLE_RATE)
    # "hello world" (11 characters) + "bye" (3), 240 samples each.
    assert frames.shape[0] == 14 * SAMPLES_PER_PHONEME
    assert int(frames[0]) == round(0.5 * 32_767)
    assert first["format"] == "wav"
    assert first["sample_rate"] == SAMPLE_RATE
    assert first["duration_ms"] == 14 * SAMPLES_PER_PHONEME * 1_000 // SAMPLE_RATE
    assert first["voice"] == "af_heart"
    assert _decode_wav(second)[1].shape[0] == 11 * SAMPLES_PER_PHONEME
    # Letters only (the space is outside the vocabulary) plus two boundary ids per chunk.
    assert output.input_token_counts == [(10 + 2) + (3 + 2), 10 + 2]
    assert _pipeline("a").calls[0][1] == str(checkpoint / "voices" / "af_heart.pt")


def test_options_select_voice_speed_and_language(kokoro_module: ModuleType, checkpoint: Path) -> None:
    adapter = _loaded(checkpoint)

    output = adapter.extract([Item(text="Hello")], options={"voice": "bf_emma", "speed": 2, "lang": "en-GB"})

    assert _pipeline("a").calls == []
    assert _pipeline("b").calls == [("Hello", str(checkpoint / "voices" / "bf_emma.pt"), 2.0)]
    assert output.data is not None
    assert output.data[0]["voice"] == "bf_emma"
    assert _decode_wav(output.data[0])[1].shape[0] == 5 * SAMPLES_PER_PHONEME // 2


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"voice": "zz_nobody"}, "unknown Kokoro voice 'zz_nobody'"),
        ({"voice": 3}, "unknown Kokoro voice 3"),
        ({"speed": 0.25}, "speed must be a number from 0.5 to 2.0"),
        ({"speed": True}, "speed must be a number"),
        ({"speed": "fast"}, "speed must be a number"),
        ({"lang": "j"}, "lang must be one of"),
        ({"temperature": 0.3}, "unsupported Kokoro options: temperature"),
    ],
)
def test_invalid_options_are_client_errors(
    kokoro_module: ModuleType, checkpoint: Path, options: dict[str, Any], message: str
) -> None:
    adapter = _loaded(checkpoint)
    with pytest.raises(InvalidInputError, match=message):
        adapter.extract([Item(text="Hello")], options=options)


def test_labels_and_output_schema_are_rejected(kokoro_module: ModuleType, checkpoint: Path) -> None:
    adapter = _loaded(checkpoint)
    with pytest.raises(InvalidInputError, match="labels"):
        adapter.extract([Item(text="Hello")], labels=["person"])
    with pytest.raises(InvalidInputError, match="output_schema"):
        adapter.extract([Item(text="Hello")], output_schema={"type": "object"})
    with pytest.raises(InvalidInputError, match="output_schema"):
        adapter.extract([Item(text="Hello")], output_schema={})


def test_item_over_the_character_cap_fails_alone(kokoro_module: ModuleType, checkpoint: Path) -> None:
    adapter = _loaded(checkpoint, max_chars_per_item=10)

    output = adapter.extract([Item(text="a" * 11), Item(text="Short"), Item(text="   ")])

    assert output.errors is not None
    too_long, ok, empty = output.errors
    assert too_long is not None
    assert too_long.code == "INPUT_TOO_LONG"
    assert "11 characters" in too_long.message
    assert ok is None
    assert empty is not None
    assert empty.code == "INVALID_INPUT"
    assert output.data is not None
    assert output.data[0] == {}
    assert output.data[1]["format"] == "wav"
    assert output.input_token_counts == [0, 5 + 2, 0]
    assert [call[0] for call in _pipeline("a").calls] == ["Short"]


def test_character_cap_shrinks_with_slower_speech(kokoro_module: ModuleType, checkpoint: Path) -> None:
    adapter = _loaded(checkpoint, max_chars_per_item=10)

    output = adapter.extract([Item(text="a" * 6)], options={"speed": 0.5})

    assert output.errors is not None
    assert output.errors[0] is not None
    assert output.errors[0].code == "INPUT_TOO_LONG"
    assert "limit at speed 0.5 is 5" in output.errors[0].message


def test_audio_longer_than_the_cap_fails_alone(kokoro_module: ModuleType, checkpoint: Path) -> None:
    # 10 ms of audio is 240 samples: one phoneme.
    adapter = _loaded(checkpoint, max_audio_ms=10)

    output = adapter.extract([Item(text="ab"), Item(text="a")])

    assert output.errors is not None
    assert output.errors[0] is not None
    assert output.errors[0].code == "INPUT_TOO_LONG"
    assert output.errors[1] is None
    # A refused item counts nothing, although the model read its phoneme ids.
    assert output.input_token_counts == [0, 1 + 2]


def test_extract_item_costs_are_characters(checkpoint: Path) -> None:
    adapter = KokoroAdapter(checkpoint)
    assert adapter.extract_item_costs([Item(text="Hello"), Item(text=""), Item()]) == [5, 0, 0]


def test_constructor_rejects_invalid_caps() -> None:
    with pytest.raises(ValueError, match="max_chars_per_item"):
        KokoroAdapter(MODEL_ID, max_chars_per_item=0)
    with pytest.raises(ValueError, match="max_audio_ms"):
        KokoroAdapter(MODEL_ID, max_audio_ms=-1)


def test_wav_bytes_clips_to_pcm16() -> None:
    with wave.open(io.BytesIO(wav_bytes(np.array([-2.0, 0.0, 2.0], dtype=np.float32), SAMPLE_RATE)), "rb") as reader:
        frames = np.frombuffer(reader.readframes(3), dtype="<i2")
    assert frames.tolist() == [-32_767, 0, 32_767]


def test_model_config_is_pinned_text_extract_and_routed_by_default_bundle() -> None:
    config = load_model_configs(MODELS)[MODEL_ID]

    assert config.hf_id == MODEL_ID
    assert config.hf_revision == "f3ff3571791e39611d31c381e3a41a3af07b4987"
    assert config.inputs.text is True
    assert config.inputs.audio is False
    assert config.tasks.extract is not None
    assert config.tasks.encode is None
    assert config.tasks.score is None
    profile = config.resolve_profile("default")
    assert profile.adapter_path == "sie_server.adapters.kokoro.adapter:KokoroAdapter"
    adapter_class = resolve_adapter_class(config, MODELS)
    assert adapter_class is KokoroAdapter
    reject_unknown_loadtime_options(adapter_class, profile.loadtime, model_name=MODEL_ID)
    assert MODEL_ID in match_bundle_models(BUNDLES / "default.yaml", MODELS)
