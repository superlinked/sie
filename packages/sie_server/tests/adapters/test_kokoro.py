from __future__ import annotations

import base64
import importlib
import importlib.abc
import io
import json
import logging
import re
import sys
import time
import wave
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
import spacy
import torch
from misaki import en as misaki_en
from sie_sdk.bundle_utils import match_bundle_models
from sie_server.adapters._cuda_graphs import RECORDING_LOCK
from sie_server.adapters.kokoro import adapter as kokoro_adapter
from sie_server.adapters.kokoro import pipeline as kokoro_pipeline
from sie_server.adapters.kokoro.adapter import SAMPLE_RATE, KokoroAdapter, wav_bytes
from sie_server.adapters.kokoro.g2p_fallback import arpabet_to_misaki
from sie_server.core.loader import load_model_configs, reject_unknown_loadtime_options, resolve_adapter_class
from sie_server.core.model_loader import _run_load_with_markers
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

    def __init__(self, config: Path, model: Path) -> None:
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


class _FakeLetterToSound:
    """Reads a chunk as "K AE1 T" (``kˈæt``) once per three letters."""

    instances: ClassVar[list[_FakeLetterToSound]] = []

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        _FakeLetterToSound.instances.append(self)

    def arpabet(self, chunks: list[str]) -> list[tuple[str, ...]]:
        return [("K", "AE1", "T") * max(1, len(chunk) // 3) for chunk in chunks]


class _FakeEnglishPipeline:
    instances: ClassVar[list[_FakeEnglishPipeline]] = []

    def __init__(self, model: Any, *, british: bool, letter_to_sound: Any) -> None:
        self.lang_code = "b" if british else "a"
        self.model = model
        self.letter_to_sound = letter_to_sound
        self.calls: list[tuple[str, str, float]] = []
        _FakeEnglishPipeline.instances.append(self)

    def __call__(self, text: str, voice: str, speed: float = 1.0) -> Any:
        # One chunk per sentence; the "phonemes" are the sentence's characters,
        # so spaces and punctuation are outside the vocabulary. A digit run of
        # more than 300 characters fails like misaki's number reader, through the
        # real pipeline's error handling; "<device error>" fails like the device.
        self.calls.append((text, voice, speed))
        if re.search(r"\d{301}", text):
            with kokoro_pipeline._reading_text():
                raise OverflowError("abs(...) must be less than 10**303")
        if "<device error>" in text:
            raise RuntimeError("CUDA error: device-side assert triggered")
        for sentence in (part.strip() for part in text.split(".")):
            if not sentence:
                continue
            phonemes = sentence.lower()
            samples = round(len(phonemes) * SAMPLES_PER_PHONEME / speed)
            yield SimpleNamespace(phonemes=phonemes, audio=torch.full((samples,), 0.5))


@pytest.fixture
def kokoro_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # No installed letter-to-sound snapshot unless a test installs a fake one.
    monkeypatch.setitem(sys.modules, "mini_bart_g2p_snapshot", None)
    monkeypatch.setattr(kokoro_adapter, "KModel", _FakeKModel)
    monkeypatch.setattr(kokoro_adapter, "EnglishPipeline", _FakeEnglishPipeline)
    monkeypatch.setattr(kokoro_adapter, "LetterToSound", _FakeLetterToSound)
    _FakeKModel.instances.clear()
    _FakeEnglishPipeline.instances.clear()
    _FakeLetterToSound.instances.clear()
    return kokoro_adapter


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    directory = tmp_path / "kokoro"
    (directory / "voices").mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps({"vocab": VOCAB}))
    (directory / "kokoro-v1_0.pth").write_bytes(b"")
    for voice in ("af_heart", "bf_emma"):
        (directory / "voices" / f"{voice}.pt").write_bytes(b"")
    # A local directory stands in for the letter-to-sound snapshot.
    (tmp_path / "g2p").mkdir()
    return directory


def _loaded(checkpoint: Path, **kwargs: Any) -> KokoroAdapter:
    adapter = KokoroAdapter(checkpoint, g2p_model=str(checkpoint.parent / "g2p"), **kwargs)
    adapter.load("cpu")
    return adapter


def _pipeline(lang: str) -> _FakeEnglishPipeline:
    return next(pipeline for pipeline in _FakeEnglishPipeline.instances if pipeline.lang_code == lang)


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
    assert model.config == checkpoint / "config.json"
    assert model.model == checkpoint / "kokoro-v1_0.pth"
    assert model.device == "cpu"
    assert sorted(pipeline.lang_code for pipeline in _FakeEnglishPipeline.instances) == ["a", "b"]
    assert all(pipeline.model is model for pipeline in _FakeEnglishPipeline.instances)
    # Both pipelines share one letter-to-sound model.
    (letter_to_sound,) = _FakeLetterToSound.instances
    assert letter_to_sound.directory == checkpoint.parent / "g2p"
    assert all(pipeline.letter_to_sound is letter_to_sound for pipeline in _FakeEnglishPipeline.instances)

    adapter.unload()
    with pytest.raises(RuntimeError, match="Model not loaded"):
        adapter.extract([Item(text="Hello.")])


def test_load_resolves_both_pinned_checkpoints_once(
    kokoro_module: ModuleType, checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str | None, tuple[str, ...]]] = []

    def resolve(name: str, *, revision: str | None, allow_patterns: Any) -> Path:
        calls.append((str(name), revision, tuple(allow_patterns)))
        return checkpoint if name == MODEL_ID else checkpoint.parent / "g2p"

    monkeypatch.setattr(kokoro_module, "resolve_checkpoint", resolve)
    adapter = KokoroAdapter(MODEL_ID, revision="f3ff3571791e39611d31c381e3a41a3af07b4987")
    adapter.load("cpu")
    adapter.extract([Item(text="Hello.")])

    assert [(name, revision) for name, revision, _ in calls] == [
        (MODEL_ID, "f3ff3571791e39611d31c381e3a41a3af07b4987"),
        ("cisco-ai/mini-bart-g2p", "0fbbf8c590f9db920939a2bc4befbaac26eebc4c"),
    ]
    assert "model.safetensors" in calls[1][2]
    assert not any(pattern.startswith("onnx") for pattern in calls[1][2])


G2P_MODEL = "cisco-ai/mini-bart-g2p"
G2P_REVISION = "0fbbf8c590f9db920939a2bc4befbaac26eebc4c"


def _install_snapshot(
    monkeypatch: pytest.MonkeyPatch, directory: Path, *, repo_id: str = G2P_MODEL, revision: str = G2P_REVISION
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    package = ModuleType("mini_bart_g2p_snapshot")
    package.REPO_ID = repo_id  # type: ignore[attr-defined]
    package.REVISION = revision  # type: ignore[attr-defined]
    package.SNAPSHOT_DIR = directory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mini_bart_g2p_snapshot", package)
    return directory


def _recording_resolver(checkpoint: Path, calls: list[str]) -> Any:
    def resolve(name: str, *, revision: str | None, allow_patterns: Any) -> Path:
        calls.append(str(name))
        return checkpoint if name == MODEL_ID else checkpoint.parent / "g2p-from-hub"

    return resolve


def test_load_reads_the_installed_snapshot_without_resolving_the_g2p_model(
    kokoro_module: ModuleType, checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _install_snapshot(monkeypatch, checkpoint.parent / "installed")
    calls: list[str] = []
    monkeypatch.setattr(kokoro_module, "resolve_checkpoint", _recording_resolver(checkpoint, calls))

    KokoroAdapter(MODEL_ID).load("cpu")

    assert calls == [MODEL_ID]
    (letter_to_sound,) = _FakeLetterToSound.instances
    assert letter_to_sound.directory == snapshot


@pytest.mark.parametrize(
    ("repo_id", "revision"),
    [("someone/other-g2p", G2P_REVISION), (G2P_MODEL, "1111111111111111111111111111111111111111")],
)
def test_load_ignores_an_installed_snapshot_of_another_model_or_revision(
    kokoro_module: ModuleType, checkpoint: Path, monkeypatch: pytest.MonkeyPatch, repo_id: str, revision: str
) -> None:
    _install_snapshot(monkeypatch, checkpoint.parent / "installed", repo_id=repo_id, revision=revision)
    calls: list[str] = []
    monkeypatch.setattr(kokoro_module, "resolve_checkpoint", _recording_resolver(checkpoint, calls))

    KokoroAdapter(MODEL_ID).load("cpu")

    assert calls == [MODEL_ID, G2P_MODEL]
    (letter_to_sound,) = _FakeLetterToSound.instances
    assert letter_to_sound.directory == checkpoint.parent / "g2p-from-hub"


def test_load_ignores_the_installed_snapshot_for_a_configured_revision(
    kokoro_module: ModuleType, checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_snapshot(monkeypatch, checkpoint.parent / "installed")
    calls: list[str] = []
    monkeypatch.setattr(kokoro_module, "resolve_checkpoint", _recording_resolver(checkpoint, calls))

    KokoroAdapter(MODEL_ID, g2p_revision="main").load("cpu")

    assert calls == [MODEL_ID, G2P_MODEL]
    assert _FakeLetterToSound.instances[0].directory == checkpoint.parent / "g2p-from-hub"


def test_a_local_g2p_directory_wins_over_the_installed_snapshot(
    kokoro_module: ModuleType, checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_snapshot(monkeypatch, checkpoint.parent / "installed")

    _loaded(checkpoint)

    (letter_to_sound,) = _FakeLetterToSound.instances
    assert letter_to_sound.directory == checkpoint.parent / "g2p"


def test_load_resolves_the_g2p_model_when_no_snapshot_is_installed(
    kokoro_module: ModuleType, checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fixture makes ``import mini_bart_g2p_snapshot`` fail.
    calls: list[str] = []
    monkeypatch.setattr(kokoro_module, "resolve_checkpoint", _recording_resolver(checkpoint, calls))

    KokoroAdapter(MODEL_ID).load("cpu")

    assert calls == [MODEL_ID, G2P_MODEL]
    assert _FakeLetterToSound.instances[0].directory == checkpoint.parent / "g2p-from-hub"


def test_load_ignores_an_installed_snapshot_without_its_directory(
    kokoro_module: ModuleType, checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_snapshot(monkeypatch, checkpoint.parent / "installed").rmdir()
    calls: list[str] = []
    monkeypatch.setattr(kokoro_module, "resolve_checkpoint", _recording_resolver(checkpoint, calls))

    KokoroAdapter(MODEL_ID).load("cpu")

    assert calls == [MODEL_ID, G2P_MODEL]


def test_load_names_the_extra_when_the_g2p_packages_are_missing(
    kokoro_module: ModuleType, checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(kokoro_module, "resolve_checkpoint", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setitem(sys.modules, "misaki.en", None)
    adapter = kokoro_module.KokoroAdapter(str(checkpoint))
    with pytest.raises(RuntimeError, match=re.escape("sie-server[kokoro]")):
        adapter.load("cpu")
    assert calls == []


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
    ("options", "lang"),
    [
        ({"voice": "bf_emma"}, "b"),
        ({"voice": "af_heart"}, "a"),
        ({}, "a"),
        ({"voice": "bf_emma", "lang": "a"}, "a"),
        ({"voice": "af_heart", "lang": "b"}, "b"),
    ],
)
def test_language_follows_the_voice_unless_given(
    kokoro_module: ModuleType, checkpoint: Path, options: dict[str, Any], lang: str
) -> None:
    adapter = _loaded(checkpoint)

    adapter.extract([Item(text="Hello")], options=options)

    voice = options.get("voice", "af_heart")
    assert _pipeline(lang).calls == [("Hello", str(checkpoint / "voices" / f"{voice}.pt"), 1.0)]
    assert _pipeline("b" if lang == "a" else "a").calls == []


def test_voices_of_other_languages_default_to_american_english(kokoro_module: ModuleType, checkpoint: Path) -> None:
    (checkpoint / "voices" / "jf_alpha.pt").write_bytes(b"")
    adapter = _loaded(checkpoint)

    adapter.extract([Item(text="Hello")], options={"voice": "jf_alpha"})

    assert _pipeline("a").calls == [("Hello", str(checkpoint / "voices" / "jf_alpha.pt"), 1.0)]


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


def test_a_number_too_long_to_read_fails_alone(kokoro_module: ModuleType, checkpoint: Path) -> None:
    adapter = _loaded(checkpoint)

    output = adapter.extract([Item(text="Call " + "9" * 1_000 + " now"), Item(text="Short")])

    assert output.errors is not None
    refused, ok = output.errors
    assert refused is not None
    assert refused.code == "INVALID_INPUT"
    assert refused.message == "text has a number too long to read aloud; separate long runs of digits with spaces"
    assert ok is None
    assert output.data is not None
    assert output.data[0] == {}
    assert output.data[1]["format"] == "wav"
    assert output.input_token_counts == [0, 5 + 2]


@pytest.mark.parametrize("text", ["!?", "😀🎉", "...", "-- ! --"])
def test_text_with_nothing_to_speak_fails_alone(kokoro_module: ModuleType, checkpoint: Path, text: str) -> None:
    adapter = _loaded(checkpoint)

    output = adapter.extract([Item(text=text), Item(text="Short")])

    assert output.errors is not None
    refused, ok = output.errors
    assert refused is not None
    assert refused.code == "INVALID_INPUT"
    assert refused.message.startswith("text has nothing to speak")
    assert ok is None
    assert output.data is not None
    assert output.data[0] == {}
    assert output.data[1]["format"] == "wav"
    assert output.input_token_counts == [0, 5 + 2]


def test_text_partly_speakable_is_spoken(kokoro_module: ModuleType, checkpoint: Path) -> None:
    adapter = _loaded(checkpoint)

    output = adapter.extract([Item(text="Hi 😀!")])

    assert output.errors is None
    assert output.data is not None
    # "hi 😀!" is five characters; only the two letters are in the vocabulary.
    assert _decode_wav(output.data[0])[1].shape[0] == 5 * SAMPLES_PER_PHONEME
    assert output.input_token_counts == [2 + 2]


def test_a_failure_that_is_not_about_the_text_fails_the_call(kokoro_module: ModuleType, checkpoint: Path) -> None:
    adapter = _loaded(checkpoint)

    with pytest.raises(RuntimeError, match="device-side assert"):
        adapter.extract([Item(text="Short"), Item(text="<device error>")])


def test_load_warms_up_with_the_default_voice_and_language(kokoro_module: ModuleType, checkpoint: Path) -> None:
    adapter = KokoroAdapter(checkpoint, g2p_model=str(checkpoint.parent / "g2p"))

    _run_load_with_markers(MODEL_ID, "cpu", adapter)

    ((text, voice, speed),) = _pipeline("a").calls
    assert text.strip()
    assert voice == str(checkpoint / "voices" / "af_heart.pt")
    assert speed == 1.0
    assert _pipeline("b").calls == []


def test_a_failed_warmup_is_logged_and_the_model_still_loads(
    kokoro_module: ModuleType, checkpoint: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(self: _FakeEnglishPipeline, text: str, voice: str, speed: float = 1.0) -> Any:
        raise RuntimeError("synthesis broke")

    monkeypatch.setattr(_FakeEnglishPipeline, "__call__", fail)
    adapter = KokoroAdapter(checkpoint, g2p_model=str(checkpoint.parent / "g2p"))

    with caplog.at_level(logging.WARNING, logger=kokoro_adapter.__name__):
        _run_load_with_markers(MODEL_ID, "cpu", adapter)

    assert "Kokoro warm-up failed" in caplog.text
    assert "synthesis broke" in caplog.text
    monkeypatch.undo()
    output = adapter.extract([Item(text="Hello.")])
    assert output.errors is None


def test_warmup_before_load_does_nothing(kokoro_module: ModuleType, checkpoint: Path) -> None:
    KokoroAdapter(checkpoint).warmup()
    assert _FakeEnglishPipeline.instances == []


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
    assert profile.loadtime == {
        "g2p_model": "cisco-ai/mini-bart-g2p",
        "g2p_revision": "0fbbf8c590f9db920939a2bc4befbaac26eebc4c",
    }
    assert MODEL_ID in match_bundle_models(BUNDLES / "default.yaml", MODELS)


_ESPEAK_MODULES = ("misaki.espeak", "phonemizer", "espeakng_loader")


class _BlockEspeak(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        if fullname in _ESPEAK_MODULES or fullname.startswith(tuple(f"{name}." for name in _ESPEAK_MODULES)):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)


class _LexiconlessG2P:
    """Stands in for ``misaki.en.G2P``: every word goes to the fallback."""

    def __init__(self, trf: bool, british: bool, fallback: Any, unk: str) -> None:
        assert trf is False
        assert unk == ""
        self.fallback = fallback
        self.lexicon = SimpleNamespace(get_NNP=lambda word: (None, None))

    def __call__(self, text: str) -> tuple[str, list[Any]]:
        tokens = []
        for word in text.split():
            token = SimpleNamespace(text=word, whitespace=" ", phonemes=None)
            token.phonemes, _ = self.fallback(token)
            tokens.append(token)
        return "", tokens


def _tiny_checkpoint(directory: Path) -> Path:
    """A Kokoro-shaped checkpoint with random weights and a small encoder."""
    phonemes = sorted(set("".join(arpabet_to_misaki([p], british=b) for p in _ARPABET for b in (False, True))))
    vocab = {p: index for index, p in enumerate(phonemes, start=1)}
    config = {
        "vocab": vocab,
        "n_token": len(vocab) + 1,
        "hidden_dim": 512,
        "style_dim": 128,
        "n_layer": 1,
        "max_dur": 8,
        "dropout": 0.2,
        "text_encoder_kernel_size": 5,
        "n_mels": 80,
        "plbert": {
            "hidden_size": 32,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "max_position_embeddings": 128,
            "num_hidden_layers": 1,
            "embedding_size": 16,
        },
        "istftnet": {
            "upsample_kernel_sizes": [20, 12],
            "upsample_rates": [10, 6],
            "gen_istft_hop_size": 5,
            "gen_istft_n_fft": 20,
            "resblock_dilation_sizes": [[1, 3, 5]],
            "resblock_kernel_sizes": [3],
            "upsample_initial_channel": 512,
        },
    }
    (directory / "config.json").write_text(json.dumps(config))
    torch.save(_random_state(config), directory / "kokoro-v1_0.pth")
    (directory / "voices").mkdir()
    torch.save(torch.randn(128, 1, 256), directory / "voices" / "af_heart.pt")
    return directory


def _random_state(config: dict[str, Any]) -> dict[str, dict[str, torch.Tensor]]:
    """One randomly initialised state dict per Kokoro component."""
    model_module = importlib.import_module("sie_server.adapters.kokoro.model")

    class _Unloaded(model_module.KModel):
        def _load_checkpoint(self, model: str | Path) -> None:
            pass

    built = _Unloaded(config, "unused")
    return {key: getattr(built, key).state_dict() for key in model_module._COMPONENTS}


_ARPABET = ("AA1", "AE1", "AH0", "AH1", "AO1", "AW1", "AY1", "EH1", "ER0", "ER1", "EY1", "IH1", "IY0", "IY1", "OW1",
            "OY1", "UH1", "UW1", "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S",
            "SH", "T", "TH", "V", "W", "Y", "Z", "ZH", "AA2")  # fmt: skip


def test_adapter_loads_and_speaks_without_the_espeak_packages(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Import the adapter afresh with the espeak-based modules unimportable and a
    # misaki whose English G2P has no lexicon, so every word uses the fallback.
    for name in [name for name in sys.modules if name.startswith(("sie_server.adapters.kokoro", *_ESPEAK_MODULES))]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_BlockEspeak(), *sys.meta_path])
    misaki = ModuleType("misaki")
    english = ModuleType("misaki.en")
    english.G2P = _LexiconlessG2P  # ty: ignore[unresolved-attribute]
    english.subtokenize = lambda text: re.findall(r"\w+|[^\w\s]", text)  # ty: ignore[unresolved-attribute]
    misaki.en = english  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "misaki", misaki)
    monkeypatch.setitem(sys.modules, "misaki.en", english)
    for name in _ESPEAK_MODULES:
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)

    module = importlib.import_module("sie_server.adapters.kokoro.adapter")
    monkeypatch.setattr(module, "LetterToSound", _FakeLetterToSound)
    (tmp_path / "g2p").mkdir()
    (tmp_path / "kokoro").mkdir()
    adapter = module.KokoroAdapter(_tiny_checkpoint(tmp_path / "kokoro"), g2p_model=str(tmp_path / "g2p"))
    adapter.load("cpu")
    torch.manual_seed(0)
    output = adapter.extract([Item(text="Zorvexa quibbleberry")])

    assert output.errors is None
    assert output.data is not None
    assert output.data[0]["duration_ms"] > 0
    # Both invented words were spelled: more than the two boundary ids were read.
    assert output.input_token_counts is not None
    assert output.input_token_counts[0] > 10
    assert not any(name in sys.modules for name in _ESPEAK_MODULES)


def _tiny_model_files(tmp_path: Path) -> tuple[ModuleType, dict[str, Any], dict[str, dict[str, torch.Tensor]], Path]:
    directory = _tiny_checkpoint(tmp_path)
    config = json.loads((directory / "config.json").read_text())
    return importlib.import_module("sie_server.adapters.kokoro.model"), config, _random_state(config), directory


def test_model_loads_a_prefixed_checkpoint_without_instance_norm_parameters(tmp_path: Path) -> None:
    # The released checkpoint has DataParallel names and no instance-norm affine parameters.
    module, config, state, directory = _tiny_model_files(tmp_path)
    released = {
        key: {
            f"module.{name}": value for name, value in component.items() if not name.endswith(module._UNSAVED_SUFFIXES)
        }
        for key, component in state.items()
    }
    assert any(len(released[key]) < len(state[key]) for key in state)
    torch.save(released, directory / "released.pth")

    model = module.KModel(config, directory / "released.pth")

    assert torch.equal(model.bert_encoder.weight, state["bert_encoder"]["weight"])


def test_model_rejects_a_checkpoint_without_a_component(tmp_path: Path) -> None:
    module, config, state, directory = _tiny_model_files(tmp_path)
    del state["decoder"]
    torch.save(state, directory / "partial.pth")

    with pytest.raises(ValueError, match=r"missing components \['decoder'\]"):
        module.KModel(config, directory / "partial.pth")


def test_model_rejects_a_component_with_missing_or_unknown_parameters(tmp_path: Path) -> None:
    module, config, state, directory = _tiny_model_files(tmp_path)
    missing = {**state, "bert_encoder": {"module.bias": state["bert_encoder"]["bias"]}}
    torch.save(missing, directory / "missing.pth")
    with pytest.raises(ValueError, match="bert_encoder"):
        module.KModel(config, directory / "missing.pth")

    unknown = {**state, "bert_encoder": {**state["bert_encoder"], "extra": torch.zeros(1)}}
    torch.save(unknown, directory / "unknown.pth")
    with pytest.raises(ValueError, match="bert_encoder"):
        module.KModel(config, directory / "unknown.pth")


def _token(phonemes: str, *, space: bool = True) -> SimpleNamespace:
    return SimpleNamespace(text=phonemes, phonemes=phonemes, whitespace=" " if space else "")


def test_chunks_count_the_space_after_a_punctuation_split() -> None:
    pipeline = importlib.import_module("sie_server.adapters.kokoro.pipeline")
    # A period, 85 five-phoneme words and a last one-phoneme word: the split after the
    # period keeps 84 words, and the space before the 85th has to be counted.
    tokens = [_token("."), *[_token("abcde") for _ in range(85)], _token("f", space=False)]

    chunks = [phonemes for _, phonemes in pipeline._chunks(tokens)]

    assert all(len(phonemes) <= pipeline.MAX_PHONEMES for phonemes in chunks)
    assert "".join(chunks).replace(" ", "") == "." + "abcde" * 85 + "f"


def test_a_token_longer_than_one_pass_is_read_in_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = importlib.import_module("sie_server.adapters.kokoro.pipeline")
    long_phonemes = "a" * (2 * pipeline.MAX_PHONEMES + 7)
    speaker = pipeline.EnglishPipeline.__new__(pipeline.EnglishPipeline)
    read: list[str] = []
    speaker.model = lambda ps, ref, speed: read.append(ps) or torch.zeros(1)
    speaker.model.device = "cpu"  # ty: ignore[unresolved-attribute]
    speaker.g2p = lambda text: ("", [_token(long_phonemes, space=False)])
    speaker.fallback = SimpleNamespace(prefetch=lambda texts: None)
    speaker.subtokenize = misaki_en.subtokenize
    speaker._voices = {"voice": torch.zeros(pipeline.MAX_PHONEMES, 1, 4)}

    results = list(speaker("text", "voice"))

    assert [len(ps) for ps in read] == [pipeline.MAX_PHONEMES, pipeline.MAX_PHONEMES, 7]
    assert "".join(result.phonemes for result in results) == long_phonemes


def test_paragraphs_are_prefetched_in_groups_the_parse_cache_can_hold() -> None:
    pipeline = importlib.import_module("sie_server.adapters.kokoro.pipeline")
    speaker = pipeline.EnglishPipeline.__new__(pipeline.EnglishPipeline)
    events: list[tuple[str, int]] = []
    speaker.model = lambda ps, ref, speed: torch.zeros(1)
    speaker.model.device = "cpu"  # ty: ignore[unresolved-attribute]
    speaker.g2p = lambda text: (events.append(("g2p", 1)) or "", [_token("a")])
    speaker.fallback = SimpleNamespace(prefetch=lambda texts: events.append(("prefetch", len(texts))))
    speaker.subtokenize = misaki_en.subtokenize
    speaker._voices = {"voice": torch.zeros(pipeline.MAX_PHONEMES, 1, 4)}
    count = pipeline.PARSE_CACHE_SIZE + 1

    list(speaker("\n".join(f"line {index}" for index in range(count)), "voice"))

    # The first group is prefetched and spoken before the second group is prefetched.
    assert events[0] == ("prefetch", pipeline.PARSE_CACHE_SIZE)
    assert events[pipeline.PARSE_CACHE_SIZE + 1] == ("prefetch", 1)
    assert sum(1 for kind, _ in events if kind == "g2p") == count


def test_synthesis_holds_graph_recordings_off_and_phonemizing_does_not() -> None:
    pipeline = importlib.import_module("sie_server.adapters.kokoro.pipeline")
    speaker = pipeline.EnglishPipeline.__new__(pipeline.EnglishPipeline)
    held: list[tuple[str, bool]] = []
    speaker.model = lambda ps, ref, speed: (held.append(("model", RECORDING_LOCK.locked())), torch.zeros(1))[1]
    speaker.model.device = "cpu"  # ty: ignore[unresolved-attribute]
    speaker.g2p = lambda text: (held.append(("g2p", RECORDING_LOCK.locked())) or "", [_token("a")])
    speaker.fallback = SimpleNamespace(prefetch=lambda texts: None)
    speaker.subtokenize = misaki_en.subtokenize
    speaker._voices = {"voice": torch.zeros(pipeline.MAX_PHONEMES, 1, 4)}

    for _ in speaker("one\ntwo", "voice"):
        held.append(("caller", RECORDING_LOCK.locked()))

    assert held == [("g2p", False), ("model", True), ("caller", False)] * 2


def _speaker_failing_with(error: BaseException, *, in_prefetch: bool = False) -> Any:
    pipeline = importlib.import_module("sie_server.adapters.kokoro.pipeline")
    speaker = pipeline.EnglishPipeline.__new__(pipeline.EnglishPipeline)
    speaker.model = lambda ps, ref, speed: torch.zeros(1)
    speaker.model.device = "cpu"  # ty: ignore[unresolved-attribute]

    def fail(*_: Any) -> Any:
        raise error

    speaker.g2p = lambda text: ("", [_token("a")]) if in_prefetch else fail()
    speaker.fallback = SimpleNamespace(prefetch=fail if in_prefetch else lambda texts: None)
    speaker.subtokenize = misaki_en.subtokenize
    speaker._voices = {"voice": torch.zeros(pipeline.MAX_PHONEMES, 1, 4)}
    return speaker


@pytest.mark.parametrize("in_prefetch", [False, True])
@pytest.mark.parametrize(
    ("error", "message"),
    [
        (OverflowError("abs(1" + "0" * 400 + ") must be less than ..."), "a number too long to read aloud"),
        (
            ValueError("Exceeds the limit (4300 digits) for integer string conversion: value has 5000 digits"),
            "a number too long to read aloud",
        ),
        (ValueError("could not convert string to float"), "converted to phonemes"),
        (ArithmeticError("decimal.InvalidOperation"), "converted to phonemes"),
    ],
)
def test_the_g2p_failing_on_the_text_is_an_unreadable_text_error(
    error: BaseException, message: str, in_prefetch: bool
) -> None:
    pipeline = importlib.import_module("sie_server.adapters.kokoro.pipeline")
    speaker = _speaker_failing_with(error, in_prefetch=in_prefetch)

    with pytest.raises(pipeline.UnreadableTextError, match=message) as raised:
        list(speaker("text", "voice"))

    assert raised.value.__cause__ is error
    # The caller-facing message never repeats the text.
    assert "0" * 10 not in str(raised.value)


def test_a_number_past_the_int_digit_limit_reads_as_too_long() -> None:
    pipeline = importlib.import_module("sie_server.adapters.kokoro.pipeline")
    with pytest.raises(ValueError, match="integer string conversion") as parsed:
        int("9" * (sys.get_int_max_str_digits() + 1))
    speaker = _speaker_failing_with(parsed.value)

    with pytest.raises(pipeline.UnreadableTextError, match="a number too long to read aloud"):
        list(speaker("text", "voice"))


@pytest.mark.parametrize(
    "error",
    [RuntimeError("CUDA out of memory"), torch.OutOfMemoryError("out of memory"), MemoryError(), TypeError("bug")],
)
def test_other_g2p_failures_propagate_unchanged(error: BaseException) -> None:
    speaker = _speaker_failing_with(error)

    with pytest.raises(type(error)) as raised:
        list(speaker("text", "voice"))

    assert raised.value is error


_GOLDEN_TEXT = (
    "Zorvexa met Dr. Quibble at 5:30 on 2026-12-08; she paid $3.50 (20% off) via "
    'https://example.com/pay?id=7, and said: "don\'t wait!"\nA second paragraph, with km/h and ops-team.'
)
# "Zorvexa" is read by the fake letter-to-sound model.
_GOLDEN_PHONEMES = [
    "kˈætkˈæt mˈɛt dˈɑktəɹ kwˈɪbᵊl æt fˈIv θˈɜɹTi ˌɔn twˈɛnti twˈɛnti sˈɪks twˈɛlv ˈAt ʃi pˈAd θɹˈi pˈYnt fˈIv "  # noqa: RUF001
    "zˈɪɹO twˈɛnti pəɹsˈɛnt ˈɔf vˈIə ɪɡzˈæmpəl dˈɑt kˈɑm slˈæʃ pˈA  ˈɪd ˈikwᵊlz sˈɛvən ænd sˈɛd dˈOnt wˈAt",  # noqa: RUF001
    "ˈA sˈɛkənd pˈɛɹəɡɹˌæf wɪð kˌAˈɛm slˈæʃ ˈAʧ ænd ˌɑpstˈim",  # noqa: RUF001
]


class _SilentModel:
    device = "cpu"

    def __call__(self, ps: str, ref: torch.Tensor, speed: float) -> torch.Tensor:
        return torch.zeros(1)


def _misaki_pipeline(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The real pipeline and misaki G2P, with spaCy's blank English tokenizer in place of its tagger.

    The ``en_core_web_sm`` tagger is not installed in tests; without tags misaki
    groups punctuation like any other sub-token, which is the slowest case.
    """
    monkeypatch.setattr(spacy.util, "is_package", lambda name: True)
    monkeypatch.setattr(spacy, "load", lambda name, **kwargs: spacy.blank("en"))
    speaker = kokoro_pipeline.EnglishPipeline(
        _SilentModel(),  # ty: ignore[invalid-argument-type]
        british=False,
        letter_to_sound=_FakeLetterToSound(Path()),  # ty: ignore[invalid-argument-type]
    )
    speaker._voices = {"voice": torch.zeros(kokoro_pipeline.MAX_PHONEMES, 1, 4)}
    return speaker


def _phonemes(speaker: Any, text: str) -> list[str]:
    return [result.phonemes for result in speaker(text, "voice")]


@pytest.mark.parametrize(
    "text",
    [
        "Hello from Zorvexa, the speech model is warming up.",
        "Visit https://www.example.com/path/to/page.html?q=1&x=2 or support@example.com at 5:30.",
        "State-of-the-art, U.S.A., don't, rock'n'roll, 1,000,000.25 and 20% of $3.50.",
        "packages/sie_server/src/sie_server/adapters/kokoro/pipeline.py",
        "a" * 3_000,
    ],
    ids=["sentence", "url", "punctuation", "path", "letters"],
)
def test_text_without_a_long_run_is_left_unchanged(text: str) -> None:
    assert kokoro_pipeline.break_long_runs(text, misaki_en.subtokenize) == text
    run = "%" * kokoro_pipeline.MAX_RUN_PIECES
    assert kokoro_pipeline.break_long_runs(run, misaki_en.subtokenize) == run


def test_a_longer_run_is_split_between_sub_tokens() -> None:
    limit = kokoro_pipeline.MAX_RUN_PIECES

    assert kokoro_pipeline.break_long_runs("go " + "%" * 70 + " now", misaki_en.subtokenize) == (
        "go " + " ".join(["%" * limit, "%" * limit, "%" * 6]) + " now"
    )
    # Words and numbers are never cut: "path/" and "12" are sub-tokens of their own.
    assert kokoro_pipeline.break_long_runs("path/12/" * 12, misaki_en.subtokenize) == (
        "path/12/" * 8 + " " + "path/12/" * 4
    )


@pytest.mark.parametrize(
    ("text", "link_text", "feature"),
    [
        # The 32nd sub-token is "]" and the 33rd "(": the link is not cut before its "(".
        ("[" + "a1" * 15 + "](https://example.com)", "a1" * 15, None),
        ("[docs](https://host/" + "a/" * 40 + ")", "docs", None),
        ("%" * 20 + "[" + "a1" * 40 + "](/ab/)" + "%" * 40, "a1" * 40, "/ab"),
    ],
    ids=["link-at-limit", "long-target", "long-link-text"],
)
def test_a_split_keeps_misaki_links(text: str, link_text: str, feature: str | None) -> None:
    split = kokoro_pipeline.break_long_runs(text, misaki_en.subtokenize)

    assert split.replace(" ", "") == text
    _, tokens, features = misaki_en.G2P.preprocess(split)
    linked = [index for index, token in enumerate(tokens) if token.replace(" ", "") == link_text]
    assert len(linked) == 1
    assert features.get(linked[0]) == feature


@pytest.mark.parametrize(
    "text",
    [
        "Hello from Zorvexa, the speech model is warming up.",
        "Schedule the tomato harvest after the water tank is repaired.",
        "Meet at 5:30 at support@example.com, speed 60 km/h, ops-team.",
        "It costs $3.50, about 20% more; the temperature is 21°C (70°F).",
        "Visit https://www.example.com/path/to/page.html?q=1&x=2 for details.",
    ],
    ids=["warmup", "sentence", "times-units", "money-percent", "url"],
)
def test_normal_text_reads_as_misaki_reads_it_directly(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    speaker = _misaki_pipeline(monkeypatch)
    direct = [phonemes for _, phonemes in kokoro_pipeline._chunks(speaker.g2p(text)[1])]

    assert _phonemes(speaker, text) == direct


def test_normal_text_keeps_its_phonemes(monkeypatch: pytest.MonkeyPatch) -> None:
    speaker = _misaki_pipeline(monkeypatch)

    # Taken from the pipeline before long runs were split.
    assert _phonemes(speaker, _GOLDEN_TEXT) == _GOLDEN_PHONEMES


@pytest.mark.parametrize("unit", ["%", "a", "7", ".,;:!?%&#@+-", "a1"])
def test_a_long_run_without_spaces_is_phonemized_in_linear_time(monkeypatch: pytest.MonkeyPatch, unit: str) -> None:
    # misaki reads a run without spaces by merging every span of its sub-tokens
    # and looking each merge up: the cube of the run's length, so "%" * 3000 took
    # hours. Count the merges and their width; a merge wider than four times the
    # piece limit fails at once instead of hanging.
    speaker = _misaki_pipeline(monkeypatch)
    merge = misaki_en.merge_tokens
    merges = [0]
    widest_allowed = 128

    def counted(tokens: list[Any], *args: Any, **kwargs: Any) -> Any:
        if len(tokens) > widest_allowed:
            raise AssertionError(f"misaki merged {len(tokens)} sub-tokens at once")
        merges[0] += 1
        return merge(tokens, *args, **kwargs)

    monkeypatch.setattr(misaki_en, "merge_tokens", counted)

    def phonemize(length: int) -> tuple[int, float]:
        merges[0] = 0
        started = time.perf_counter()
        try:
            list(speaker((unit * length)[:length], "voice"))
        except kokoro_pipeline.UnreadableTextError:
            pass  # a run of 3000 digits is a number too long to read
        return merges[0], time.perf_counter() - started

    half, _ = phonemize(1_500)
    full, seconds = phonemize(3_000)

    # Both passes (collecting and real) together merge about 33 times per character.
    assert full <= 40 * 3_000
    assert full <= 2.2 * half + 100
    assert seconds < 30
