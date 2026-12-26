"""The audio input stage the speech adapters share: payloads, waveform, pause windows and length chunks."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sie_server.core.prepared import AudioPayload
from sie_server.core.preprocessor.audio import PauseWindows, audio_payloads, float_waveform, length_chunks
from sie_server.types.inputs import AudioInput, InvalidInputError, Item

_ADAPTERS = Path(__file__).resolve().parents[2] / "src" / "sie_server" / "adapters"
_SPEECH_ADAPTERS = ("granite_speech/adapter.py", "parakeet/adapter.py", "whisper/adapter.py")
_SHARED = {"_audio_payloads", "_waveform", "_pause_windows", "_length_chunks"}
SAMPLE_RATE = 16_000
FRAME = SAMPLE_RATE // 10


def _payload(samples: list[int]) -> AudioPayload:
    pcm = np.asarray(samples, dtype="<i2").tobytes()
    return AudioPayload(
        pcm_s16le=pcm,
        sample_rate=SAMPLE_RATE,
        sample_count=len(samples),
        duration_ms=len(samples) * 1_000 // SAMPLE_RATE,
        source_sample_rate=SAMPLE_RATE,
        source_sample_count=len(samples),
        source_channels=1,
        container="wav",
    )


@pytest.mark.parametrize("path", _SPEECH_ADAPTERS)
def test_speech_adapters_keep_no_copy_of_the_audio_input_stage(path: str) -> None:
    tree = ast.parse((_ADAPTERS / path).read_text(encoding="utf-8"))
    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert not defined & _SHARED


def test_audio_payloads_return_one_payload_per_item() -> None:
    payload = _payload([0, 1])

    assert audio_payloads([Item()], [SimpleNamespace(payload=payload)], adapter="Speech") == [payload]


@pytest.mark.parametrize("prepared", [None, []])
def test_audio_payloads_need_one_prepared_item_per_item(prepared: list | None) -> None:
    with pytest.raises(ValueError, match="Speech requires one Rust-prepared audio payload per item"):
        audio_payloads([Item()], prepared, adapter="Speech")


def test_audio_payloads_reject_a_non_audio_item() -> None:
    item = Item(audio=AudioInput(data=b"wav"))
    with pytest.raises(TypeError, match="Speech received a non-audio prepared item"):
        audio_payloads([item], [SimpleNamespace(payload=b"")], adapter="Speech")


def test_audio_payloads_report_an_item_without_audio_as_invalid_input() -> None:
    prepared = [SimpleNamespace(payload=_payload([0, 1])), SimpleNamespace(payload=b"")]
    with pytest.raises(InvalidInputError, match="must include audio"):
        audio_payloads([Item(audio=AudioInput(data=b"wav")), Item(text="hello")], prepared, adapter="Speech")


def test_float_waveform_scales_int16_to_the_unit_range() -> None:
    assert float_waveform(_payload([-32_768, 0, 16_384])).tolist() == [-1.0, 0.0, 0.5]


def test_length_chunks_keep_rows_times_longest_within_the_budget() -> None:
    assert length_chunks([], 10) == []
    assert length_chunks([5, 20, 5], 15) == [[1], [0, 2]]


def test_pause_windows_keep_a_recording_within_one_piece_whole() -> None:
    windows = PauseWindows(piece_max_s=2.0, cut_search_s=1.0)

    assert windows.split(np.ones(2 * SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE) == [(0, 2 * SAMPLE_RATE)]


def test_pause_windows_cut_in_the_quietest_frame_of_the_search() -> None:
    windows = PauseWindows(piece_max_s=2.0, cut_search_s=1.0)
    audio = np.ones(3 * SAMPLE_RATE, dtype=np.float32)
    audio[13 * FRAME : 14 * FRAME] = 0.0
    cut = 13 * FRAME + FRAME // 2

    assert windows.split(audio, SAMPLE_RATE) == [(0, cut), (cut, 3 * SAMPLE_RATE)]
