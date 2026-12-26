"""Canonical audio preprocessing for direct, non-sidecar execution.

``AudioPreprocessor`` decodes and resamples. The functions below are the rest of
the input stage the speech adapters share: reading the prepared payloads, the
float waveform, pause windows for long recordings and length-bounded batches.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from sie_server.core.prepared import AudioPayload, PreparedBatch, PreparedItem
from sie_server.types.inputs import InvalidInputError, media_bytes

if TYPE_CHECKING:
    from sie_server.config.model import ModelConfig
    from sie_server.types.inputs import Item

_ERR_NO_AUDIO = "audio extract items must include audio"


class _AudioPrepModule(Protocol):
    def decode_audio(self, data: bytes, format: str | None = None) -> dict[str, Any]:
        raise NotImplementedError


class AudioPreprocessor:
    """Decode and resample audio through the shared Rust extension."""

    def __init__(self, *, runs_alone_above_samples: int | None = None) -> None:
        """Initialize the preprocessor.

        Args:
            runs_alone_above_samples: Prepared items with more samples than
                this are flagged ``runs_alone``, so the batcher serves each on
                its own. ``None`` flags nothing.
        """
        self._runs_alone_above_samples = runs_alone_above_samples

    @property
    def modality(self) -> str:
        return "audio"

    def prepare(
        self,
        items: list[Item],
        *,
        config: ModelConfig,
        is_query: bool = False,
        instruction: str | None = None,
        task: str | None = None,
    ) -> PreparedBatch[AudioPayload]:
        try:
            audio_prep = cast("_AudioPrepModule", importlib.import_module("sie_audio_prep"))
        except ModuleNotFoundError as exc:
            if exc.name != "sie_audio_prep":
                raise
            msg = "Audio preprocessing requires a SIE image or workspace build containing sie-audio-prep"
            raise RuntimeError(msg) from exc
        prepared_items: list[PreparedItem[AudioPayload]] = []
        total_cost = 0
        threshold = self._runs_alone_above_samples

        for index, item in enumerate(items):
            if item.audio is None:
                raise InvalidInputError(_ERR_NO_AUDIO)
            audio = item.audio
            encoded = media_bytes(audio, kind="audio")
            declared_format = audio.get("format")
            if declared_format is not None and not isinstance(declared_format, str):
                msg = "audio.format must be a string or null"
                raise ValueError(msg)
            decoded = audio_prep.decode_audio(encoded, declared_format)
            declared_sample_rate = audio.get("sample_rate")
            if declared_sample_rate is not None:
                if (
                    not isinstance(declared_sample_rate, int)
                    or isinstance(declared_sample_rate, bool)
                    or declared_sample_rate <= 0
                ):
                    msg = "audio.sample_rate must be a positive integer or null"
                    raise ValueError(msg)
                if declared_sample_rate != decoded["source_sample_rate"]:
                    msg = (
                        f"declared audio sample_rate {declared_sample_rate} does not match "
                        f"decoded {decoded['source_sample_rate']} Hz"
                    )
                    raise ValueError(msg)

            payload = AudioPayload(
                pcm_s16le=decoded["pcm_s16le"],
                sample_rate=decoded["sample_rate"],
                sample_count=decoded["sample_count"],
                duration_ms=decoded["duration_ms"],
                source_sample_rate=decoded["source_sample_rate"],
                source_sample_count=decoded["source_sample_count"],
                source_channels=decoded["source_channels"],
                container=decoded["container"],
            )
            prepared_items.append(
                PreparedItem(
                    payload=payload,
                    cost=payload.duration_cost_ms,
                    original_index=index,
                    runs_alone=threshold is not None and payload.sample_count > threshold,
                )
            )
            total_cost += payload.duration_cost_ms

        return PreparedBatch(items=prepared_items, total_cost=total_cost, modality="audio")

    def collate(
        self,
        prepared: list[PreparedItem[AudioPayload]],
        *,
        device: str,
    ) -> dict[str, Any]:
        return {"audio": [item.payload for item in prepared]}


def audio_payloads(items: list[Item], prepared_items: list[Any] | None, *, adapter: str) -> list[AudioPayload]:
    """Return the prepared audio payload of each item, or raise naming ``adapter``."""
    if prepared_items is None or len(prepared_items) != len(items):
        msg = f"{adapter} requires one Rust-prepared audio payload per item"
        raise ValueError(msg)
    payloads = []
    for item, prepared in zip(items, prepared_items, strict=True):
        payload = getattr(prepared, "payload", None)
        if not isinstance(payload, AudioPayload):
            if item.audio is None:
                raise InvalidInputError(_ERR_NO_AUDIO)
            msg = f"{adapter} received a non-audio prepared item"
            raise TypeError(msg)
        payloads.append(payload)
    return payloads


def float_waveform(payload: AudioPayload) -> np.ndarray:
    """The payload's int16 PCM as float32 in ``[-1, 1)``."""
    return np.frombuffer(payload.pcm_s16le, dtype="<i2").astype(np.float32) / 32_768.0


@dataclass(frozen=True)
class PauseWindows:
    """Cut a long recording into pieces of at most ``piece_max_s`` seconds, each at a pause.

    While more than ``piece_max_s`` remains, the next piece ends in the middle of
    the quietest ``cut_frame_s`` frame (by RMS, the first on ties) among the frames
    in the last ``cut_search_s`` before the ``piece_max_s`` mark. A recording of at
    most ``piece_max_s`` is one piece.
    """

    piece_max_s: float
    cut_search_s: float
    cut_frame_s: float = 0.1

    def split(self, waveform: np.ndarray, sample_rate: int) -> list[tuple[int, int]]:
        """Contiguous, non-overlapping ``(start, end)`` sample spans covering ``waveform``."""
        total = waveform.shape[0]
        piece = round(self.piece_max_s * sample_rate)
        if total <= piece:
            return [(0, total)]
        hop = round(self.cut_frame_s * sample_rate)
        search = round(self.cut_search_s * sample_rate)
        frames = total // hop
        # RMS is taken at int16 scale, which is exact for a waveform of int16 / 32768.
        # There the 1e-9 floor is far below one int16 step squared; on the [-1, 1)
        # scale it is about one step squared and rounds near-equal quiet frames
        # into ties.
        scaled = waveform[: frames * hop].reshape(frames, hop) * np.float32(32_768.0)
        rms = np.sqrt(np.mean(np.square(scaled), axis=1) + 1e-9)
        windows: list[tuple[int, int]] = []
        start = 0
        while total - start > piece:
            low = (start + piece - search) // hop
            high = (start + piece) // hop
            cut = (low + int(np.argmin(rms[low:high]))) * hop + hop // 2
            windows.append((start, cut))
            start = cut
        windows.append((start, total))
        return windows


def length_chunks(lengths: Sequence[int], max_padded: int) -> list[list[int]]:
    """Group indices, longest first, so ``rows * longest row`` stays within ``max_padded``.

    A row longer than the budget is decoded on its own.
    """
    chunks: list[list[int]] = []
    current: list[int] = []
    for index in sorted(range(len(lengths)), key=lambda position: lengths[position], reverse=True):
        if current and (len(current) + 1) * lengths[current[0]] > max_padded:
            chunks.append(current)
            current = []
        current.append(index)
    if current:
        chunks.append(current)
    return chunks
