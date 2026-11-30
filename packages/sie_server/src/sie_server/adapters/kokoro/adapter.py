"""Kokoro-82M text-to-speech adapter implemented on the native extract primitive.

``hexgrad/Kokoro-82M`` turns text into 24 kHz mono speech. Each text item is
one utterance: the ``kokoro`` pipeline converts it to phonemes with ``misaki``
(spaCy tagging plus a lexicon, with espeak-ng for out-of-lexicon words), splits
the phonemes into chunks of at most 510, and synthesizes each chunk with
``KModel``. The adapter joins the chunks' audio and returns, per item::

    {"audio": <base64 PCM16 WAV>, "format": "wav", "sample_rate": 24000,
     "duration_ms": ..., "voice": ...}

``input_token_counts`` holds the phoneme ids the model read for each item,
summed over its chunks and including the two boundary ids ``KModel`` adds to
every chunk.

``KModel`` synthesizes one sequence per forward pass: its duration-to-frame
alignment is built for a single row. Items in a batch, and the chunks of an
item, therefore run one after another.

Runtime options are ``voice`` (default ``af_heart``), ``speed`` (0.5 to 2.0,
default 1.0) and ``lang``: ``a`` (American English, the default) or ``b``
(British English), also spelled ``en-us`` and ``en-gb``. Other Kokoro languages
need G2P packages that the bundle does not ship.

An item longer than ``max_chars_per_item`` characters (scaled down for speeds
below 1.0), or whose audio would exceed ``max_audio_ms``, fails on its own with
``INPUT_TOO_LONG``; the rest of the batch is synthesized. The defaults keep one
item under four minutes of audio, about 15 MB once base64-encoded.

Weights, config and voices come from one pinned snapshot; the adapter never
downloads anything after ``load()``.
"""

from __future__ import annotations

import base64
import io
import logging
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._checkpoint import resolve_checkpoint
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._types import ERR_NOT_LOADED
from sie_server.core.inference_output import EncodeOutput, ExtractItemError, ExtractOutput
from sie_server.types.inputs import InvalidInputError
from sie_server.types.responses import ErrorCode

if TYPE_CHECKING:
    from sie_server.types.inputs import Item

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24_000
DEFAULT_VOICE = "af_heart"
DEFAULT_LANG = "a"
DEFAULT_MAX_CHARS_PER_ITEM = 3_000
DEFAULT_MAX_AUDIO_MS = 240_000
MIN_SPEED = 0.5
MAX_SPEED = 2.0

_CHECKPOINT_FILES = ("config.json", "kokoro-v1_0.pth", "voices/*.pt")
_WEIGHTS_FILE = "kokoro-v1_0.pth"
_REPO_ID = "hexgrad/Kokoro-82M"
# Kokoro language codes this adapter serves, with the aliases ``kokoro`` accepts.
_LANGS = {"a": "a", "b": "b", "en-us": "a", "en-gb": "b"}
_RUNTIME_OPTIONS = frozenset({"voice", "speed", "lang"})
# ``KModel.forward`` wraps every chunk's phoneme ids in one start and one end id.
_BOUNDARY_IDS_PER_CHUNK = 2

_ERR_ENCODE_NOT_SUPPORTED = "KokoroAdapter does not support encode(). Use extract() instead."


class KokoroAdapter(BaseAdapter):
    """Text-to-speech for Kokoro-82M, one WAV per text item."""

    spec: ClassVar[AdapterSpec] = AdapterSpec(
        inputs=("text",),
        outputs=("json",),
        unload_fields=("_model", "_pipelines", "_voices"),
    )

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        revision: str | None = None,
        max_chars_per_item: int = DEFAULT_MAX_CHARS_PER_ITEM,
        max_audio_ms: int = DEFAULT_MAX_AUDIO_MS,
        **kwargs: Any,
    ) -> None:
        del kwargs
        if isinstance(max_chars_per_item, bool) or not isinstance(max_chars_per_item, int) or max_chars_per_item <= 0:
            msg = "max_chars_per_item must be a positive integer"
            raise ValueError(msg)
        if isinstance(max_audio_ms, bool) or not isinstance(max_audio_ms, int) or max_audio_ms <= 0:
            msg = "max_audio_ms must be a positive integer"
            raise ValueError(msg)
        self._model_name_or_path = str(model_name_or_path)
        self._revision = revision
        self._max_chars_per_item = max_chars_per_item
        self._max_audio_ms = max_audio_ms
        self._model: Any = None
        self._pipelines: dict[str, Any] | None = None
        self._voices: dict[str, Path] | None = None
        self._device: str | None = None

    def load(self, device: str) -> None:
        from kokoro import KModel, KPipeline  # ty: ignore[unresolved-import]

        directory = resolve_checkpoint(
            self._model_name_or_path, revision=self._revision, allow_patterns=_CHECKPOINT_FILES
        )
        voices = {path.stem: path for path in sorted((directory / "voices").glob("*.pt"))}
        if DEFAULT_VOICE not in voices:
            msg = f"Kokoro checkpoint {directory} has no voices/{DEFAULT_VOICE}.pt"
            raise FileNotFoundError(msg)
        logger.info(
            "Loading Kokoro model %s on device=%s with %d voices", self._model_name_or_path, device, len(voices)
        )
        model = KModel(
            repo_id=_REPO_ID,
            config=str(directory / "config.json"),
            model=str(directory / _WEIGHTS_FILE),
        )
        self._model = model.to(device).eval()
        self._device = device
        self._voices = voices
        # One G2P pipeline per language, sharing the model. Building one loads
        # spaCy, so both are built here rather than on a first request.
        self._pipelines = {code: KPipeline(lang_code=code, repo_id=_REPO_ID, model=self._model) for code in ("a", "b")}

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
        raise NotImplementedError(_ERR_ENCODE_NOT_SUPPORTED)

    def extract_item_costs(
        self,
        items: list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> list[int] | None:
        """Characters per item: synthesis time grows with the text's length."""
        _ = (labels, output_schema, instruction, options)
        return [len(item.text) if isinstance(item.text, str) else 0 for item in items]

    def extract(
        self,
        items: list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        prepared_items: list[Any] | None = None,
    ) -> ExtractOutput:
        _ = (instruction, prepared_items)
        self._check_loaded()
        if self._pipelines is None or self._voices is None:
            raise RuntimeError(ERR_NOT_LOADED)
        if labels:
            raise InvalidInputError("Kokoro text-to-speech does not accept labels")
        if output_schema is not None:
            raise InvalidInputError("Kokoro text-to-speech does not accept output_schema")
        voice, speed, lang = _parse_options(options, self._voices)
        pipeline = self._pipelines[lang]
        voice_path = str(self._voices[voice])
        max_chars = self._max_chars_per_item if speed >= 1.0 else int(self._max_chars_per_item * speed)
        max_samples = self._max_audio_ms * SAMPLE_RATE // 1_000

        data: list[dict[str, Any]] = []
        errors: list[ExtractItemError | None] = []
        token_counts: list[int] = []
        for item in items:
            text = item.text if isinstance(item.text, str) else ""
            if not text.strip():
                data.append({})
                errors.append(ExtractItemError(code=ErrorCode.INVALID_INPUT.value, message="item has no text"))
                token_counts.append(0)
                continue
            if len(text) > max_chars:
                data.append({})
                errors.append(
                    ExtractItemError(
                        code=ErrorCode.INPUT_TOO_LONG.value,
                        message=f"text has {len(text)} characters; the limit at speed {speed:g} is {max_chars}",
                    )
                )
                token_counts.append(0)
                continue
            audio, tokens = self._synthesize(pipeline, text, voice_path, speed, max_samples)
            if audio is None:
                data.append({})
                errors.append(
                    ExtractItemError(
                        code=ErrorCode.INPUT_TOO_LONG.value,
                        message=f"speech would be longer than {self._max_audio_ms} ms",
                    )
                )
                # A refused item counts nothing, like every other INPUT_TOO_LONG item.
                token_counts.append(0)
                continue
            data.append(
                {
                    "audio": base64.b64encode(wav_bytes(audio, SAMPLE_RATE)).decode("ascii"),
                    "format": "wav",
                    "sample_rate": SAMPLE_RATE,
                    "duration_ms": audio.shape[0] * 1_000 // SAMPLE_RATE,
                    "voice": voice,
                }
            )
            errors.append(None)
            token_counts.append(tokens)

        return ExtractOutput(
            entities=[[] for _ in data],
            data=data,
            errors=errors if any(error is not None for error in errors) else None,
            batch_size=len(data),
            input_token_counts=token_counts,
        )

    @torch.inference_mode()
    def _synthesize(
        self,
        pipeline: Any,
        text: str,
        voice_path: str,
        speed: float,
        max_samples: int,
    ) -> tuple[np.ndarray | None, int]:
        """Audio of one item as float32 samples, and the phoneme ids the model read.

        Returns ``(None, tokens)`` as soon as the audio passes ``max_samples``.
        """
        vocab = self._model.vocab
        parts: list[np.ndarray] = []
        samples = 0
        tokens = 0
        for result in pipeline(text, voice=voice_path, speed=speed):
            if result.audio is None:
                continue
            tokens += sum(1 for phoneme in result.phonemes if phoneme in vocab) + _BOUNDARY_IDS_PER_CHUNK
            chunk = result.audio.detach().float().cpu().numpy().reshape(-1)
            samples += chunk.shape[0]
            if samples > max_samples:
                return None, tokens
            parts.append(chunk)
        if not parts:
            return np.zeros(0, dtype=np.float32), tokens
        return np.concatenate(parts), tokens


def wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Mono PCM16 WAV of float samples in [-1, 1]."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32_767.0).round().astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _parse_options(options: dict[str, Any] | None, voices: dict[str, Path]) -> tuple[str, float, str]:
    options = options or {}
    unknown = set(options) - _RUNTIME_OPTIONS
    if unknown:
        raise InvalidInputError(f"unsupported Kokoro options: {', '.join(sorted(unknown))}")

    voice = options.get("voice", DEFAULT_VOICE)
    if not isinstance(voice, str) or voice not in voices:
        raise InvalidInputError(f"unknown Kokoro voice {voice!r}; available voices: {', '.join(sorted(voices))}")

    raw_speed = options.get("speed", 1.0)
    if (
        isinstance(raw_speed, bool)
        or not isinstance(raw_speed, (int, float))
        or not MIN_SPEED <= raw_speed <= MAX_SPEED
    ):
        raise InvalidInputError(f"speed must be a number from {MIN_SPEED} to {MAX_SPEED}")

    raw_lang = options.get("lang", DEFAULT_LANG)
    lang = _LANGS.get(raw_lang.strip().lower()) if isinstance(raw_lang, str) else None
    if lang is None:
        raise InvalidInputError(f"lang must be one of {', '.join(sorted(_LANGS))}; got {raw_lang!r}")
    return voice, float(raw_speed), lang
