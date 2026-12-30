"""Cohere Transcribe 2 speech-to-text adapter implemented on the native extract primitive.

``CohereLabs/cohere-transcribe-2.0-nano`` transcribes 14 languages with
punctuation and capitalization. A ``language`` option steers it to one of them;
without one the model detects the language but does not report it, so the
response then carries ``language: null``.

Audio longer than 35 s is decoded in pieces of at most 35 s, each cut at the
quietest 100 ms in the last 5 s before its 35 s mark, with no overlap: the
limits of the checkpoint's own feature extractor. Cutting here instead lets the
pieces of every request in a batch be decoded as rows grouped by length, so a
forward pass never holds more than ``max_padded_batch_ms`` of padded audio. The
processor joins a request's pieces, without a space for Chinese and Japanese.

Word timestamps need torchaudio's forced alignment, which the transformers5
bundle does not carry, so the adapter refuses ``timestamp_granularities``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ComputePrecision
from sie_server.core.inference_output import EncodeOutput, ExtractOutput
from sie_server.core.preprocessor.audio import (
    AudioPreprocessor,
    PauseWindows,
    audio_payloads,
    float_waveform,
    length_chunks,
)
from sie_server.types.inputs import InvalidInputError

if TYPE_CHECKING:
    import numpy as np

    from sie_server.types.inputs import Item

logger = logging.getLogger(__name__)

# ISO 639-1 codes of the languages the checkpoint was trained to transcribe.
SUPPORTED_LANGUAGES = frozenset({"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"})
_ERR_ENCODE_NOT_SUPPORTED = "CohereAsrAdapter does not support encode(). Use extract() instead."
_RUNTIME_OPTIONS = frozenset({"language", "temperature", "timestamp_granularities"})
_WINDOWS = PauseWindows(piece_max_s=35.0, cut_search_s=5.0)
_DEFAULT_MAX_PADDED_BATCH_MS = 12 * 60 * 1_000


class CohereAsrAdapter(BaseAdapter):
    """Batched transcription for Cohere Transcribe 2 checkpoints (``CohereAsrV2ForConditionalGeneration``)."""

    spec: ClassVar[AdapterSpec] = AdapterSpec(
        inputs=("audio",),
        outputs=("json",),
        unload_fields=("_model", "_processor", "_preprocessor"),
        default_preprocessor="audio",
    )

    half_precision_devices = ("cuda",)

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        compute_precision: ComputePrecision = "bfloat16",
        revision: str | None = None,
        max_padded_batch_ms: int = _DEFAULT_MAX_PADDED_BATCH_MS,
        **kwargs: Any,
    ) -> None:
        del kwargs
        if (
            isinstance(max_padded_batch_ms, bool)
            or not isinstance(max_padded_batch_ms, int)
            or max_padded_batch_ms <= 0
        ):
            msg = "max_padded_batch_ms must be a positive integer"
            raise ValueError(msg)
        self._model_name_or_path = str(model_name_or_path)
        self._compute_precision = compute_precision
        self._revision = revision
        self._max_padded_batch_ms = max_padded_batch_ms
        self._model: Any = None
        self._processor: Any = None
        self._preprocessor: AudioPreprocessor | None = None
        self._device: str | None = None
        self._dtype = torch.float32
        self._sample_rate = 16_000
        self._min_samples = 320

    def load(self, device: str) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self._device = device
        self._dtype = self._resolve_dtype()
        revision_kwargs: dict[str, Any] = {}
        if self._revision is not None:
            revision_kwargs["revision"] = self._revision

        logger.info(
            "Loading Cohere Transcribe model %s on device=%s with dtype=%s",
            self._model_name_or_path,
            device,
            self._dtype,
        )
        install_transformers_security_fixes()
        processor = AutoProcessor.from_pretrained(self._model_name_or_path, **revision_kwargs)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self._model_name_or_path, dtype=self._dtype, use_safetensors=True, **revision_kwargs
        )
        model.to(device)
        model.eval()

        feature_extractor = processor.feature_extractor
        self._sample_rate = int(feature_extractor.sampling_rate)
        # Feature normalization needs at least two spectrogram frames.
        self._min_samples = 2 * int(feature_extractor.hop_length)
        self._processor = processor
        self._model = model
        self._preprocessor = AudioPreprocessor()

    def get_preprocessor(self) -> AudioPreprocessor | None:
        return self._preprocessor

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
        self._check_loaded()
        if self._processor is None:
            msg = "CohereAsrAdapter is not loaded"
            raise RuntimeError(msg)
        if labels:
            msg = "Cohere transcription does not accept entity labels"
            raise InvalidInputError(msg)
        if output_schema:
            msg = "Cohere transcription does not accept output_schema"
            raise InvalidInputError(msg)
        language = _parse_language(options, instruction)
        payloads = audio_payloads(items, prepared_items, adapter="CohereAsrAdapter")
        rows: list[np.ndarray] = []
        # The request and the piece of it that each row holds.
        row_index: list[tuple[int, int]] = []
        for request, payload in enumerate(payloads):
            if payload.sample_rate != self._sample_rate:
                msg = f"Cohere transcription requires {self._sample_rate} Hz audio, got {payload.sample_rate} Hz"
                raise ValueError(msg)
            waveform = float_waveform(payload)
            # A clip too short to normalize holds no speech; its text stays empty.
            if waveform.shape[0] < self._min_samples:
                continue
            for piece, (start, end) in enumerate(_WINDOWS.split(waveform, self._sample_rate)):
                rows.append(waveform[start:end])
                row_index.append((request, piece))
        texts = self._transcribe(rows, row_index, language)
        data = [
            {"text": texts.get(request, ""), "language": language, "duration_ms": payload.duration_ms}
            for request, payload in enumerate(payloads)
        ]
        return ExtractOutput(entities=[[] for _ in data], data=data, batch_size=len(data))

    def _transcribe(
        self, rows: list[np.ndarray], row_index: list[tuple[int, int]], language: str | None
    ) -> dict[int, str]:
        """The text of each request that has rows, decoded in length-grouped passes."""
        if not rows:
            return {}
        sequences: list[list[int]] = [[] for _ in rows]
        budget = self._max_padded_batch_ms * self._sample_rate // 1_000
        for chunk in length_chunks([row.shape[0] for row in rows], budget):
            with torch.inference_mode():
                inputs = self._processor.apply_transcription_request([rows[row] for row in chunk], language=language)
                generated = self._model.generate(**inputs.to(self._device, dtype=self._dtype))
            if len(generated) != len(chunk):
                msg = "Cohere decoding returned a misaligned batch"
                raise RuntimeError(msg)
            for row, sequence in zip(chunk, generated.tolist(), strict=True):
                sequences[row] = sequence
        requests = sorted({request for request, _ in row_index})
        position = {request: index for index, request in enumerate(requests)}
        with self._tokenizer_guard():
            texts = self._processor.decode(
                sequences,
                skip_special_tokens=True,
                audio_chunk_index=[(position[request], piece) for request, piece in row_index],
            )
        return {request: str(text).strip() for request, text in zip(requests, texts, strict=True)}


def _parse_language(options: dict[str, Any] | None, instruction: str | None) -> str | None:
    """Validate the request options and return the language to transcribe in, or ``None`` to detect it."""
    if instruction is not None and instruction.strip():
        msg = "this model does not accept a prompt (instruction); omit it"
        raise InvalidInputError(msg)
    options = options or {}
    unknown = set(options) - _RUNTIME_OPTIONS
    if unknown:
        msg = f"unsupported Cohere transcription options: {', '.join(sorted(unknown))}"
        raise InvalidInputError(msg)
    if options.get("timestamp_granularities"):
        msg = "this model is served without timestamps; omit timestamp_granularities, and do not ask for srt or vtt"
        raise InvalidInputError(msg)
    temperature = options.get("temperature")
    if temperature is not None and (
        isinstance(temperature, bool) or not isinstance(temperature, int | float) or temperature != 0
    ):
        msg = "this model decodes greedily; temperature must be 0 or omitted"
        raise InvalidInputError(msg)
    language = options.get("language")
    if language is None:
        return None
    normalized = language.strip().lower() if isinstance(language, str) else None
    if normalized not in SUPPORTED_LANGUAGES:
        msg = (
            f"language {language!r} is not supported: this model transcribes {len(SUPPORTED_LANGUAGES)} languages "
            f"({', '.join(sorted(SUPPORTED_LANGUAGES))}; ISO 639-1 codes), or omit language to detect it"
        )
        raise InvalidInputError(msg)
    return normalized
