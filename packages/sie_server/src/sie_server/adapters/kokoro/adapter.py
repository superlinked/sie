"""Kokoro-82M text-to-speech adapter implemented on the native extract primitive.

``hexgrad/Kokoro-82M`` turns text into 24 kHz mono speech. Each text item is
one utterance: ``misaki`` converts it to phonemes (spaCy tagging plus a
lexicon), the pipeline splits the phonemes into chunks of at most 510, and
``KModel`` synthesizes each chunk. Words outside the lexicon are read by
``g2p_fallback``: symbols and short consonant-only words are handled there, the
rest by the ``cisco-ai/mini-bart-g2p`` letter-to-sound model (Apache-2.0). The
model and pipeline code is adapted from the ``kokoro`` package (see ``NOTICE``).
The adapter joins the chunks' audio and returns, per item::

    {"audio": <base64 PCM16 WAV>, "format": "wav", "sample_rate": 24000,
     "duration_ms": ..., "voice": ...}

``input_token_counts`` holds the phoneme ids the model read for each item,
summed over its chunks and including the two boundary ids ``KModel`` adds to
every chunk.

``KModel`` synthesizes one sequence per forward pass: its duration-to-frame
alignment is built for a single row. Items in a batch, and the chunks of an
item, therefore run one after another.

Runtime options are ``voice`` (default ``af_heart``), ``speed`` (0.5 to 2.0,
default 1.0) and ``lang``: ``a`` (American English) or ``b`` (British English),
also spelled ``en-us`` and ``en-gb``. Without ``lang``, the first letter of the
voice id picks it (``bf_emma`` is British, ``af_heart`` American), and voices of
other languages are read as American English. Other Kokoro languages need G2P
packages that the bundle does not ship.

An item longer than ``max_chars_per_item`` characters (scaled down for speeds
below 1.0), or whose audio would exceed ``max_audio_ms``, fails on its own with
``INPUT_TOO_LONG``; the rest of the batch is synthesized. The defaults keep one
item under four minutes of audio, about 15 MB once base64-encoded. An item with
no text, one the G2P cannot read (a number of more than about 300 digits), or
one with nothing to speak (only other scripts, emoji or punctuation) fails on its
own with ``INVALID_INPUT``.

Kokoro's weights, config and voices come from one pinned snapshot, and the
letter-to-sound model from a second one (loadtime options ``g2p_model`` and
``g2p_revision``). Both are resolved in ``load()``; the adapter never downloads
anything after ``load()``. The letter-to-sound model is read from, in order: a
local directory named by ``g2p_model``; the installed ``mini_bart_g2p_snapshot``
package, which the default bundle installs from a data wheel, when its
repository and revision equal the configured ones; or the Hub under the
server's cache policy. It runs on CPU.
"""

from __future__ import annotations

import base64
import importlib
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
from sie_server.adapters.kokoro.g2p_fallback import LetterToSound
from sie_server.adapters.kokoro.model import KModel
from sie_server.adapters.kokoro.pipeline import EnglishPipeline, UnreadableTextError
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
DEFAULT_G2P_MODEL = "cisco-ai/mini-bart-g2p"
DEFAULT_G2P_REVISION = "0fbbf8c590f9db920939a2bc4befbaac26eebc4c"
_G2P_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
# Optional data package holding an unmodified snapshot of the letter-to-sound
# model. The default bundle installs it from a URL wheel; the published server
# distribution cannot carry that requirement, so the package may be absent.
_G2P_SNAPSHOT_PACKAGE = "mini_bart_g2p_snapshot"
# Kokoro language codes this adapter serves, with their aliases.
_LANGS = {"a": "a", "b": "b", "en-us": "a", "en-gb": "b"}
_RUNTIME_OPTIONS = frozenset({"voice", "speed", "lang"})
# ``KModel.forward`` wraps every chunk's phoneme ids in one start and one end id.
_BOUNDARY_IDS_PER_CHUNK = 2

# Synthesized once by ``warmup()``. "Zorvexa" is outside misaki's lexicon, so the
# letter-to-sound model runs as well.
_WARMUP_TEXT = "Hello from Zorvexa, the speech model is warming up."

_ERR_MISSING_G2P = (
    "Kokoro text-to-speech needs the misaki, num2words and spacy packages. The default images "
    "have them; for a pip installation run: pip install 'sie-server[kokoro]'"
)
_ERR_ENCODE_NOT_SUPPORTED = "KokoroAdapter does not support encode(). Use extract() instead."
_ERR_NOTHING_TO_SPEAK = (
    "text has nothing to speak: it has no English words, numbers or symbols, only other scripts, emoji or punctuation"
)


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
        g2p_model: str = DEFAULT_G2P_MODEL,
        g2p_revision: str | None = DEFAULT_G2P_REVISION,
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
        self._g2p_model = g2p_model
        self._g2p_revision = g2p_revision
        self._model: Any = None
        self._pipelines: dict[str, Any] | None = None
        self._voices: dict[str, Path] | None = None
        self._device: str | None = None

    def load(self, device: str) -> None:
        try:
            import misaki.en  # ty: ignore[unresolved-import]
        except ImportError as exc:
            raise RuntimeError(_ERR_MISSING_G2P) from exc
        directory = resolve_checkpoint(
            self._model_name_or_path, revision=self._revision, allow_patterns=_CHECKPOINT_FILES
        )
        g2p_directory = self._resolve_g2p()
        voices = {path.stem: path for path in sorted((directory / "voices").glob("*.pt"))}
        if DEFAULT_VOICE not in voices:
            msg = f"Kokoro checkpoint {directory} has no voices/{DEFAULT_VOICE}.pt"
            raise FileNotFoundError(msg)
        logger.info(
            "Loading Kokoro model %s on device=%s with %d voices", self._model_name_or_path, device, len(voices)
        )
        model = KModel(config=directory / "config.json", model=directory / _WEIGHTS_FILE)
        self._model = model.to(device).eval()
        self._device = device
        self._voices = voices
        # One G2P pipeline per language, sharing the model and the letter-to-sound
        # model. Building one loads spaCy, so both are built here rather than on a
        # first request.
        letter_to_sound = LetterToSound(g2p_directory)
        self._pipelines = {
            code: EnglishPipeline(self._model, british=code == "b", letter_to_sound=letter_to_sound)
            for code in ("a", "b")
        }

    def warmup(self) -> None:
        """Synthesize one short sentence with the default voice and language.

        The first synthesis after ``load()`` reads the voice file, runs the G2P and
        letter-to-sound models for the first time and initializes the GPU kernels.
        Done here, that work no longer lands on the first request. A failure is
        logged and the model still loads.
        """
        if self._pipelines is None or self._voices is None:
            return
        try:
            self._synthesize(
                self._pipelines[DEFAULT_LANG],
                _WARMUP_TEXT,
                str(self._voices[DEFAULT_VOICE]),
                1.0,
                self._max_audio_ms * SAMPLE_RATE // 1_000,
            )
        except Exception:  # noqa: BLE001 - a failed warm-up only leaves the first request slow
            logger.warning("Kokoro warm-up failed for %s; continuing", self._model_name_or_path, exc_info=True)

    def _resolve_g2p(self) -> Path:
        """Directory of the letter-to-sound model: local path, installed snapshot, then the Hub."""
        local = Path(self._g2p_model)
        if local.is_dir():
            logger.info("Kokoro letter-to-sound model from local directory %s", local)
            return local
        snapshot = installed_g2p_snapshot(self._g2p_model, self._g2p_revision)
        if snapshot is not None:
            logger.info(
                "Kokoro letter-to-sound model %s@%s from installed package %s at %s",
                self._g2p_model,
                self._g2p_revision,
                _G2P_SNAPSHOT_PACKAGE,
                snapshot,
            )
            return snapshot
        directory = resolve_checkpoint(self._g2p_model, revision=self._g2p_revision, allow_patterns=_G2P_FILES)
        logger.info(
            "Kokoro letter-to-sound model %s@%s from the Hub or its cache at %s",
            self._g2p_model,
            self._g2p_revision,
            directory,
        )
        return directory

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
            try:
                audio, tokens = self._synthesize(pipeline, text, voice_path, speed, max_samples)
            except UnreadableTextError as exc:
                data.append({})
                errors.append(ExtractItemError(code=ErrorCode.INVALID_INPUT.value, message=str(exc)))
                token_counts.append(0)
                continue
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
        Raises ``UnreadableTextError`` when the G2P cannot read the text, or
        when it reads nothing but punctuation: text in another script or only
        emoji or symbols leaves no sound to speak.
        """
        vocab = self._model.vocab
        parts: list[np.ndarray] = []
        samples = 0
        tokens = 0
        spoken = False
        for result in pipeline(text, voice=voice_path, speed=speed):
            if result.audio is None:
                continue
            # Kokoro's phoneme letters are Unicode letters; its punctuation is not.
            spoken = spoken or any(phoneme.isalpha() for phoneme in result.phonemes)
            tokens += sum(1 for phoneme in result.phonemes if phoneme in vocab) + _BOUNDARY_IDS_PER_CHUNK
            chunk = result.audio.detach().float().cpu().numpy().reshape(-1)
            samples += chunk.shape[0]
            if samples > max_samples:
                return None, tokens
            parts.append(chunk)
        if not spoken:
            raise UnreadableTextError(_ERR_NOTHING_TO_SPEAK)
        return np.concatenate(parts), tokens


def installed_g2p_snapshot(repo_id: str, revision: str | None) -> Path | None:
    """The installed snapshot's directory if it holds exactly ``repo_id`` at ``revision``, else None."""
    try:
        package = importlib.import_module(_G2P_SNAPSHOT_PACKAGE)
    except ImportError:
        return None
    if getattr(package, "REPO_ID", None) != repo_id or getattr(package, "REVISION", None) != revision:
        logger.info(
            "Installed %s holds %s@%s, not the configured %s@%s; resolving it from the Hub or its cache",
            _G2P_SNAPSHOT_PACKAGE,
            getattr(package, "REPO_ID", None),
            getattr(package, "REVISION", None),
            repo_id,
            revision,
        )
        return None
    directory = Path(package.SNAPSHOT_DIR)
    if not directory.is_dir():
        logger.warning("Installed %s has no snapshot directory at %s", _G2P_SNAPSHOT_PACKAGE, directory)
        return None
    return directory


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

    # Kokoro voice ids start with their language code: "bf_emma" is British.
    raw_lang = options.get("lang", voice[0] if voice[0] in _LANGS else DEFAULT_LANG)
    lang = _LANGS.get(raw_lang.strip().lower()) if isinstance(raw_lang, str) else None
    if lang is None:
        raise InvalidInputError(f"lang must be one of {', '.join(sorted(_LANGS))}; got {raw_lang!r}")
    return voice, float(raw_speed), lang
