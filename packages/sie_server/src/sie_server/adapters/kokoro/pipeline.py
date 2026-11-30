"""English text-to-phoneme chunking and synthesis loop for Kokoro-82M.

Adapted from ``kokoro/pipeline.py`` of kokoro 0.9.4 (https://github.com/hexgrad/kokoro,
Apache-2.0). See ``NOTICE`` in this directory. Changes: English only (American and
British), voices are read from local files, no word timestamps, and words outside
misaki's lexicon are read by ``g2p_fallback.Fallback`` around a letter-to-sound
model passed in by the caller. Before each text is phonemized, the fallback reads
all of its out-of-lexicon words in one batch.

``misaki`` is imported by the caller's ``load()``; it is only installed with the
bundles that serve Kokoro.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from sie_server.adapters.kokoro.g2p_fallback import PARSE_CACHE_SIZE, Fallback, LetterToSound
from sie_server.adapters.kokoro.model import KModel

#: Longest phoneme string ``KModel`` reads in one forward pass (512 ids minus the two boundary ids).
MAX_PHONEMES = 510
_WATERFALL = ("!.?…", ":;", ",—")
_BUMPS = (")", "”")


@dataclass
class Result:
    graphemes: str
    phonemes: str
    audio: torch.Tensor | None = None


class EnglishPipeline:
    """Text to phoneme chunks to audio, for one English variant and one shared ``KModel``."""

    def __init__(self, model: KModel, *, british: bool, letter_to_sound: LetterToSound) -> None:
        from misaki import en  # ty: ignore[unresolved-import]

        self.model = model
        self.british = british
        # ``unk=""``: a word neither the lexicon nor the fallback can read is left silent.
        self.g2p = en.G2P(trf=False, british=british, fallback=None, unk="")
        self.fallback = Fallback(self.g2p, letter_to_sound, british=british, subtokenize=en.subtokenize)
        self.g2p.fallback = self.fallback
        self._voices: dict[str, torch.Tensor] = {}

    def load_voice(self, path: str | Path) -> torch.Tensor:
        key = str(path)
        pack = self._voices.get(key)
        if pack is None:
            pack = torch.load(key, map_location="cpu", weights_only=True)
            self._voices[key] = pack
        return pack

    def __call__(self, text: str, voice: str | Path, speed: float = 1) -> Iterator[Result]:
        pack = self.load_voice(voice).to(self.model.device)
        paragraphs = [graphemes for graphemes in re.split(r"\n+", text.strip()) if graphemes.strip()]
        # Prefetch in groups no larger than the parse cache, so every parse made
        # while collecting is still there when the same paragraph is phonemized.
        for start in range(0, len(paragraphs), PARSE_CACHE_SIZE):
            group = paragraphs[start : start + PARSE_CACHE_SIZE]
            self.fallback.prefetch(group)
            for graphemes in group:
                _, tokens = self.g2p(graphemes)
                for gs, chunk in _chunks(tokens):
                    # One token can be longer than a forward pass (a long pronunciation
                    # override): read it in consecutive pieces instead of dropping its tail.
                    for at in range(0, len(chunk), MAX_PHONEMES):
                        ps = chunk[at : at + MAX_PHONEMES]
                        audio = self.model(ps, pack[len(ps) - 1], speed)
                        yield Result(graphemes=gs, phonemes=ps, audio=audio)


def _tokens_to_ps(tokens: list[Any]) -> str:
    return "".join(t.phonemes + (" " if t.whitespace else "") for t in tokens).strip()


def _tokens_to_text(tokens: list[Any]) -> str:
    return "".join(t.text + t.whitespace for t in tokens).strip()


def _waterfall_last(tokens: list[Any], next_count: int) -> int:
    """Index after the last strong punctuation that keeps the rest under ``MAX_PHONEMES``."""
    for marks in _WATERFALL:
        z = next((i for i, t in reversed(list(enumerate(tokens))) if t.phonemes in set(marks)), None)
        if z is None:
            continue
        z += 1
        if z < len(tokens) and tokens[z].phonemes in _BUMPS:
            z += 1
        if next_count - len(_tokens_to_ps(tokens[:z])) <= MAX_PHONEMES:
            return z
    return len(tokens)


def _chunks(tokens: list[Any]) -> Iterator[tuple[str, str]]:
    """Split misaki tokens into chunks of at most ``MAX_PHONEMES`` phonemes, preferring punctuation."""
    tks: list[Any] = []
    pcount = 0
    for t in tokens:
        t.phonemes = "" if t.phonemes is None else t.phonemes
        next_ps = t.phonemes + (" " if t.whitespace else "")
        next_pcount = pcount + len(next_ps.rstrip())
        if next_pcount > MAX_PHONEMES:
            z = _waterfall_last(tks, next_pcount)
            yield _tokens_to_text(tks[:z]), _tokens_to_ps(tks[:z])
            tks = tks[z:]
            # ``_tokens_to_ps`` strips the space after the last kept token, which the
            # next token will follow.
            pcount = len(_tokens_to_ps(tks)) + (1 if tks and tks[-1].whitespace else 0)
            if not tks:
                next_ps = next_ps.lstrip()
        tks.append(t)
        pcount += len(next_ps)
    if tks:
        yield _tokens_to_text(tks), _tokens_to_ps(tks)
