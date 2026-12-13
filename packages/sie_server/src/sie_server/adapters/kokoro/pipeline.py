"""English text-to-phoneme chunking and synthesis loop for Kokoro-82M.

Adapted from ``kokoro/pipeline.py`` of kokoro 0.9.4 (https://github.com/hexgrad/kokoro,
Apache-2.0). See ``NOTICE`` in this directory. Changes: English only (American and
British), voices are read from local files, no word timestamps, and words outside
misaki's lexicon are read by ``g2p_fallback.Fallback`` around a letter-to-sound
model passed in by the caller. Before each text is phonemized, the fallback reads
all of its out-of-lexicon words in one batch, and a long run without spaces is
split into groups (``break_long_runs``) so that misaki reads it in linear time.

``misaki`` is imported by the caller's ``load()``; it is only installed with the
bundles that serve Kokoro.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from sie_server.adapters._cuda_graphs import recordings_held_off
from sie_server.adapters.kokoro.g2p_fallback import PARSE_CACHE_SIZE, Fallback, LetterToSound
from sie_server.adapters.kokoro.model import KModel

#: Longest phoneme string ``KModel`` reads in one forward pass (512 ids minus the two boundary ids).
MAX_PHONEMES = 510
#: Most misaki sub-tokens one run of text without spaces is phonemized as. misaki
#: reads such a run by trying every span of its sub-tokens against the lexicon,
#: which costs the cube of their number; a longer run is read in groups of this
#: many, separated by a space. Words, numbers, URLs and addresses stay below it.
MAX_RUN_PIECES = 32
_RUN = re.compile(r"[^ ]+")
#: misaki's ``LINK_REGEX``: ``[text](feature)`` sets a word's stress or phonemes.
_LINK = re.compile(r"\[([^\]]+)\]\(([^\)]*)\)")
_WATERFALL = ("!.?…", ":;", ",—")
_BUMPS = (")", "”")
_NUMBER_TOO_LONG = "text has a number too long to read aloud; separate long runs of digits with spaces"
_NOT_READABLE = "text could not be converted to phonemes"
# Part of the ValueError Python's int() raises for a string over its digit limit.
_INT_DIGIT_LIMIT = "for integer string conversion"


class UnreadableTextError(ValueError):
    """A text the English G2P cannot turn into speakable phonemes; the message is safe to show to callers."""


@contextmanager
def _reading_text() -> Iterator[None]:
    """Turn a failure of the G2P on the text itself into ``UnreadableTextError``.

    misaki and the ``num2words`` package it reads numbers with raise ``ValueError``
    or ``ArithmeticError`` on text they cannot read: ``num2words`` raises
    ``OverflowError`` for a number of more than about 300 digits, and Python's
    ``int()`` raises ``ValueError`` before it for one of more than 4300 digits.
    Other errors, such as ``RuntimeError`` from torch (out of memory, a device
    failure), ``MemoryError`` or a ``TypeError`` from a bug, are not about the
    text and propagate unchanged.
    """
    try:
        yield
    except UnreadableTextError:
        raise
    except OverflowError as exc:
        raise UnreadableTextError(_NUMBER_TOO_LONG) from exc
    except ValueError as exc:
        if _INT_DIGIT_LIMIT in str(exc):
            raise UnreadableTextError(_NUMBER_TOO_LONG) from exc
        raise UnreadableTextError(_NOT_READABLE) from exc
    except ArithmeticError as exc:
        raise UnreadableTextError(_NOT_READABLE) from exc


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
        self.subtokenize = en.subtokenize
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
        paragraphs = [
            break_long_runs(graphemes, self.subtokenize)
            for graphemes in re.split(r"\n+", text.strip())
            if graphemes.strip()
        ]
        # Prefetch in groups no larger than the parse cache, so every parse made
        # while collecting is still there when the same paragraph is phonemized.
        for start in range(0, len(paragraphs), PARSE_CACHE_SIZE):
            group = paragraphs[start : start + PARSE_CACHE_SIZE]
            with _reading_text():
                self.fallback.prefetch(group)
            for graphemes in group:
                with _reading_text():
                    _, tokens = self.g2p(graphemes)
                for gs, chunk in _chunks(tokens):
                    # One token can be longer than a forward pass (a long pronunciation
                    # override): read it in consecutive pieces instead of dropping its tail.
                    for at in range(0, len(chunk), MAX_PHONEMES):
                        ps = chunk[at : at + MAX_PHONEMES]
                        with recordings_held_off():  # the decoder draws noise on the GPU
                            audio = self.model(ps, pack[len(ps) - 1], speed)
                        yield Result(graphemes=gs, phonemes=ps, audio=audio)


def break_long_runs(text: str, subtokenize: Callable[[str], list[str]]) -> str:
    """``text`` with a space after every ``MAX_RUN_PIECES`` sub-tokens of a longer run without spaces.

    ``subtokenize`` is misaki's ``en.subtokenize``. A space only ever goes between
    two of its sub-tokens, never inside a word or a number, and text without such
    a run is returned unchanged. A space never goes between the ``]`` and the end
    of a misaki link's ``(feature)``, so the link is still read as one; the group
    is then cut at the first sub-token after it.
    """
    # Positions where a space would break a link: after its "]" up to its ")".
    no_cut = {at for link in _LINK.finditer(text) for at in range(link.end(1) + 1, link.end())}

    def split(match: re.Match[str]) -> str:
        run = match.group()
        pieces = subtokenize(run)
        if len(pieces) <= MAX_RUN_PIECES:
            return run
        groups: list[str] = []
        start = cursor = count = 0
        for piece in pieces:
            # Sub-tokens come in order; at most an isolated quote mark falls between two.
            at = run.find(piece, cursor)
            if count >= MAX_RUN_PIECES and match.start() + at not in no_cut:
                groups.append(run[start:at])
                start = at
                count = 0
            count += 1
            cursor = at + len(piece)
        groups.append(run[start:])
        return " ".join(groups)

    return _RUN.sub(split, text)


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
