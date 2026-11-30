"""Out-of-lexicon fallback for misaki's English G2P, used by the Kokoro-82M adapter.

misaki calls the fallback with one token whose text its lexicon could not read and
expects ``(phonemes, rating)`` back, or ``(None, None)`` to leave the token silent.
``Fallback`` sorts tokens three ways:

* A token with a digit or symbol (``5:30``, ``km/h``, ``support@example.com``) is
  split with misaki's own sub-tokenizer, a few symbols are said as words, and the
  pieces are read by misaki again: numbers take misaki's number path and letter
  pieces come back here.
* A short word without vowels (``mg``, ``km``, ``www``) is spelled letter by
  letter with misaki's lexicon.
* Any other token is read by ``LetterToSound``: the ``cisco-ai/mini-bart-g2p``
  sequence-to-sequence model (Apache-2.0), whose ARPAbet output is mapped onto
  misaki's phoneme alphabet.

misaki asks for one token at a time, and one model call per token costs tens of
milliseconds. ``Fallback.prefetch`` therefore runs misaki over the text once in a
collecting mode, reads every letter chunk it would ask for in one batched model
call, and keeps the results in a bounded cache that the real pass reads. The
spaCy parse of each text is kept for the real pass, so the collecting pass costs
misaki's own work only.

This relies on misaki 0.9.4 internals: ``en.subtokenize``, ``Lexicon.get_NNP``,
the G2P's ``nlp`` attribute and calling the G2P again from inside its fallback.
"""

# ruff: noqa: RUF001
# Phoneme symbols (IPA letters and stress marks) are intentional.

from __future__ import annotations

import re
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import torch

# Rating misaki stores for fallback words (its lexicon uses 3 to 5).
_RATING = 1

_CONSONANTS = {
    "B": "b", "CH": "ʧ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "ʤ",
    "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s",
    "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}  # fmt: skip
# Vowels as (unstressed, stressed) in misaki's American and British alphabets.
_US_VOWELS = {
    "AA": ("ɑ", "ɑ"), "AE": ("æ", "æ"), "AH": ("ə", "ʌ"), "AO": ("ɔ", "ɔ"), "AW": ("W", "W"),
    "AY": ("I", "I"), "EH": ("ɛ", "ɛ"), "ER": ("əɹ", "ɜɹ"), "EY": ("A", "A"), "IH": ("ɪ", "ɪ"),
    "IY": ("i", "i"), "OW": ("O", "O"), "OY": ("Y", "Y"), "UH": ("ʊ", "ʊ"), "UW": ("u", "u"),
}  # fmt: skip
_GB_VOWELS = {
    **_US_VOWELS,
    "AA": ("ɑː", "ɑː"), "AE": ("a", "a"), "AO": ("ɔː", "ɔː"), "ER": ("ə", "ɜː"),
    "IY": ("i", "iː"), "OW": ("Q", "Q"), "UW": ("u", "uː"),
}  # fmt: skip
_STRESS_MARKS = {"1": "ˈ", "2": "ˌ"}

# Letters the model has no input symbol for, and that Unicode does not decompose.
_FOLD = str.maketrans(
    {"ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "æ": "ae", "Æ": "Ae", "œ": "oe", "Œ": "Oe", "ß": "ss"}
)
_CAMEL_CASE = re.compile(r"(?<=[a-z])(?=[A-Z])")
_NOT_LETTER = re.compile(r"[^A-Za-z']+")
# The model has 128 input positions; real words are far shorter. A longer run of
# letters is read in pieces, and a token yields a bounded number of pieces.
MAX_CHUNK_LETTERS = 48
MAX_CHUNKS_PER_TOKEN = 8
# Output cap per chunk: its letters plus this many phonemes stops decoding loops early.
_EXTRA_PHONEMES = 6
# A unit of up to this many phonemes may appear at most twice in a row.
_MAX_LOOP_UNIT = 4
_MAX_REPEATS = 2
# Longest phoneme string one token may produce (one Kokoro forward pass reads 510).
MAX_TOKEN_PHONEMES = 400
_BATCH_SIZE = 256
_CACHE_SIZE = 4096
# spaCy parses kept between the collecting pass and the real pass.
PARSE_CACHE_SIZE = 64

# Symbols said as words inside a token. misaki has words for % & + @ too, but
# spaCy sometimes tags a lone one as punctuation, and misaki then drops it.
_SAY = {
    ".": "dot", "/": "slash", "°": "degrees", "=": "equals", "−": "minus", "_": "underscore",
    "@": "at", "+": "plus", "&": "and", "%": "percent",
}  # fmt: skip
_VOWEL = re.compile(r"[aeiouyAEIOUY]")
_PLAIN_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
_URL_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_DEGREES = re.compile(r"°([CF])\b")
_DEGREE_UNITS = {"C": "Celsius", "F": "Fahrenheit"}
_DOTTED_LETTERS = re.compile(r"[^\W\d_]\.[^\W\d_]")
_DECIMAL = re.compile(r"(\d+)\.(\d+)")


def arpabet_to_misaki(arpabet: Iterable[str], *, british: bool) -> str:
    """Map ARPAbet with stress digits to misaki phonemes, stress marks before the vowel."""
    vowels = _GB_VOWELS if british else _US_VOWELS
    out: list[str] = []
    for phoneme in arpabet:
        base, stress = (phoneme[:-1], phoneme[-1]) if phoneme[-1:].isdigit() else (phoneme, "")
        if base in vowels:
            unstressed, stressed = vowels[base]
            out.append(_STRESS_MARKS.get(stress, "") + (stressed if stress in _STRESS_MARKS else unstressed))
        elif base in _CONSONANTS:
            out.append(_CONSONANTS[base])
    return "".join(out)


def letter_chunks(text: str) -> list[str]:
    """Runs of letters the model reads for one token: accents dropped, CamelCase split, length bounded."""
    text = "".join(c for c in unicodedata.normalize("NFD", text.translate(_FOLD)) if unicodedata.category(c) != "Mn")
    chunks: list[str] = []
    for part in _NOT_LETTER.split(_CAMEL_CASE.sub(" ", text)):
        part = part.strip("'")
        chunks += [part[i : i + MAX_CHUNK_LETTERS] for i in range(0, len(part), MAX_CHUNK_LETTERS)]
    return chunks[:MAX_CHUNKS_PER_TOKEN]


def limit_repeats(phonemes: Sequence[str]) -> list[str]:
    """Drop a third back-to-back copy of any unit of up to four phonemes (stress ignored)."""
    out: list[str] = []
    for phoneme in phonemes:
        out.append(phoneme)
        for n in range(1, _MAX_LOOP_UNIT + 1):
            span = n * (_MAX_REPEATS + 1)
            tail = [p.rstrip("012") for p in out[-span:]]
            if len(tail) == span and all(tail[k] == tail[k % n] for k in range(span)):
                del out[-n:]
                break
    return out


def _bounded(phonemes: str) -> str:
    if len(phonemes) <= MAX_TOKEN_PHONEMES:
        return phonemes
    return phonemes[:MAX_TOKEN_PHONEMES].rsplit(" ", 1)[0]


class _RecentParses:
    """Wraps a spaCy pipeline and returns the same parse for a text seen recently.

    Texts parsed while a split token is being read (``nested()`` is true) are kept
    apart from whole paragraphs, so they cannot push a paragraph's parse out
    before the paragraph is phonemized.
    """

    def __init__(self, nlp: Callable[[str], Any], nested: Callable[[], bool]) -> None:
        self._nlp = nlp
        self._nested = nested
        self._paragraphs: OrderedDict[str, Any] = OrderedDict()
        self._pieces: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def __call__(self, text: str) -> Any:
        docs = self._pieces if self._nested() else self._paragraphs
        with self._lock:
            doc = docs.get(text)
            if doc is not None:
                docs.move_to_end(text)
                return doc
        doc = self._nlp(text)
        with self._lock:
            docs[text] = doc
            while len(docs) > PARSE_CACHE_SIZE:
                docs.popitem(last=False)
        return doc


class LetterToSound:
    """Greedy ARPAbet decoding of ``cisco-ai/mini-bart-g2p`` from a local snapshot, with a bounded cache.

    The model runs on CPU: its cost is per-step overhead, which a GPU does not
    reduce, and it does not depend on the CPU thread count.
    """

    def __init__(self, directory: str | Path) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(str(directory))
        self._model = AutoModelForSeq2SeqLM.from_pretrained(str(directory)).eval()
        self._cache: OrderedDict[str, tuple[str, ...]] = OrderedDict()
        self._lock = threading.Lock()

    def arpabet(self, chunks: Sequence[str]) -> list[tuple[str, ...]]:
        """ARPAbet for each chunk: cached ones from the cache, the rest in batched model calls."""
        # The tokenizer lowercases its input, so the cache does too.
        keys = [chunk.lower() for chunk in chunks]
        found: dict[str, tuple[str, ...]] = {}
        with self._lock:
            for key in keys:
                if key in self._cache:
                    self._cache.move_to_end(key)
                    found[key] = self._cache[key]
        missing = [key for key in dict.fromkeys(keys) if key not in found]
        if missing:
            predicted = dict(zip(missing, self._predict(missing), strict=True))
            found.update(predicted)
            with self._lock:
                self._cache.update(predicted)
                while len(self._cache) > _CACHE_SIZE:
                    self._cache.popitem(last=False)
        return [found[key] for key in keys]

    @torch.inference_mode()
    def _predict(self, chunks: list[str]) -> list[tuple[str, ...]]:
        out: list[tuple[str, ...]] = []
        for start in range(0, len(chunks), _BATCH_SIZE):
            batch = chunks[start : start + _BATCH_SIZE]
            inputs = self._tokenizer(batch, return_tensors="pt", padding=True)
            # The decoder start id and a leading <s>, then the longest chunk's letters plus the extra phonemes.
            max_length = max(map(len, batch)) + _EXTRA_PHONEMES + 2
            ids = self._model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                num_beams=1,
                do_sample=False,
                max_length=max_length,
            )
            for chunk, decoded in zip(batch, self._tokenizer.batch_decode(ids, skip_special_tokens=True), strict=True):
                out.append(tuple(limit_repeats(decoded.split()[: len(chunk) + _EXTRA_PHONEMES])))
        return out


class Fallback:
    """misaki fallback for one ``en.G2P``: symbol and spelling handling around ``LetterToSound``.

    ``g2p`` is the misaki G2P that calls this fallback; tokens with digits or
    symbols are read by calling it again. ``subtokenize`` is misaki's
    ``en.subtokenize``.
    """

    def __init__(
        self, g2p: Any, letter_to_sound: LetterToSound, *, british: bool, subtokenize: Callable[[str], list[str]]
    ) -> None:
        self.g2p = g2p
        self.letter_to_sound = letter_to_sound
        self.british = british
        self._subtokenize = subtokenize
        # Re-entry depth and the collecting pass belong to the calling thread.
        self._state = threading.local()
        if hasattr(g2p, "nlp"):
            g2p.nlp = _RecentParses(g2p.nlp, nested=lambda: getattr(self._state, "depth", 0) > 0)

    def prefetch(self, texts: Iterable[str]) -> None:
        """Read every letter chunk misaki would ask for in ``texts`` in one batched model call."""
        collected: list[str] = []
        self._state.collected = collected
        try:
            for text in texts:
                self.g2p(text)
        finally:
            self._state.collected = None
        if collected:
            self.letter_to_sound.arpabet(collected)

    def __call__(self, token: Any) -> tuple[str | None, int | None]:
        depth = getattr(self._state, "depth", 0)
        text = token.text
        core = text.rstrip(".")  # a trailing dot ends a sentence or an abbreviation
        if core.isalpha():
            # As a word of its own, Title case (Ms, Hz) and a doubled last letter
            # (shh, hmm) go to the model; inside a split token (www) they are spelled.
            if (
                len(core) <= 5
                and core.isascii()
                and not _VOWEL.search(core)
                and (depth or not (core.istitle() or core[-1] == core[-2:-1]))
            ):
                return self.g2p.lexicon.get_NNP(core)
            return self._letters(text)
        if depth or _PLAIN_WORD.fullmatch(text):
            return self._letters(text)
        if not any(c.isalnum() for c in text) and text not in _SAY:
            return None, None  # "--", "...", "’": only a single listed symbol is said
        return self._split(text, depth)

    def _letters(self, text: str) -> tuple[str | None, int | None]:
        chunks = letter_chunks(text)
        collected = getattr(self._state, "collected", None)
        if collected is not None:
            collected += chunks
            return None, None
        if not chunks:
            return None, None
        spelled = (arpabet_to_misaki(a, british=self.british) for a in self.letter_to_sound.arpabet(chunks))
        phonemes = _bounded(" ".join(p for p in spelled if p))
        return (phonemes, _RATING) if phonemes else (None, None)

    def _split(self, text: str, depth: int) -> tuple[str | None, int | None]:
        text = _URL_SCHEME.sub("", text)
        text = _DEGREES.sub(lambda m: "°" + _DEGREE_UNITS[m.group(1)], text)
        address = "@" in text or _DOTTED_LETTERS.search(text) is not None
        parts: list[str] = []
        for part in self._subtokenize(text):
            if part in _SAY:
                parts.append(_SAY[part])
            elif part == ":" or (part in "-–" and parts):
                continue  # 5:30 is "five thirty"; ops-team is "ops team"
            elif address and part.isalpha() and len(part) <= 2:
                parts.append(part.upper())  # short labels (co.uk, .io) are spelled
            elif decimal := _DECIMAL.fullmatch(part):
                # Every digit after the point is said, trailing zeros included.
                parts += [decimal.group(1), "point", *decimal.group(2)]
            else:
                parts.append(part)
        self._state.depth = depth + 1
        try:
            phonemes, _ = self.g2p(" ".join(parts))
        finally:
            self._state.depth = depth
        phonemes = _bounded(phonemes.strip(" .,;:!?"))
        return (phonemes, _RATING) if phonemes else (None, None)
