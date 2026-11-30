# ruff: noqa: RUF001
# Phoneme symbols (IPA letters and stress marks) are intentional.
"""Out-of-lexicon fallback of the Kokoro-82M adapter, without misaki or the published weights.

misaki is stubbed by ``_FakeG2P`` (digits are read as number words, every other word goes to the
fallback) and the letter-to-sound model by ``_FakeLetterToSound`` or a tiny random BART saved locally.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from sie_server.adapters.kokoro import g2p_fallback
from sie_server.adapters.kokoro.g2p_fallback import (
    MAX_CHUNK_LETTERS,
    MAX_CHUNKS_PER_TOKEN,
    MAX_TOKEN_PHONEMES,
    Fallback,
    LetterToSound,
    arpabet_to_misaki,
    letter_chunks,
    limit_repeats,
)

# ARPAbet the fake letter-to-sound model returns, per lowercase chunk.
_ARPABET = {
    "zorvexa": ("Z", "AO0", "R", "V", "EH1", "K", "S", "AH0"),
    "cat": ("K", "AE1", "T"),
    "example": ("IH0", "G", "Z", "AE1", "M", "P", "AH0", "L"),
    "com": ("K", "AA1", "M"),
    "ops": ("AA1", "P", "S"),
    "quark": ("K", "W", "AO1", "R", "K"),
    "hmm": ("HH", "M"),
}
_NUMBERS = {"0": "zˈɪɹO", "1": "wˈʌn", "2": "tˈu", "7": "sˈɛvən", "10": "tˈɛn", "5": "fˈIv", "30": "θˈɜɹTi"}
_WORDS = {"dot": "dˈɑt", "slash": "slˈæʃ", "at": "æt", "point": "pˈYnt", "equals": "ˈikwəlz"}


class _FakeLetterToSound:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def arpabet(self, chunks: list[str]) -> list[tuple[str, ...]]:
        self.calls.append(list(chunks))
        return [_ARPABET.get(chunk.lower(), ("AH0",)) for chunk in chunks]


class _FakeG2P:
    """Stands in for ``misaki.en.G2P``: knows a few words and numbers, asks the fallback for the rest."""

    def __init__(self) -> None:
        self.fallback: Any = None
        self.inputs: list[str] = []
        self.lexicon = SimpleNamespace(get_NNP=lambda word: ("-".join(word.upper()), 3))

    def __call__(self, text: str) -> tuple[str, list[Any]]:
        self.inputs.append(text)
        out = []
        for word in text.split():
            if word in _NUMBERS or word in _WORDS:
                out.append(_NUMBERS.get(word) or _WORDS[word])
                continue
            if word.isalpha() and word.isupper() and len(word) <= 2:
                out.append(self.lexicon.get_NNP(word)[0])  # misaki spells short capitals itself
                continue
            phonemes, _ = self.fallback(SimpleNamespace(text=word))
            out.append(phonemes or "")
        return " ".join(p for p in out if p), []


def _subtokenize(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+|[^\w\s]|_", text)


def _fallback(*, british: bool = False) -> tuple[Fallback, _FakeG2P, _FakeLetterToSound]:
    g2p, lts = _FakeG2P(), _FakeLetterToSound()
    fallback = Fallback(g2p, lts, british=british, subtokenize=_subtokenize)  # ty: ignore[invalid-argument-type]
    g2p.fallback = fallback
    return fallback, g2p, lts


def _say(fallback: Fallback, text: str) -> tuple[str | None, int | None]:
    return fallback(SimpleNamespace(text=text))


# --------------------------------------------------------------------- pure helpers


def test_arpabet_maps_onto_the_american_and_british_alphabets() -> None:
    hello = ["HH", "AH0", "L", "OW1"]
    assert arpabet_to_misaki(hello, british=False) == "həlˈO"
    assert arpabet_to_misaki(hello, british=True) == "həlˈQ"
    assert arpabet_to_misaki(["B", "ER1", "D"], british=False) == "bˈɜɹd"
    assert arpabet_to_misaki(["B", "ER1", "D"], british=True) == "bˈɜːd"
    assert arpabet_to_misaki(["<unk>", "a", ""], british=False) == ""


def test_letter_chunks_fold_letters_and_split_words() -> None:
    assert letter_chunks("Ibáñez-Szczepański") == ["Ibanez", "Szczepanski"]
    assert letter_chunks("Tromsø") == ["Tromso"]
    assert letter_chunks("Straße") == ["Strasse"]
    assert letter_chunks("QuarkLine") == ["Quark", "Line"]
    assert letter_chunks("O'Neill's") == ["O'Neill's"]
    assert letter_chunks("--") == []
    assert letter_chunks("") == []


def test_letter_chunks_bound_run_length_and_count() -> None:
    # Defect: a run of 127 or more letters overflows the model's 128 input positions.
    chunks = letter_chunks("a" * 130)
    assert [len(chunk) for chunk in chunks] == [48, 48, 34]
    assert all(len(chunk) <= MAX_CHUNK_LETTERS for chunk in letter_chunks("x" * 5_000))
    # Defect: the number of chunks per token, and so its phonemes, was unbounded.
    assert len(letter_chunks("-".join(["word"] * 100))) == MAX_CHUNKS_PER_TOKEN
    assert len(letter_chunks("x" * 5_000)) == MAX_CHUNKS_PER_TOKEN


def test_limit_repeats_stops_decoding_loops_and_keeps_doubles() -> None:
    # "Llanfairpwllgwyngyll" decodes to ...G W IH NG repeated until the length cap.
    loop = ["L", "AE2", "N", "F", "EH1", "R", "P", "AH0", "L", *["G", "W", "IH2", "NG"] * 3, "G", "W", "IH0", "NG"]
    assert limit_repeats(loop) == ["L", "AE2", "N", "F", "EH1", "R", "P", "AH0", "L", *["G", "W", "IH2", "NG"] * 2]
    bonbon = ["B", "AA1", "N", "B", "AA2", "N"]
    assert limit_repeats(bonbon) == bonbon
    assert limit_repeats(["Z"] * 6) == ["Z", "Z"]
    mississippi = ["M", "IH2", "S", "IH0", "S", "IH1", "P", "IY0"]
    assert limit_repeats(mississippi) == mississippi


# --------------------------------------------------------------------- the hook, with stubbed models


def test_plain_out_of_lexicon_words_go_to_the_model() -> None:
    american, _, lts = _fallback()
    assert _say(american, "Zorvexa") == ("zɔɹvˈɛksə", 1)
    assert _say(american, "cat.") == ("kˈæt", 1)
    assert lts.calls == [["Zorvexa"], ["cat"]]
    british, _, _ = _fallback(british=True)
    assert _say(british, "cat") == ("kˈat", 1)
    # A hyphenated word is one token with one chunk per part.
    assert _say(american, "Zorvexa-cat") == ("zɔɹvˈɛksə kˈæt", 1)


def test_short_words_without_vowels_are_spelled() -> None:
    fallback, _, lts = _fallback()
    assert _say(fallback, "mg") == ("M-G", 3)
    assert _say(fallback, "km.") == ("K-M", 3)
    # As words of their own, Title case and a doubled last letter go to the model.
    assert _say(fallback, "Hmm") == ("hm", 1)
    assert _say(fallback, "Ms")[1] == 1
    assert lts.calls == [["Hmm"], ["Ms"]]


def test_tokens_with_symbols_are_split_and_read_again() -> None:
    fallback, g2p, _ = _fallback()
    assert _say(fallback, "5:30") == ("fˈIv θˈɜɹTi", 1)
    assert _say(fallback, "ops@quark.io") == ("ˈɑps æt kwˈɔɹk dˈɑt I-O", 1)
    assert g2p.inputs == ["5 30", "ops at quark dot IO"]


def test_decimals_keep_trailing_zeros() -> None:
    # Defect: "1:10.270" was read "one ten point two seven".
    fallback, g2p, _ = _fallback()
    phonemes, _ = _say(fallback, "1:10.270")
    assert g2p.inputs == ["1 10 point 2 7 0"]
    assert phonemes == "wˈʌn tˈɛn pˈYnt tˈu sˈɛvən zˈɪɹO"


@pytest.mark.parametrize(
    "url", ["https://example.com", "HTTPS://Example.COM", "Https://example.com", "git+ssh://example.com"]
)
def test_url_scheme_is_not_read_in_any_case(url: str) -> None:
    # Defect: the scheme was stripped only when lowercase.
    fallback, g2p, _ = _fallback()
    phonemes, rating = _say(fallback, url)
    assert g2p.inputs[0].lower() == "example dot com"
    assert (phonemes, rating) == ("ɪɡzˈæmpəl dˈɑt kˈɑm", 1)


@pytest.mark.parametrize("text", ["--", "’", "...", "", "—", "@@"])
def test_empty_and_symbol_only_tokens_stay_silent(text: str) -> None:
    fallback, g2p, lts = _fallback()
    assert _say(fallback, text) == (None, None)
    assert lts.calls == []
    assert g2p.inputs == []


def test_a_single_listed_symbol_is_said() -> None:
    fallback, _, _ = _fallback()
    assert _say(fallback, "=") == ("ˈikwəlz", 1)


def test_one_token_produces_a_bounded_phoneme_string() -> None:
    fallback, _, _ = _fallback()
    phonemes, _ = _say(fallback, ".".join(["cat"] * 2_000))
    assert phonemes is not None
    assert 0 < len(phonemes) <= MAX_TOKEN_PHONEMES
    assert not phonemes.endswith(" ")


def test_prefetch_reads_every_chunk_in_one_call_then_serves_from_it() -> None:
    fallback, g2p, lts = _fallback()
    fallback.prefetch(["Zorvexa visited ops@quark.io", "cat"])
    assert lts.calls == [["Zorvexa", "visited", "ops", "quark", "cat"]]
    # The real pass asks again token by token (the real model answers from its cache).
    g2p("Zorvexa visited ops@quark.io")
    assert lts.calls[1:] == [["Zorvexa"], ["visited"], ["ops"], ["quark"]]
    assert getattr(fallback._state, "collected", None) is None


def test_the_real_pass_reuses_the_collecting_pass_parse() -> None:
    g2p, lts = _FakeG2P(), _FakeLetterToSound()
    parsed: list[str] = []
    g2p.nlp = lambda text: parsed.append(text) or text  # ty: ignore[unresolved-attribute]
    fallback = Fallback(g2p, lts, british=False, subtokenize=_subtokenize)  # ty: ignore[invalid-argument-type]
    for _ in range(3):
        assert g2p.nlp("Zorvexa spoke.") == "Zorvexa spoke."  # ty: ignore[unresolved-attribute]
    assert parsed == ["Zorvexa spoke."]
    assert fallback.g2p is g2p


class _ParsingG2P(_FakeG2P):
    """Like misaki, parses every text it is given, nested calls included."""

    def __call__(self, text: str) -> tuple[str, list[Any]]:
        self.nlp(text)  # ty: ignore[unresolved-attribute]
        return super().__call__(text)


def test_split_tokens_do_not_push_paragraph_parses_out_of_the_cache() -> None:
    g2p, lts = _ParsingG2P(), _FakeLetterToSound()
    parsed: list[str] = []
    g2p.nlp = lambda text: parsed.append(text) or text  # ty: ignore[unresolved-attribute]
    fallback = Fallback(g2p, lts, british=False, subtokenize=_subtokenize)  # ty: ignore[invalid-argument-type]
    g2p.fallback = fallback
    # A full group of paragraphs, each with two split tokens that are parsed on their own.
    paragraphs = [f"cat {index}:31 cat{index}@example.com" for index in range(g2p_fallback.PARSE_CACHE_SIZE)]

    fallback.prefetch(paragraphs)
    for paragraph in paragraphs:
        g2p(paragraph)

    nested = [text for text in parsed if text not in paragraphs]
    assert len(set(nested)) > g2p_fallback.PARSE_CACHE_SIZE
    assert all(parsed.count(paragraph) == 1 for paragraph in paragraphs)


def test_reentry_depth_is_per_thread() -> None:
    # Defect: the re-entry counter was shared, so another thread inside a split
    # token made this thread's "5:30" skip the split and lose its digits.
    fallback, g2p, _ = _fallback()
    inside, release = threading.Event(), threading.Event()
    original = g2p.__call__

    def slow_g2p(text: str) -> tuple[str, list[Any]]:
        if text == "ops at quark dot IO":
            inside.set()
            assert release.wait(5)
        return original(text)

    fallback.g2p = slow_g2p
    results: dict[str, Any] = {}
    worker = threading.Thread(target=lambda: results.setdefault("a", _say(fallback, "ops@quark.io")))
    worker.start()
    assert inside.wait(5)
    results["b"] = _say(fallback, "5:30")
    release.set()
    worker.join(5)
    assert results["b"] == ("fˈIv θˈɜɹTi", 1)
    assert results["a"] == ("ˈɑps æt kwˈɔɹk dˈɑt I-O", 1)


# --------------------------------------------------------------------- LetterToSound with a tiny local BART

_VOCAB = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", *"abcdefghijklmnopqrstuvwxyz'", "K", "AE1", "T", "AH0"]


@pytest.fixture(scope="module")
def tiny_bart(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A mini-bart-g2p-shaped checkpoint: WordLevel character tokenizer, 128 positions, random weights."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import BartConfig, BartForConditionalGeneration, PreTrainedTokenizerFast

    directory = tmp_path_factory.mktemp("tiny_bart")
    special = {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>"}
    tokenizer = Tokenizer(models.WordLevel({t: i for i, t in enumerate(_VOCAB)}, special["unk_token"]))
    tokenizer.normalizer = normalizers.Lowercase()  # ty: ignore[invalid-assignment]
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="removed")  # ty: ignore[invalid-assignment]
    tokenizer.post_processor = processors.RobertaProcessing(("</s>", 2), ("<s>", 0))  # ty: ignore[invalid-assignment]
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, **special).save_pretrained(directory)
    config = BartConfig(
        vocab_size=len(_VOCAB), d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=128,
        pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2, forced_eos_token_id=2,
    )  # fmt: skip
    torch.manual_seed(0)
    model = BartForConditionalGeneration(config)
    # Always predict "K": decoding runs to the length cap, like a loop.
    with torch.no_grad():
        model.final_logits_bias[0, _VOCAB.index("K")] = 100.0
    model.save_pretrained(directory)
    return directory


def _count_generate(lts: LetterToSound) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    generate = lts._model.generate

    def counted(**kwargs: Any) -> Any:
        calls.append({"rows": kwargs["input_ids"].shape[0], "max_length": kwargs["max_length"]})
        return generate(**kwargs)

    lts._model.generate = counted  # ty: ignore[invalid-assignment]
    return calls


def test_letter_to_sound_batches_caps_and_caches(tiny_bart: Path) -> None:
    lts = LetterToSound(tiny_bart)
    calls = _count_generate(lts)

    out = lts.arpabet(["cat", "Zorvexa", "CAT"])

    # One model call for the two distinct chunks (the cache key is lowercase).
    assert calls == [{"rows": 2, "max_length": len("zorvexa") + 8}]
    # A run of "K" is capped at the chunk's letters plus six, then cut to two copies.
    assert out == [("K", "K"), ("K", "K"), ("K", "K")]
    assert lts.arpabet(["zorvexa"]) == [("K", "K")]
    assert len(calls) == 1


def test_letter_to_sound_reads_a_130_letter_run(tiny_bart: Path) -> None:
    # Defect: 130 letters in one run raised IndexError inside the model.
    lts = LetterToSound(tiny_bart)
    with pytest.raises(IndexError):
        lts.arpabet(["a" * 130])
    assert len(lts.arpabet(letter_chunks("a" * 130))) == 3


def test_letter_to_sound_cache_is_bounded(tiny_bart: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(g2p_fallback, "_CACHE_SIZE", 3)
    lts = LetterToSound(tiny_bart)
    calls = _count_generate(lts)
    assert len(lts.arpabet(["a", "b", "c", "d", "e"])) == 5
    assert len(lts._cache) == 3
    assert lts.arpabet(["e"]) == [("K", "K")]
    assert len(calls) == 1
