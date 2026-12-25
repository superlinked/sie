"""Plain letters for a decision model's text: the same words in the characters a tokenizer knows best.

``clean_text`` changes characters only. It has no word list and does not guess the language, and it returns text that
holds none of the following unchanged:

- characters that Unicode calls default ignorable, such as zero-width spaces and soft hyphens. The two joiners stay
  where Arabic, Indic and other scripts and emoji need them;
- styled letters and digits: full width, mathematical alphabets, circled and squared letters, small capitals;
- marks on Latin letters that no spelling uses. A text with several of them loses every mark on its Latin letters;
- Cyrillic and Greek letters that look like a Latin one, in a word that also has Latin letters, or in a text without
  any other Cyrillic or Greek letter;
- four or more single letters with the same kind of separator between them, which become words again.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# Unicode's Default_Ignorable_Code_Point.
_IGNORABLE = re.compile(
    r"[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164"
    r"\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufff8\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0000-\U000e0fff]"
)
_ZWNJ, _ZWJ = "\u200c", "\u200d"
_TEXT_STYLE, _EMOJI_STYLE, _KEYCAP, _BLACK_FLAG = "\ufe0e", "\ufe0f", "\u20e3", "\U0001f3f4"
# Scripts that spell with the two joiners.
_JOINING = frozenset(
    {
        *("ARABIC", "SYRIAC", "MANDAIC", "NKO", "MONGOLIAN", "DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA"),
        *("TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "SINHALA", "KHMER", "MYANMAR", "TIBETAN"),
    }
)
_STYLED = re.compile(
    r"[\uff10-\uff19\uff21-\uff3a\uff41-\uff5a\u2460-\u24ea\u2100-\u214f\U0001d400-\U0001d7ff\U0001f100-\U0001f189]"
)
_SQUARED = range(0x1F130, 0x1F18A)
# Small capitals; their writers take the Cyrillic letter for f.
_SMALL_CAPITALS = str.maketrans("ᴀʙᴄᴅᴇꜰɢʜɪᴊᴋʟᴍɴᴏᴘʀꜱᴛᴜᴠᴡʏᴢғ", "abcdefghijklmnoprstuvwyzf")
# The Cyrillic and Greek letters that Unicode's confusables list shows as one Latin letter, and kappa, tau and chi.
_LOOKALIKES = str.maketrans(
    "АВЕЅІЈКМНОРСТУХаеѕіјорсухһԁԛԝӏΑΒΕΖΗΙΚΜΝΟΡΤΥΧαικνορτυχЬϲᲃϹҽϜԌҺꙇϳͿӀϺσᲂϱϸԚᴦгѵѴѡшԜγүϒҮ",
    "ABESIJKMHOPCTYXaesijopcyxhdqwlABEZHIKMNOPTYXaikvoptuxbccCeFGhijJlMooppQrrvVwwWyyYY",
)
_LOOKALIKE = re.compile(f"[{''.join(map(chr, _LOOKALIKES))}]")
# Marks that a language writes on a Latin letter, with or without a single code point for the two.
_SPELLED_MARKS = frozenset(
    "\u0300\u0301\u0302\u0303\u0304\u0306\u0307\u0308\u0309\u030a\u030b\u030c\u030d\u030f\u0311\u031b\u0323\u0324"
    "\u0326\u0327\u0328\u0329\u032d\u0330\u0331\u0358"
)
_MAX_MARKS = 3
_WORD = re.compile(r"[^\W\d_]+")
_SINGLE_LETTER = re.compile(r"(?<![\w'\u2019])[^\W\d_](?![\w'\u2019])")
_SEPARATOR = re.compile(r"[\s.\-_*·|+~]{1,6}")
_MIN_SPACED = 4


@lru_cache(maxsize=4096)
def _script(char: str) -> str:
    return unicodedata.name(char, "").partition(" ")[0]


def _is_latin(char: str) -> bool:
    return char.isalpha() and _script(char) == "LATIN"


def _drop_ignorable(text: str) -> str:
    flag = -1

    def kept(match: re.Match[str]) -> str:
        nonlocal flag
        char, start = match[0], match.start()
        left, right = text[start - 1 : start], text[start + 1 : start + 2]
        if char in (_ZWNJ, _ZWJ) and left and _script(left) in _JOINING:
            return char if not right or right.isspace() or _script(right) in _JOINING else ""
        if char in (_ZWJ, _TEXT_STYLE, _EMOJI_STYLE) and left:
            emoji = unicodedata.category(left) in ("So", "Sk", "Sm", "Po", "Nd") or left in (_EMOJI_STYLE, _KEYCAP)
            return char if emoji else ""
        if "\U000e0020" <= char <= "\U000e007f":  # the letters of a regional flag
            if left == _BLACK_FLAG or flag == start - 1:
                flag = start
                return char
        return ""

    return _IGNORABLE.sub(kept, text)


def _plain(match: re.Match[str]) -> str:
    char = match[0]
    if ord(char) in _SQUARED:
        index = (ord(char) - _SQUARED.start) % 32
        return chr(ord("A") + index) if index < 26 else char
    flat = unicodedata.normalize("NFKC", char)
    return flat if len(flat) == 1 and flat.isalnum() else char


def _small_capitals(match: re.Match[str]) -> str:
    word = match[0]
    flat = word.translate(_SMALL_CAPITALS)
    return flat if len(word) > 1 and flat.isascii() else word


def _drop_marks(text: str) -> str:
    if not any(map(unicodedata.combining, text)):
        return text
    kept: list[str] = []
    dropped, marks, latin = 0, 0, False
    for char in unicodedata.normalize("NFC", text):
        if not unicodedata.combining(char):
            marks, latin = 0, _is_latin(char)
        else:
            marks += 1
            if marks > _MAX_MARKS or (latin and (marks > 1 or char not in _SPELLED_MARKS)):
                dropped += 1
                continue
        kept.append(char)
    if not dropped:
        return text
    if dropped < 3 or 20 * dropped < sum(map(str.isalpha, kept)):
        return "".join(kept)
    bare: list[str] = []
    letter = False
    for char in unicodedata.normalize("NFD", "".join(kept)):
        if not unicodedata.combining(char):
            latin, letter = _is_latin(char), char.isalpha()
        elif latin or (not letter and "\u0300" <= char <= "\u036f"):
            continue
        bare.append(char)
    return unicodedata.normalize("NFC", "".join(bare))


def _latin_word(word: str) -> str:
    letters: list[str] = []
    for old, new in zip(word, word.translate(_LOOKALIKES), strict=True):
        # A capital I also stands for a small l; after a small letter it is one.
        small_l = new == "I" and old != "I" and letters and letters[-1].islower()
        letters.append("l" if small_l else new)
    return "".join(letters)


def _replace_lookalikes(text: str) -> str:
    if not _LOOKALIKE.search(text):
        return text
    letters = set(filter(str.isalpha, text))
    latin = any(map(_is_latin, letters))
    other = any(ord(c) not in _LOOKALIKES and _script(c) in ("CYRILLIC", "GREEK", "COPTIC") for c in letters)

    def mixes(word: str) -> bool:
        return bool(_LOOKALIKE.search(word)) and any(map(_is_latin, word))

    mixed = any(mixes(word) for word in _WORD.findall(text))

    def replaced(match: re.Match[str]) -> str:
        word = match[0]
        if not _LOOKALIKE.search(word) or any(ord(c) not in _LOOKALIKES and not _is_latin(c) for c in word):
            return word
        # One such letter alone is a symbol, as in "TGF-α", unless the text mixes letters elsewhere.
        whole = latin and not other and (len(word) > 1 or mixed)
        return _latin_word(word) if whole or mixes(word) else word

    return _WORD.sub(replaced, text)


def _joined(letters: str, gaps: list[str]) -> str | None:
    """The words that single letters spell, or ``None``.

    The narrowest gap is inside a word; a wider one, a new line or a capital after a small letter ends it.
    """
    if len(letters) < _MIN_SPACED or len(set(letters.casefold())) < 3:
        return None
    if any(_script(char) not in ("LATIN", "CYRILLIC", "GREEK") for char in letters):
        return None
    inside, lines = min(map(len, gaps)), all("\n" in gap for gap in gaps)
    words = [letters[0]]
    for before, gap, char in zip(letters, gaps, letters[1:], strict=False):
        if "\n" in gap and not lines:
            words.append("\n")
        elif len(gap) > inside or (before.islower() and char.isupper()):
            words.append("\n" if "\n" in gap else " ")
        words.append(char)
    return "".join(words)


def _join_spaced(text: str) -> str:
    pieces: list[str] = []
    copied = 0
    starts: list[int] = []
    gaps: list[str] = []

    def finish() -> None:
        nonlocal copied
        word = _joined("".join(text[at] for at in starts), gaps) if len(starts) >= _MIN_SPACED else None
        if word is not None:
            pieces.extend((text[copied : starts[0]], word))
            copied = starts[-1] + 1

    for match in _SINGLE_LETTER.finditer(text):
        at = match.start()
        if starts:
            gap = text[starts[-1] + 1 : at] if at - starts[-1] <= 7 else ""
            if _SEPARATOR.fullmatch(gap):
                gaps.append(gap)
                starts.append(at)
                continue
            finish()
        starts, gaps = [at], []
    finish()
    return "".join((*pieces, text[copied:]))


def clean_text(text: str) -> str:
    """``text`` in plain letters; see the module's description for what changes."""
    if not text.isascii():
        text = _STYLED.sub(_plain, _drop_ignorable(text))
        text = _replace_lookalikes(_WORD.sub(_small_capitals, _drop_marks(text)))
    return _join_spaced(text)
