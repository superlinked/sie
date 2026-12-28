# ruff: noqa: RUF001 - the look-alikes are what these tests are about
import sys
import unicodedata

import pytest
from sie_server.adapters.decision.text_cleanup import clean_text


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Nothing to do here: a, b, c or A/B/C/D, U.S. and 3.14.",
        "naïve café, São Paulo, Dvořák, piñata, C'est l'été, İstanbul'da ışık",
        "Tiếng Việt có dấu: ấ, ẩ, ậ, ờ",
        "ọ̀rẹ́ mi",
        "Kwak\u0313wala, sam\u0307skr\u0325ta, o\u030d\u0358, \u025b\u0331\u0308",
        "Привет, как дела? Это рука.",
        "Γειά σου Κόσμε, τι κάνεις;",
        "қазақ тілі, ғылым",
        "TGF-α and β-blockers, σ = 2",
        "TGF-α alone",
        "OK, хорошо",
        "Не Ваш AirTag",
        "Widget για iOS",
        "The word мир means peace, and гора за горой",
        "Mix рок and мир",
        "नमस्ते दुनिया क्\u200dया",
        "\u0959\u0924\u094d\u092e",
        "می\u200cخواهم بروم",
        "👩\u200d👩\u200d👧 ❤\ufe0f 1\ufe0f\u20e3 🏴\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f",
        "🏴\u200d☠\ufe0f 🏳\ufe0f\u200d🌈 👩🏽\u200d🚀 🙂\u200d↔\ufe0f ‼\ufe0f",
        "½ cup, x² + y², № 5, ™ ﬁ, 2020①, ℵ",
        "a + b + c + d = 10 | A | B | C | D |",
        "x y z, a b a b, א ב ג ד",
        "\u182c\u180b\u1820\u180e\u1820 \u182d\u180b\u180e\u1820",
        "بِسْمِ ٱللّٰهِ, שָׁ\u0596\u05bd",
    ],
)
def test_usual_text_stays_as_it_is(text):
    assert clean_text(text) == text


@pytest.mark.parametrize(
    "word", ["क्\u200d", "ക്\u200d", "ක්\u200d", "می\u200c", "ه\u200d", "\u182c\u180b", "\u182d\u180e"]
)
@pytest.mark.parametrize("after", ["", " ", ".", ",", "?", ")", "”", "-", "/", "।", "،", "19", "👩"])
def test_a_joiner_stays_at_the_end_of_a_word(word, after):
    assert clean_text(f"({word}{after}") == f"({word}{after}"


@pytest.mark.parametrize(
    ("text", "plain"),
    [
        ("w\u200bo\u2060r\u00add\ufeffs", "words"),
        ("one\u200d two\U000e0067 4\u200d2\ufe0f", "one two 42"),
        ("می\u200c\u200cخواهم", "می\u200cخواهم"),
        ("a\u180eb ع\u200da", "ab عa"),
        ("ｆｕｌｌ ｗｉｄｔｈ １２", "full width 12"),
        ("𝐛𝐨𝐥𝐝 𝓼𝓬𝓻𝓲𝓹𝓽 ⓒⓘⓡⓒⓛⓔ 🅂🅀🅄🄰🅁🄴", "bold script circle SQUARE"),
        ("🅂\ufe0f🅀\u200d🅄🄰🅁🄴", "SQUARE"),
        ("ᴡᴏʀᴋɪɴɢ ғʀᴏᴍ ʜᴏᴍᴇ", "working from home"),
        ("ᴡᴏʀᴋіɴɢ", "working"),
        ("ᴡ ᴏ ʀ ᴅ ꜱ", "words"),
        ("c\u0334r\u0335o\u0336s\u0337s\u0338e\u0334d", "crossed"),
        ("a\u0334e\u0335i\u0336 the\u0300 cafe\u0301", "aei the cafe"),
        ("one odd lette\u0334r in an ordinary café", "one odd letter in an ordinary café"),
        ("a\u0300\u0301\u0302\u0303 \u05d0" + 5 * "\u05b4", "à\u0301\u0302 \u05d0" + 4 * "\u05b4"),
        ("a Cyrillіc lеttеr", "a Cyrillic letter"),
        ("Нello, а nice day", "Hello, a nice day"),
        ("aІІ, fіӀІ, ІІ", "all, fill, II"),
        ("сосо with other wоrds", "coco with other words"),
        ("w о r d s", "words"),
        ("Использовать ВооtP, Ваш сахар", "Использовать BootP, Ваш сахар"),
        ("h e l l o there", "hello there"),
        ("h.e.l.l.o", "hello"),
        ("n i c e   d a y", "nice day"),
        ("N I C E\nDay", "NICE\nDay"),
        ("n\ni\nc\ne", "nice"),
        ("N i c e D a y", "Nice Day"),
        ("𝐡 𝐞 𝐥 𝐥 𝐨", "hello"),
    ],
)
def test_changed_letters_become_plain(text, plain):
    assert clean_text(text) == plain
    assert clean_text(plain) == plain


def test_every_default_ignorable_character_goes():
    ranges = (
        *((0xAD, 0xAD), (0x34F, 0x34F), (0x61C, 0x61C), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F)),
        *((0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF)),
        *((0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF)),
    )
    for char in (chr(code) for start, end in ranges for code in range(start, end + 1)):
        assert clean_text(f"wo{char}rd") == "word", hex(ord(char))


@pytest.mark.parametrize(
    "unit", ["\U000e0068\U000e0069", "\U000e0067\U000e007f", "\u180b", "\u180b\u200d", "\ufe0f\u200d"]
)
@pytest.mark.parametrize(
    ("left", "kept"),
    [("", 0), ("a", 0), ("1", 0), ("я", 0), ("ع", 1), ("क्", 1), ("\u1820", 2), ("👩", 2), ("👋🏻", 1), ("🏴", 2)],
)
@pytest.mark.parametrize("right", ["", " b", "b", "ع", "\u1820", "👩"])
def test_a_run_of_ignorable_characters_does_not_stay(left, kept, unit, right):
    text = clean_text(left + 20 * unit + right)
    assert (text[: len(left)], text[len(text) - len(right) :]) == (left, right)
    assert len(text) <= len(left) + kept + len(right)
    assert clean_text(text) == text


@pytest.mark.parametrize("tags", ["gbsc", "gbsctx\x7f", "ustx\x7f", "\x7f", "gbsct"])
def test_tag_characters_stay_only_in_a_known_flag(tags):
    hidden = "".join(chr(0xE0000 + ord(char)) for char in tags)
    assert clean_text(f"🏴{hidden} a") == "🏴 a"


@pytest.mark.parametrize(("left", "kept"), [("o", 0), ("1", 8), ("я", 8), ("ع", 9), ("क्", 9), ("👩", 9)])
@pytest.mark.parametrize("mark", ["\u064b", "\u094d", "\u0336"])
def test_marks_between_ignorable_characters_count_together(left, kept, mark):
    text = clean_text(left + 20 * f"\u200d{mark}\u200c{mark}" + " b")
    assert text.startswith(left)
    assert text.endswith(" b")
    assert len(text) <= len(left) + kept + 2
    assert clean_text(text) == text


def test_characters_after_a_complete_flag_go():
    flag = "🏴" + "".join(chr(0xE0000 + ord(char)) for char in "gbwls\x7f")
    assert clean_text(flag + "\U000e0068\u200b\U000e0069" + flag) == flag + flag


def test_a_struck_through_text_loses_every_mark():
    text = clean_text("".join(char + "\u0336" for char in "Où êtes-vous, déjà 2 fois?"))
    assert text == unicodedata.normalize("NFC", text) == "Ou etes-vous, deja 2 fois?"


def test_a_few_odd_marks_in_a_long_text_leave_its_accents():
    text = 3 * "an o\u0334dd letter in a long and usual text about a café, " + "which goes on for a while"
    assert clean_text(text) == text.replace("\u0334", "")


def test_marks_of_other_scripts_stay_beside_struck_through_latin():
    assert clean_text("n\u0336o\u0336n\u0336e\u0336 हिन्दी هَذَا") == "none हिन्दी هَذَا"


@pytest.mark.parametrize(
    "unit", ["a\u200b", "a\u0334", "\u0430b ", "a b c d ", "🏴\U000e0067", "𝐚", "\u0430b", "a.", "а "]
)
def test_work_grows_with_the_length_only(unit):
    def calls(length):
        count = 0

        def profile(frame, event, argument):
            nonlocal count
            count += event in ("call", "c_call")

        text = (unit * length)[:length]
        sys.setprofile(profile)
        try:
            clean_text(text)
        finally:
            sys.setprofile(None)
        return count

    calls(64)
    assert calls(8000) <= 2.2 * calls(4000) + 100


def test_long_runs_of_separators_stay():
    text = "a" + " . " * 20_000 + "b"
    assert clean_text(text) == text
