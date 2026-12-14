"""Regenerate the made-up voice note and handwritten-style photo in data/.

    uv run --frozen python make_fixtures.py --photo     # Pillow only, no server
    SIE_BASE_URL=http://localhost:8080 uv run --frozen python make_fixtures.py --voice

The voice is Kokoro-82M (Apache-2.0) through SIE's text-to-speech extract call. The photo is drawn
in Bradley Hand (macOS), DejaVu Sans Oblique or else Pillow's default font, each letter nudged and
tilted, on ruled paper, then blurred.
"""

from __future__ import annotations

import base64
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from sie_sdk import SIEClient

DATA = Path(__file__).resolve().parent / "data"
VOICE_TEXT = (
    "Hello, this is an order for tomorrow morning. Please send ten kilos of wheat flour, "
    "three litres of sunflower oil and two kilos of moong dal. Thank you."
)
VOICE = "bf_emma"
PHOTO_LINES = ["Order list", "Ponni rice - 10 kg", "Toor dal 2 kg", "Ghee 1 kg", "Milk 6 L", "Salt 2 kg"]
FONTS = (
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
)


def voice() -> None:
    with SIEClient() as client:
        result = client.extract("hexgrad/Kokoro-82M", {"text": VOICE_TEXT}, options={"voice": VOICE})
    (DATA / "voice-note.wav").write_bytes(base64.b64decode(result["data"]["audio"]))


def photo() -> None:
    font_path = next((path for path in FONTS if Path(path).is_file()), None)
    # Without either font Pillow's own font draws it: still a valid fixture, only less like handwriting.
    font = ImageFont.truetype(font_path, 44) if font_path else ImageFont.load_default(size=44)
    rng = random.Random(7)
    page = Image.new("RGB", (900, 60 + 80 * len(PHOTO_LINES)), (250, 248, 240))
    draw = ImageDraw.Draw(page)
    for y in range(100, page.height, 80):
        draw.line([(0, y), (page.width, y)], fill=(170, 190, 215), width=2)
    for row, line in enumerate(PHOTO_LINES):
        x, baseline = 60 + rng.randint(-8, 8), 40 + 80 * row
        for char in line:
            glyph = Image.new("RGBA", (70, 80), (0, 0, 0, 0))
            ImageDraw.Draw(glyph).text((10, 5), char, font=font, fill=(25, 35, 90, 255))
            glyph = glyph.rotate(rng.uniform(-6, 6), resample=Image.Resampling.BICUBIC)
            page.paste(glyph, (round(x), baseline + rng.randint(-3, 3)), glyph)
            x += font.getlength(char) + rng.uniform(-1, 2) + (10 if char == " " else 0)
    page.rotate(-1.5, expand=True, fillcolor=(250, 248, 240)).filter(ImageFilter.GaussianBlur(0.8)).save(
        DATA / "handwritten-order.png", optimize=True
    )


if __name__ == "__main__":
    steps = {"--photo": photo, "--voice": voice}
    if not sys.argv[1:] or not set(sys.argv[1:]) <= steps.keys():
        sys.exit(__doc__)
    for arg in sys.argv[1:]:
        steps[arg]()
