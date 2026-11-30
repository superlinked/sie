import sys
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from sie_sdk.images import to_jpeg_bytes

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wine_picture_detection.textract import flatten_transparency

SIZE = (64, 32)
TEXT_BOX = (20, 10, 44, 22)
BACKGROUND_PIXEL = (2, 2)
TEXT_PIXEL = (32, 16)
WHITE_MIN = 230
DARK_MAX = 25


def _rgba_label() -> Image.Image:
    image = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle(TEXT_BOX, fill=(0, 0, 0, 255))
    return image


def _la_label() -> Image.Image:
    image = Image.new("LA", SIZE, (0, 0))
    ImageDraw.Draw(image).rectangle(TEXT_BOX, fill=(0, 255))
    return image


def _palette_label() -> Image.Image:
    image = Image.new("P", SIZE, 0)
    image.putpalette([0, 0, 0] * 256)
    ImageDraw.Draw(image).rectangle(TEXT_BOX, fill=1)
    image.info["transparency"] = 0
    return image


def _as_sent(image: Image.Image) -> Image.Image:
    return Image.open(BytesIO(to_jpeg_bytes(image))).convert("L")


@pytest.mark.parametrize("make_label", [_rgba_label, _la_label, _palette_label])
def test_transparent_label_keeps_contrast(make_label: Callable[[], Image.Image]) -> None:
    sent = _as_sent(flatten_transparency(make_label()))

    assert sent.getpixel(BACKGROUND_PIXEL) > WHITE_MIN
    assert sent.getpixel(TEXT_PIXEL) < DARK_MAX


def test_transparent_label_without_flattening_is_all_black() -> None:
    assert _as_sent(_rgba_label()).getextrema()[1] < DARK_MAX


def test_opaque_rgb_image_is_unchanged() -> None:
    image = Image.new("RGB", SIZE, (200, 180, 160))

    assert flatten_transparency(image) is image
