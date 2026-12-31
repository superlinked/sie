"""The pixels of a resized image are the same with every version of Pillow."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest
import transformers
from open_clip.transform import image_transform
from PIL import Image
from sie_server.core.image_resize import keep_width_first
from sie_server.core.model_loader import _run_load_with_markers
from transformers import SiglipImageProcessor

_BILINEAR = Image.Resampling.BILINEAR
_BICUBIC = Image.Resampling.BICUBIC
_LANCZOS = Image.Resampling.LANCZOS

# transformers 5 has two: the plain name resizes with Torchvision, and Pillow has no part in it.
_PILLOW_PROCESSOR = getattr(transformers, "SiglipImageProcessorPil", SiglipImageProcessor)


@pytest.fixture(autouse=True)
def _restore_resize(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Image.Image, "resize", Image.Image.resize)


def _photo(width: int, height: int, mode: str = "RGB") -> Image.Image:
    y, x = np.mgrid[0:height, 0:width]
    channels = [
        ((x * a + y * b) // c + ((x // 7 + y // 5) % 2) * 90) % 256 for a, b, c in [(3, 1, 4), (1, 5, 3), (2, 7, 5)]
    ]
    return Image.fromarray(np.stack(channels, axis=-1).astype(np.uint8)).convert(mode)


def _digest(pixels: bytes) -> str:
    return hashlib.sha256(pixels).hexdigest()[:16]


# The digests were made with Pillow 12.3.0 and no change to its resize. Without
# the fixed order, Pillow 13 gives other pixels for all but the last six.
@pytest.mark.parametrize(
    ("source", "mode", "size", "resample", "box", "gap", "digest"),
    [
        ((480, 640), "RGB", (384, 384), _BICUBIC, None, None, "ee80adf77b6aa5f6"),
        ((480, 640), "RGB", (384, 384), _BICUBIC, (3.5, 7.25, 477.5, 630.25), None, "bfbefa94247904e2"),
        ((480, 640), "RGBA", (384, 384), _BICUBIC, None, None, "bca0c5118926ed37"),
        ((1170, 2532), "RGB", (224, 224), _BILINEAR, None, None, "9c0cf949f3bd020d"),
        ((612, 792), "RGB", (448, 448), _LANCZOS, None, None, "903cc22c8280d2fa"),
        ((1080, 2400), "RGB", (864, 1920), _LANCZOS, None, 3.0, "2d3878b999d56e82"),
        ((1080, 2400), "RGB", (216, 480), _BICUBIC, None, 2.0, "38e01051a65a1d30"),
        ((600, 2400), "RGBA", (100, 300), _BICUBIC, None, 2.0, "37f279bcf780ce71"),
        ((300, 2400), "RGB", (250, 300), _BICUBIC, None, 2.0, "4378a48cd595c4c5"),
        ((640, 480), "RGB", (384, 384), _BICUBIC, None, None, "2ff5d9279dc9834e"),
        ((300, 31000), "RGB", (384, 384), _BICUBIC, None, None, "9a3de400f6465a89"),
        ((1080, 2400), "RGB", (216, 480), None, (100.5, 200.25, 900.5, 2300.75), 2.0, "c903cd26dbeac3c8"),
        ((1080, 2400), "RGB", (216, 480), Image.Resampling.NEAREST, None, 2.0, "93d588615e0d9a64"),
        ((1080, 2400), "P", (216, 480), _BICUBIC, None, 2.0, "9bda9437b75dd7f5"),
        ((20, 2100), "RGB", (12, 2200), _BICUBIC, None, None, "b4ef92fb6ff1cd99"),
    ],
)
def test_a_resized_image_has_the_pixels_of_pillow_12(
    source: tuple[int, int],
    mode: str,
    size: tuple[int, int],
    resample: int | None,
    box: Any,
    gap: float | None,
    digest: str,
) -> None:
    keep_width_first()
    assert _digest(_photo(*source, mode).resize(size, resample, box, gap).tobytes()) == digest


@pytest.mark.parametrize("prepare", ["transformers", "open_clip"])
def test_a_loaded_model_gets_the_width_first_from_its_image_library(prepare: str) -> None:
    seen: list[np.ndarray] = []

    class Adapter:
        def load(self, device: str) -> None:
            photo = _photo(480, 640)
            if prepare == "transformers":
                processor = _PILLOW_PROCESSOR(
                    size={"height": 384, "width": 384}, resample=_BICUBIC, do_rescale=False, do_normalize=False
                )
                pixels = processor(images=photo, return_tensors="np")["pixel_values"][0].transpose(1, 2, 0)
            else:
                resize = image_transform(384, is_train=False, resize_mode="squash").transforms[0]
                pixels = np.asarray(resize(photo))
            seen.append(pixels.astype(np.uint8))

        def warmup(self) -> None:
            pass

    _run_load_with_markers("model", "cpu", Adapter())  # ty: ignore[invalid-argument-type]

    assert _digest(seen[0].tobytes()) == "ee80adf77b6aa5f6"


def test_the_fixed_order_is_installed_once() -> None:
    keep_width_first()
    once = Image.Image.resize
    keep_width_first()
    assert Image.Image.resize is once
