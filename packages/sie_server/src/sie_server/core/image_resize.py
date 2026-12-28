"""Resize images with the width first, whatever version of Pillow is installed.

Pillow 13 starts with the height when the height shrinks by more than twice as
much as the width. Each of the two passes rounds to whole pixel values, so the
order changes the pixels, and with them the vectors of an image encoder. Vectors
are compared with vectors stored earlier, so the order has to stay the same.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, cast

from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Iterable

_pillow_resize = Image.Image.resize


@functools.wraps(_pillow_resize)
def _resize_width_first(
    self: Image.Image,
    size: Iterable[int],
    resample: int | None = None,
    box: tuple[float, float, float, float] | None = None,
    reducing_gap: float | None = None,
) -> Image.Image:
    size = cast("tuple[int, int]", tuple(size))
    if (
        len(size) != 2
        or min(size) < 1
        or resample == Image.Resampling.NEAREST
        or self.mode in {"1", "P"}
        or (reducing_gap is not None and reducing_gap < 1)
    ):
        return _pillow_resize(self, size, resample, box, reducing_gap)
    if self.mode in {"LA", "RGBA"}:
        # Pillow converts the image and calls `resize` again; before 13 without the gap.
        return _pillow_resize(self, size, resample, box)

    width, height = size
    left, top, right, bottom = (0, 0, *self.size) if box is None else box
    same_width = width == self.width == right and left == 0
    if same_width or height >= self.height:
        # Pillow makes only one pass, or starts with the width.
        return _pillow_resize(self, size, resample, box, reducing_gap)

    if reducing_gap is not None:
        # The same first step as in Pillow, so that only the second one is split.
        by_x = int((right - left) / width / reducing_gap) or 1
        by_y = int((bottom - top) / height / reducing_gap) or 1
        if by_x > 1 or by_y > 1:
            filter_ = Image.Resampling.BICUBIC if resample is None else Image.Resampling(resample)
            x, y, x_end, y_end = self._get_safe_box((width, height), filter_, (left, top, right, bottom))
            reduced = self.reduce((by_x, by_y), box=(x, y, x_end, y_end))
            part = ((left - x) / by_x, (top - y) / by_y, (right - x) / by_x, (bottom - y) / by_y)
            return _resize_width_first(reduced, (width, height), resample, part)

    if self.height > 100 * self.width:
        # Pillow has always started with the height of so narrow an image.
        lower = _pillow_resize(self, (self.width, height), resample, (0, top, self.width, bottom))
        return _pillow_resize(lower, (width, height), resample, (left, 0, right, height))
    narrower = _pillow_resize(self, (width, self.height), resample, (left, 0, right, self.height))
    return _pillow_resize(narrower, (width, height), resample, (0, top, width, bottom))


def keep_width_first() -> None:
    """Give ``Image.resize`` the fixed order for the whole process, also inside libraries."""
    Image.Image.resize = _resize_width_first  # ty: ignore[invalid-assignment]
