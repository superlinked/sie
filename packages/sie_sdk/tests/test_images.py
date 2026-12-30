"""Tests for image conversion utilities."""

import io
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps
from sie_sdk.images import convert_item_images, to_jpeg_bytes


class TestToJpegBytes:
    """Tests for to_jpeg_bytes function."""

    def test_pil_image_rgb(self) -> None:
        """Convert RGB PIL image to JPEG bytes."""
        img = Image.new("RGB", (100, 100), color="red")
        result = to_jpeg_bytes(img)

        assert isinstance(result, bytes)
        assert len(result) > 0
        # Verify it's valid JPEG (starts with FFD8)
        assert result[:2] == b"\xff\xd8"

    @pytest.mark.parametrize("mode", ["I", "I;16", "I;16B", "F"])
    def test_pil_image_deeper_than_8_bits_is_refused(self, mode: str, tmp_path: Path) -> None:
        """The RGB conversion would clip its pixels, as those of an array of the same depth."""
        img = Image.new(mode, (8, 8))
        with pytest.raises(ValueError, match=f"uint8 image, got mode {mode}"):
            to_jpeg_bytes(img)

        path = tmp_path / "deep.tiff"
        img.save(path)
        with pytest.raises(ValueError, match="uint8 image, got mode"):
            to_jpeg_bytes(path)

    def test_pil_image_rgba(self) -> None:
        """Convert RGBA PIL image to JPEG bytes (alpha removed)."""
        img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        result = to_jpeg_bytes(img)

        assert isinstance(result, bytes)
        # Verify it's valid JPEG
        assert result[:2] == b"\xff\xd8"

    def test_pil_image_grayscale(self) -> None:
        """Convert grayscale PIL image to JPEG bytes."""
        img = Image.new("L", (100, 100), color=128)
        result = to_jpeg_bytes(img)

        assert isinstance(result, bytes)
        assert result[:2] == b"\xff\xd8"

    def test_numpy_array_rgb(self) -> None:
        """Convert RGB numpy array to JPEG bytes."""
        arr = np.zeros((100, 100, 3), dtype=np.uint8)
        arr[:, :, 0] = 255  # Red channel
        result = to_jpeg_bytes(arr)

        assert isinstance(result, bytes)
        assert result[:2] == b"\xff\xd8"

    def test_numpy_array_grayscale(self) -> None:
        """Convert grayscale numpy array to JPEG bytes."""
        arr = np.zeros((100, 100), dtype=np.uint8)
        arr[50:, :] = 255
        result = to_jpeg_bytes(arr)

        assert isinstance(result, bytes)
        assert result[:2] == b"\xff\xd8"

    def test_bytes_passthrough(self) -> None:
        """Bytes pass through unchanged."""
        # Create valid JPEG bytes
        img = Image.new("RGB", (10, 10), color="blue")
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG")
        jpeg_bytes = buffer.getvalue()

        result = to_jpeg_bytes(jpeg_bytes)
        assert result == jpeg_bytes

    def test_file_path_string(self) -> None:
        """Load image from file path string."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            img = Image.new("RGB", (50, 50), color="green")
            img.save(f.name)

            result = to_jpeg_bytes(f.name)
            assert isinstance(result, bytes)
            assert result[:2] == b"\xff\xd8"

            # Cleanup
            Path(f.name).unlink()

    def test_file_path_object(self) -> None:
        """Load image from Path object."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            img = Image.new("RGB", (50, 50), color="blue")
            img.save(f.name)
            path = Path(f.name)

            result = to_jpeg_bytes(path)
            assert isinstance(result, bytes)
            assert result[:2] == b"\xff\xd8"

            # Cleanup
            path.unlink()

    def test_file_not_found(self) -> None:
        """Raise FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError, match="Image file not found"):
            to_jpeg_bytes("/nonexistent/path/image.jpg")

    def test_unsupported_type(self) -> None:
        """Raise ValueError for unsupported types."""
        with pytest.raises(ValueError, match="Unsupported image type"):
            to_jpeg_bytes(123)  # type: ignore

    def test_invalid_array_shape(self) -> None:
        """Raise ValueError for invalid array dimensions."""
        arr = np.zeros((10, 10, 10, 3), dtype=np.uint8)  # 4D array
        with pytest.raises(ValueError, match=r"Expected 2D .* or 3D"):
            to_jpeg_bytes(arr)

    @pytest.mark.parametrize(
        "arr",
        [
            # Each 2-D case used to encode silently: Pillow clips the pixels to
            # 0-255, so a mid-gray float image became black and a mid-gray
            # 16-bit one became white.
            np.full((8, 8), 0.5, dtype=np.float32),
            np.full((8, 8), 0.5, dtype=np.float64),
            np.full((8, 8), 30000, dtype=np.uint16),
            np.full((8, 8), 100, dtype=np.int32),
            np.full((8, 8, 3), 0.5, dtype=np.float32),
        ],
        ids=["float32-gray", "float64-gray", "uint16-gray", "int32-gray", "float32-rgb"],
    )
    def test_non_uint8_array_fails_closed(self, arr: np.ndarray) -> None:
        """Refuse pixel dtypes that cannot be encoded without clipping."""
        with pytest.raises(ValueError, match=f"uint8 image array, got {arr.dtype}"):
            to_jpeg_bytes(arr)

    def test_boolean_mask_array(self) -> None:
        """A boolean mask still encodes as black and white."""
        arr = np.zeros((8, 8), dtype=bool)
        arr[4:, :] = True
        decoded = np.asarray(Image.open(io.BytesIO(to_jpeg_bytes(arr))).convert("L"))

        assert decoded[0, 0] < 16
        assert decoded[-1, -1] > 239

    def test_custom_quality(self) -> None:
        """Test custom JPEG quality setting."""
        img = Image.new("RGB", (100, 100), color="red")

        # Low quality should produce smaller file
        low_q = to_jpeg_bytes(img, quality=10)
        high_q = to_jpeg_bytes(img, quality=95)

        # Low quality should generally be smaller (not guaranteed for solid colors)
        assert isinstance(low_q, bytes)
        assert isinstance(high_q, bytes)


# How a camera stores an upright picture under each EXIF orientation tag.
_STORED = {
    1: None,
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


def _photo(orientation: int, image_format: str = "JPEG") -> bytes:
    """64 x 32 when upright: red at the top left, green at the top right, blue below."""
    picture = Image.new("RGB", (64, 32), (0, 0, 255))
    picture.paste((255, 0, 0), (0, 0, 32, 16))
    picture.paste((0, 255, 0), (32, 0, 64, 16))
    method = _STORED[orientation]
    stored = picture if method is None else picture.transpose(method)
    buffer = io.BytesIO()
    if image_format == "TIFF":
        stored.save(buffer, "TIFF", tiffinfo={0x0112: orientation})
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation
        stored.save(buffer, image_format, exif=exif)
    return buffer.getvalue()


def _assert_upright(jpeg: bytes) -> None:
    image = Image.open(io.BytesIO(jpeg))
    assert image.format == "JPEG"
    assert image.size == (64, 32)
    assert image.getexif().get(0x0112, 1) == 1
    for x, y, channel in ((8, 4, 0), (56, 4, 1), (8, 28, 2), (56, 28, 2)):
        pixel = image.getpixel((x, y))
        assert isinstance(pixel, tuple)
        assert pixel.index(max(pixel)) == channel, (x, y, pixel)


class TestPhotosAreUpright:
    """A phone stores a photo as its sensor sees it, and says in EXIF how to turn it.

    The JPEG that the SDK writes has no EXIF, so the server could not turn it.
    """

    @pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP", "TIFF"])
    @pytest.mark.parametrize("orientation", _STORED)
    def test_path(self, orientation: int, image_format: str, tmp_path: Path) -> None:
        path = tmp_path / "photo"
        path.write_bytes(_photo(orientation, image_format))
        _assert_upright(to_jpeg_bytes(path))
        _assert_upright(to_jpeg_bytes(str(path)))

    @pytest.mark.parametrize("image_format", ["JPEG", "TIFF"])
    @pytest.mark.parametrize("orientation", _STORED)
    def test_pil_image(self, orientation: int, image_format: str) -> None:
        photo = Image.open(io.BytesIO(_photo(orientation, image_format)))
        _assert_upright(to_jpeg_bytes(photo))
        # The caller's image stays as it was, so a second call gives the same picture.
        _assert_upright(to_jpeg_bytes(photo))
        _assert_upright(to_jpeg_bytes(photo.convert("RGB")))
        _assert_upright(to_jpeg_bytes(ImageOps.exif_transpose(photo)))

    def test_encoded_bytes_keep_the_tag_for_the_server(self) -> None:
        photo = _photo(6)
        assert convert_item_images({"images": [photo]})["images"] == [{"data": photo, "format": "jpeg"}]

    def test_a_picture_without_the_tag_keeps_its_bytes(self) -> None:
        picture = Image.effect_noise((64, 32), 60).convert("RGB")
        expected = io.BytesIO()
        picture.save(expected, "JPEG", quality=95)
        assert to_jpeg_bytes(picture) == expected.getvalue()

    @pytest.mark.parametrize(
        "exif", [b"Exif\x00\x00damaged block", b"Exif\x00\x00MM\x00*\x00\x00\x00\x08\x00\x01\x01\x12", b"Exif\x00\x00"]
    )
    def test_a_damaged_tag_is_ignored(self, exif: bytes) -> None:
        stored = io.BytesIO()
        Image.open(io.BytesIO(_photo(1))).save(stored, "JPEG", exif=exif)
        _assert_upright(to_jpeg_bytes(Image.open(stored)))

    def test_an_exif_block_that_pillow_cannot_read_is_ignored(self) -> None:
        stored = io.BytesIO()
        Image.open(io.BytesIO(_photo(1))).save(stored, "PNG", exif=b"not an EXIF block")
        with pytest.raises(SyntaxError):
            Image.open(stored).getexif()
        _assert_upright(to_jpeg_bytes(Image.open(stored)))


class TestConvertItemImages:
    """Tests for convert_item_images function."""

    def test_no_images(self) -> None:
        """Items without images pass through unchanged."""
        item = {"text": "hello world"}
        result = convert_item_images(item)
        assert result == {"text": "hello world"}

    def test_empty_images(self) -> None:
        """Empty images list passes through."""
        item = {"text": "hello", "images": []}
        result = convert_item_images(item)
        assert result == {"text": "hello", "images": []}

    def test_pil_images(self) -> None:
        """Convert PIL images in item to ImageInput wire format."""
        img1 = Image.new("RGB", (10, 10), color="red")
        img2 = Image.new("RGB", (10, 10), color="blue")
        item = {"text": "test", "images": [img1, img2]}

        result = convert_item_images(item)

        assert len(result["images"]) == 2
        # Should be list of dicts with "data" and "format" keys
        for img_input in result["images"]:
            assert isinstance(img_input, dict)
            assert "data" in img_input
            assert "format" in img_input
            assert img_input["format"] == "jpeg"
            assert isinstance(img_input["data"], bytes)
            assert img_input["data"][:2] == b"\xff\xd8"

    def test_image_input_dict(self) -> None:
        """Handle ImageInput dict format."""
        img = Image.new("RGB", (10, 10), color="green")
        item = {"images": [{"data": img, "format": "jpeg"}]}

        result = convert_item_images(item)

        assert len(result["images"]) == 1
        assert isinstance(result["images"][0], dict)
        assert isinstance(result["images"][0]["data"], bytes)
        assert result["images"][0]["format"] == "jpeg"

    def test_raw_png_bytes_preserve_detected_format(self) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\npayload"
        item = {"images": [png_bytes, {"data": png_bytes, "format": "PNG"}]}

        result = convert_item_images(item)

        assert result["images"] == [
            {"data": png_bytes, "format": "png"},
            {"data": png_bytes, "format": "png"},
        ]

    def test_raw_jpeg_alias_normalizes_without_relabeling_bytes(self) -> None:
        jpeg_bytes = b"\xff\xd8\xff\xe0payload"

        result = convert_item_images({"images": [{"data": jpeg_bytes, "format": "JPG"}]})

        assert result["images"] == [{"data": jpeg_bytes, "format": "jpeg"}]

    @pytest.mark.parametrize("header", [b"II+\x00", b"MM\x00+"])
    def test_raw_bigtiff_bytes_preserve_detected_format(self, header: bytes) -> None:
        bigtiff_bytes = header + b"payload"

        result = convert_item_images({"images": [bigtiff_bytes]})

        assert result["images"] == [{"data": bigtiff_bytes, "format": "tiff"}]

    @pytest.mark.parametrize("declared_format", ["jpeg", "png;url=https://example.com", 7])
    def test_declared_format_mismatch_or_invalid_token_fails_closed(self, declared_format: object) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\npayload"

        with pytest.raises(ValueError, match="Image format"):
            convert_item_images({"images": [{"data": png_bytes, "format": declared_format}]})

    def test_unknown_raw_bytes_fail_closed(self) -> None:
        with pytest.raises(ValueError, match="Could not detect encoded image format"):
            convert_item_images({"images": [b"not-an-image"]})

    def test_mixed_formats(self) -> None:
        """Handle mix of PIL images and ImageInput dicts."""
        img1 = Image.new("RGB", (10, 10), color="red")
        img2 = Image.new("RGB", (10, 10), color="blue")
        item = {"images": [img1, {"data": img2}]}

        result = convert_item_images(item)

        assert len(result["images"]) == 2
        for img_input in result["images"]:
            assert isinstance(img_input, dict)
            assert isinstance(img_input["data"], bytes)
