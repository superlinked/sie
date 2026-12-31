"""Tests for the shared image decoder ``decode_image``.

``decode_image`` is the single seam every user-input ``PIL.Image.open`` routes
through. Valid base64 that is NOT decodable image bytes used to raise PIL's
``UnidentifiedImageError`` (an ``OSError`` subclass), which missed the
``ValueError`` -> 400 INVALID_INPUT mapping and surfaced as a 500
``INFERENCE_ERROR`` leaking a ``BytesIO`` repr. The helper must raise a typed
``InvalidMediaError`` whose message names the offending field in the same
JSON-path style msgspec uses for corrupt base64
("Invalid base64 encoded string - at `$.items[0].images[0].data`").
"""

import base64
import io
import struct
import zlib
from collections.abc import Callable

import pytest
from PIL import Image as PILImage
from PIL import ImageCms, ImageOps, PngImagePlugin
from sie_server.types.inputs import InvalidMediaError, decode_image, image_data_uri, upright_image_bytes

_NOT_AN_IMAGE = b"valid base64 decoded to these bytes, but they are not an image"


def _image_bytes(mode: str, size: tuple[int, int], image_format: str) -> bytes:
    buf = io.BytesIO()
    PILImage.new(mode, size).save(buf, format=image_format)
    return buf.getvalue()


def _png_bytes(mode: str, size: tuple[int, int] = (7, 5)) -> bytes:
    return _image_bytes(mode, size, "PNG")


def _avif_with_empty_pixels() -> bytes:
    data = _image_bytes("RGB", (16, 16), "AVIF")
    pixels = data.index(b"mdat") + 4
    return data[:pixels] + bytes(len(data) - pixels)


def _dds_with_unknown_pixel_format() -> bytes:
    data = _image_bytes("RGB", (16, 16), "DDS")
    return data[:80] + struct.pack("<I", 0) + data[84:]


def _png_with_transparency_but_no_palette() -> bytes:
    def chunk(name: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))

    header = struct.pack(">IIBBBBB", 2, 2, 8, 3, 0, 0, 0)
    pixels = zlib.compress(b"\x00\x00\x01" * 2)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"tRNS", b"\xff\x00")
        + chunk(b"IDAT", pixels)
        + chunk(b"IEND", b"")
    )


def _bmp_of_size(width: int, height: int) -> bytes:
    data = _image_bytes("RGB", (16, 16), "BMP")
    return data[:18] + struct.pack("<ii", width, height) + data[26:]


class TestDecodeImageAccepts:
    """Decodable payloads come back as RGB PIL images."""

    def test_rgb_passthrough_preserves_size(self) -> None:
        img = decode_image({"data": _png_bytes("RGB", (7, 5))})
        assert img.mode == "RGB"
        assert img.size == (7, 5)

    def test_converts_grayscale_to_rgb(self) -> None:
        img = decode_image({"data": _png_bytes("L", (4, 9))})
        assert img.mode == "RGB"
        assert img.size == (4, 9)

    def test_converts_rgba_to_rgb(self) -> None:
        img = decode_image({"data": _png_bytes("RGBA", (3, 3))})
        assert img.mode == "RGB"


class TestDecodeImageRejectsUndecodable:
    """Non-image bytes raise InvalidMediaError (-> 400), never an OSError 500."""

    def test_non_image_bytes_raise_invalid_media(self) -> None:
        with pytest.raises(InvalidMediaError, match="image data is not a decodable image"):
            decode_image({"data": _NOT_AN_IMAGE})

    def test_message_has_wildcard_json_path_without_indices(self) -> None:
        with pytest.raises(InvalidMediaError, match=r"at `\$\.items\[\*\]\.images\[\*\]\.data`"):
            decode_image({"data": _NOT_AN_IMAGE})

    def test_message_names_item_and_image_index_when_known(self) -> None:
        with pytest.raises(InvalidMediaError, match=r"at `\$\.items\[2\]\.images\[1\]\.data`"):
            decode_image({"data": _NOT_AN_IMAGE}, item_index=2, image_index=1)

    def test_message_never_leaks_a_bytesio_repr(self) -> None:
        with pytest.raises(InvalidMediaError) as excinfo:
            decode_image({"data": _NOT_AN_IMAGE}, item_index=0, image_index=0)
        assert "BytesIO" not in str(excinfo.value)

    def test_truncated_image_bytes_raise_invalid_media(self) -> None:
        # A valid header with the tail cut off decodes lazily in PIL; the
        # eager load() must surface it as the same typed error.
        truncated = _png_bytes("RGB", (32, 32))[:40]
        with pytest.raises(InvalidMediaError, match="not a decodable image"):
            decode_image({"data": truncated})

    @pytest.mark.parametrize(
        ("damaged", "pillow_error"),
        [
            pytest.param(_avif_with_empty_pixels, RuntimeError, id="avif"),
            pytest.param(_dds_with_unknown_pixel_format, NotImplementedError, id="dds"),
            # Pillow raises it in the conversion to RGB, not while it decodes.
            pytest.param(_png_with_transparency_but_no_palette, AssertionError, id="png-without-palette"),
        ],
    )
    def test_any_pillow_error_for_damaged_data_raises_invalid_media(
        self, damaged: Callable[[], bytes], pillow_error: type[Exception]
    ) -> None:
        with pytest.raises(InvalidMediaError, match="image data is not a decodable image") as excinfo:
            decode_image({"data": damaged()})
        assert type(excinfo.value.__cause__) is pillow_error

    def test_picture_above_the_pixel_limit_says_so(self) -> None:
        with pytest.raises(InvalidMediaError, match=r"image data has too many pixels - at `\$\.items\[0\]"):
            decode_image({"data": _bmp_of_size(20000, 20000)}, item_index=0, image_index=0)

    @pytest.mark.parametrize(
        "shortage", [MemoryError(), RuntimeError("Failed to decode frame 0: Out of memory")], ids=["python", "avif"]
    )
    def test_memory_shortage_is_not_the_pictures_fault(
        self, monkeypatch: pytest.MonkeyPatch, shortage: Exception
    ) -> None:
        def no_memory(*_args: object) -> None:
            raise shortage

        monkeypatch.setattr(PILImage, "open", no_memory)
        with pytest.raises(type(shortage)) as excinfo:
            decode_image({"data": _png_bytes("RGB")})
        assert excinfo.value is shortage

    def test_error_is_a_value_error(self) -> None:
        """ValueError subclassing is what routes it to HTTP 400 INVALID_INPUT."""
        assert issubclass(InvalidMediaError, ValueError)


class TestDecodeImageRejectsNonBytes:
    """The media_bytes contract still applies before any PIL decode."""

    def test_str_data_is_rejected(self) -> None:
        with pytest.raises(InvalidMediaError, match="image data must be bytes, got str"):
            decode_image({"data": "aGVsbG8="})

    def test_missing_data_is_rejected(self) -> None:
        with pytest.raises(InvalidMediaError):
            decode_image({})


# How a camera stores an upright picture under each EXIF orientation tag.
_STORED = {
    1: None,
    2: PILImage.Transpose.FLIP_LEFT_RIGHT,
    3: PILImage.Transpose.ROTATE_180,
    4: PILImage.Transpose.FLIP_TOP_BOTTOM,
    5: PILImage.Transpose.TRANSPOSE,
    6: PILImage.Transpose.ROTATE_90,
    7: PILImage.Transpose.TRANSVERSE,
    8: PILImage.Transpose.ROTATE_270,
}


def _upright_picture() -> PILImage.Image:
    """64 x 32: red at the top left, green at the top right, blue below."""
    picture = PILImage.new("RGB", (64, 32), (0, 0, 255))
    picture.paste((255, 0, 0), (0, 0, 32, 16))
    picture.paste((0, 255, 0), (32, 0, 64, 16))
    return picture


def _photo(orientation: int, image_format: str = "JPEG") -> bytes:
    picture = _upright_picture()
    method = _STORED[orientation]
    stored = picture if method is None else picture.transpose(method)
    buf = io.BytesIO()
    if image_format == "TIFF":
        stored.save(buf, "TIFF", tiffinfo={0x0112: orientation})
    else:
        exif = PILImage.Exif()
        exif[0x0112] = orientation
        stored.save(buf, image_format, exif=exif)
    return buf.getvalue()


_XMP_ORIENTATION_6 = (
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    b'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/></rdf:RDF></x:xmpmeta>'
)


def _photos_with_the_tag_elsewhere() -> dict[str, bytes]:
    """Photos with orientation 6 whose tag is not in a plain EXIF block."""
    stored = _upright_picture().transpose(_STORED[6])
    exif = PILImage.Exif()
    exif[0x0112] = 6
    raw = exif.tobytes()
    profile = PngImagePlugin.PngInfo()
    profile.add_text("Raw profile type exif", f"\nexif\n{len(raw):8}\n{raw.hex()}\n", zip=True)
    xmp = PngImagePlugin.PngInfo()
    xmp.add_itxt("XML:com.adobe.xmp", _XMP_ORIENTATION_6.decode(), zip=True)
    photos = {}
    for name, image_format, options in (
        ("JPEG with XMP", "JPEG", {"xmp": _XMP_ORIENTATION_6}),
        ("WebP with XMP", "WEBP", {"xmp": _XMP_ORIENTATION_6}),
        ("PNG with a raw profile", "PNG", {"pnginfo": profile}),
        ("PNG with compressed XMP", "PNG", {"pnginfo": xmp}),
    ):
        buf = io.BytesIO()
        stored.save(buf, image_format, **options)
        photos[name] = buf.getvalue()

    camera = PILImage.Exif()
    camera[0x010F] = "a camera"
    buf = io.BytesIO()
    stored.save(buf, "PNG", exif=camera)
    data = buf.getvalue()
    chunk = b"iTXt" + b"XML:com.adobe.xmp" + bytes(5) + _XMP_ORIENTATION_6
    late = (len(chunk) - 4).to_bytes(4, "big") + chunk + zlib.crc32(chunk).to_bytes(4, "big")
    end = data.rindex(b"IEND") - 4
    photos["PNG with XMP after the pixels"] = data[:end] + late + data[end:]
    return photos


def _png_with_unreadable_exif() -> bytes:
    buf = io.BytesIO()
    _upright_picture().save(buf, "PNG")
    data = buf.getvalue()
    chunk = b"eXIf" + b"not an EXIF block"
    header_end = data.index(b"IDAT") - 4
    exif = (len(chunk) - 4).to_bytes(4, "big") + chunk + zlib.crc32(chunk).to_bytes(4, "big")
    return data[:header_end] + exif + data[header_end:]


def _assert_upright(image: PILImage.Image) -> None:
    assert image.size == (64, 32)
    for x, y, channel in ((8, 4, 0), (56, 4, 1), (8, 28, 2), (56, 28, 2)):
        pixel = image.convert("RGB").getpixel((x, y))
        assert isinstance(pixel, tuple)
        assert pixel.index(max(pixel)) == channel, (x, y, pixel)


class TestPhotosAreUpright:
    """A phone stores a photo as its sensor sees it, and says in EXIF how to turn it."""

    @pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP", "AVIF", "TIFF"])
    @pytest.mark.parametrize("orientation", _STORED)
    def test_decode_image(self, orientation: int, image_format: str) -> None:
        image = decode_image({"data": _photo(orientation, image_format)})
        _assert_upright(image)
        # A processor that looks at the tag itself must not turn the photo again.
        _assert_upright(ImageOps.exif_transpose(image))

    @pytest.mark.parametrize(
        "photo", [pytest.param(data, id=name) for name, data in _photos_with_the_tag_elsewhere().items()]
    )
    def test_the_tag_is_found_outside_of_an_exif_block(self, photo: bytes) -> None:
        decoded = decode_image({"data": photo})
        _assert_upright(decoded)
        _assert_upright(ImageOps.exif_transpose(decoded))
        upright = PILImage.open(io.BytesIO(upright_image_bytes(photo)))
        _assert_upright(upright)
        _assert_upright(ImageOps.exif_transpose(upright))

    def test_a_tiff_is_left_to_the_engine(self) -> None:
        # Pillow turns a TIFF itself when it loads the pixels, but keeps the tag until then.
        photo = _photo(6, "TIFF")
        assert upright_image_bytes(photo) is photo

    def test_a_jpeg_keeps_a_high_quality(self) -> None:
        expected = io.BytesIO()
        _upright_picture().save(expected, "JPEG", quality=95)
        upright = PILImage.open(io.BytesIO(upright_image_bytes(_photo(6))))
        assert upright.quantization == PILImage.open(expected).quantization

    def test_the_first_picture_of_a_photo_with_two_is_sent(self) -> None:
        exif = PILImage.Exif()
        exif[0x0112] = 6
        stored = _upright_picture().transpose(_STORED[6])
        buf = io.BytesIO()
        stored.save(buf, "MPO", save_all=True, append_images=[PILImage.new("RGB", (8, 8))], exif=exif)
        assert PILImage.open(buf).format == "MPO"

        upright = PILImage.open(io.BytesIO(upright_image_bytes(buf.getvalue())))

        assert upright.format == "JPEG"
        _assert_upright(upright)

    @pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP", "AVIF"])
    def test_the_colour_profile_is_kept(self, image_format: str) -> None:
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        exif = PILImage.Exif()
        exif[0x0112] = 6
        buf = io.BytesIO()
        _upright_picture().save(buf, image_format, exif=exif, icc_profile=profile)

        upright = PILImage.open(io.BytesIO(upright_image_bytes(buf.getvalue())))

        assert upright.size == (32, 64)
        assert upright.info["icc_profile"] == profile

    @pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP", "AVIF"])
    @pytest.mark.parametrize("orientation", _STORED)
    def test_bytes_for_an_engine_carry_no_turn(self, orientation: int, image_format: str) -> None:
        photo = _photo(orientation, image_format)
        upright = upright_image_bytes(photo)
        image = PILImage.open(io.BytesIO(upright))
        _assert_upright(image)
        assert image.format == image_format
        assert image.getexif().get(0x0112, 1) == 1
        if orientation == 1:
            assert upright is photo

    @pytest.mark.parametrize("image_format", ["jpeg", "png", "webp", "avif"])
    def test_image_data_uri(self, image_format: str) -> None:
        uri = image_data_uri({"data": _photo(6, image_format.upper()), "format": image_format})
        header, _, payload = uri.partition(",")
        assert header == f"data:image/{image_format};base64"
        _assert_upright(PILImage.open(io.BytesIO(base64.b64decode(payload))))

    @pytest.mark.parametrize(
        "exif", [b"Exif\x00\x00damaged block", b"Exif\x00\x00MM\x00*\x00\x00\x00\x08\x00\x01\x01\x12", b"Exif\x00\x00"]
    )
    def test_a_damaged_tag_is_ignored(self, exif: bytes) -> None:
        buf = io.BytesIO()
        _upright_picture().save(buf, "JPEG", exif=exif)
        photo = buf.getvalue()
        _assert_upright(decode_image({"data": photo}))
        assert upright_image_bytes(photo) is photo

    def test_an_exif_block_that_pillow_cannot_read_is_ignored(self) -> None:
        photo = _png_with_unreadable_exif()
        with pytest.raises(SyntaxError):
            PILImage.open(io.BytesIO(photo)).getexif()
        _assert_upright(decode_image({"data": photo}))
        assert upright_image_bytes(photo) is photo

    @pytest.mark.parametrize(
        "data", [b"", b"%PDF-1.7", _NOT_AN_IMAGE, *(_photo(6, name)[:-60] for name in ("JPEG", "PNG", "WEBP", "AVIF"))]
    )
    def test_bytes_that_do_not_decode_are_left_to_the_engine(self, data: bytes) -> None:
        assert upright_image_bytes(data) is data

    def test_an_avif_with_damaged_pixels_is_left_to_the_engine(self) -> None:
        photo = _photo(6, "AVIF")
        pixels = photo.index(b"mdat") + 4
        damaged = photo[:pixels] + bytes(len(photo) - pixels)
        with pytest.raises(RuntimeError):
            PILImage.open(io.BytesIO(damaged)).load()
        assert upright_image_bytes(damaged) is damaged
