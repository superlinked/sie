import io
import struct
from collections.abc import Callable
from typing import Any

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from sie_mcp import ocr_routing
from sie_mcp.ocr_routing import DocsToMarkdownError
from sie_sdk import RequestError, SIEError
from sie_sdk.images import to_jpeg_bytes


class _RoutingFakeClient:
    """Distinguishes Docling (dict item) from VL-OCR (list of items) calls.

    Docling calls return ``{"data": <docling_payload>}``; VL-OCR batch calls return
    a ``list[ExtractResult]`` with one ``entities`` list per page item (in order).
    Set ``vl_error`` to make the VL-OCR batch call raise (simulating a cluster fault).
    """

    def __init__(
        self,
        *,
        docling: Any = None,
        docling_error: dict[str, str] | None = None,
        vl_pages: list[list[dict[str, Any]]] | None = None,
        vl_error: Exception | None = None,
        vl_page_errors: dict[int, Any] | None = None,
    ) -> None:
        self._docling = docling
        self._docling_error = docling_error
        self._vl_pages = vl_pages or []
        self._vl_error = vl_error
        self._vl_page_errors = vl_page_errors or {}
        self.calls: list[dict[str, Any]] = []

    async def extract(self, model: str, items: Any, **kwargs: Any) -> Any:
        self.calls.append({"model": model, "items": items, **kwargs})
        if isinstance(items, list):
            if self._vl_error is not None:
                raise self._vl_error
            return [
                {"error": self._vl_page_errors[i]} if i in self._vl_page_errors else {"entities": self._vl_pages[i]}
                for i in range(len(items))
            ]
        if self._docling_error is not None:
            return {"data": {}, "error": self._docling_error}
        return {"data": self._docling}


def _page(text: str) -> list[dict[str, Any]]:
    return [{"text": text, "label": "mineru_text", "score": 1.0}]


def _fake_render(n_pages: int) -> Callable[..., list[str]]:
    """An injectable renderer that returns ``n_pages`` opaque page sentinels."""

    def _render(_data: bytes, *, scale: float = 2.0) -> list[str]:
        return [f"page-image-{i}" for i in range(n_pages)]

    return _render


# --- entities_to_markdown ---------------------------------------------------


def test_entities_to_markdown_single_entity() -> None:
    result = {"entities": _page("# Heading\n\nbody")}
    assert ocr_routing.entities_to_markdown(result) == "# Heading\n\nbody"


def test_entities_to_markdown_concatenates_multiple_entities() -> None:
    result = {
        "entities": [
            {"text": "table md", "label": "mineru_table", "score": 1.0},
            {"text": "para md", "label": "mineru_text", "score": 1.0},
        ]
    }
    assert ocr_routing.entities_to_markdown(result) == "table md\n\npara md"


def test_entities_to_markdown_skips_blank_and_handles_missing() -> None:
    assert ocr_routing.entities_to_markdown({"entities": [{"text": "   ", "label": "x"}]}) == ""
    assert ocr_routing.entities_to_markdown({"entities": []}) == ""
    assert ocr_routing.entities_to_markdown({}) == ""
    assert ocr_routing.entities_to_markdown("not a dict") == ""


# --- docling_text_items ------------------------------------------------------


def _docling_text(text: str, label: str, *pages: int) -> dict[str, Any]:
    """A text item as Docling's ``export_to_dict()`` writes it."""
    bbox = {"l": 0.0, "t": 0.0, "r": 10.0, "b": 10.0, "coord_origin": "TOPLEFT"}
    return {
        "self_ref": "#/texts/0",
        "parent": {"$ref": "#/body"},
        "children": [],
        "content_layer": "body",
        "label": label,
        "prov": [{"page_no": page, "bbox": bbox, "charspan": [0, len(text)]} for page in pages],
        "orig": text,
        "text": text,
    }


def test_docling_text_items_returns_each_text_with_its_page() -> None:
    document = {
        "texts": [
            _docling_text("Master Services Agreement", "section_header", 1),
            _docling_text("Term: 24 months", "text", 2),
            _docling_text("continues across the break", "text", 3, 4),
            _docling_text("provenance out of page order", "text", 4, 3),
            _docling_text("from a DOCX", "text"),
            {"label": "text"},  # no text: skipped
        ],
        "pages": {"1": {"page_no": 1}, "2": {"page_no": 2}, "3": {"page_no": 3}, "4": {"page_no": 4}},
    }

    items = ocr_routing.docling_text_items(document)

    assert [(item.text, item.label, item.page) for item in items] == [
        ("Master Services Agreement", "section_header", 1),
        ("Term: 24 months", "text", 2),
        ("continues across the break", "text", 3),
        ("provenance out of page order", "text", 4),
        ("from a DOCX", "text", None),
    ]
    assert items[0].page_spans == ({"page": 1, "start": 0, "end": 25},)
    assert items[-1].page_spans == ()


@pytest.mark.parametrize("document", [None, {}, {"texts": None}, "not a dict"])
def test_docling_text_items_handles_a_missing_document(document: Any) -> None:
    assert ocr_routing.docling_text_items(document) == []


async def test_docling_text_items_reads_the_document_the_docling_path_returns() -> None:
    document = {"texts": [_docling_text("Signed on page two", "text", 2)]}
    client = _RoutingFakeClient(docling={"markdown": "# Digital contract with a text layer", "document": document})

    result = await _route(client, engine="docling")

    (item,) = ocr_routing.docling_text_items(result.document)
    assert (item.text, item.label, item.page) == ("Signed on page two", "text", 2)


# --- renderability detection + rendering ------------------------------------


def test_is_renderable_by_magic_bytes(png_bytes: bytes, tiff_bytes: bytes) -> None:
    assert ocr_routing.is_renderable(b"%PDF-1.7\n...") is True
    assert ocr_routing.is_renderable(png_bytes) is True
    assert ocr_routing.is_renderable(b"\xff\xd8\xff\xe0jpeg") is True
    assert ocr_routing.is_renderable(tiff_bytes) is True  # scanned-doc TIFF
    assert ocr_routing.is_renderable(b"GIF89a....") is True
    assert ocr_routing.is_renderable(b"RIFF\x00\x00\x00\x00WEBPVP8 ") is True
    assert ocr_routing.is_renderable(b"PK\x03\x04 docx/zip") is False
    assert ocr_routing.is_renderable(b"") is False


def test_render_tiff_yields_single_image(tiff_bytes: bytes) -> None:
    images = ocr_routing.render_to_images(tiff_bytes)
    assert len(images) == 1
    assert images[0].mode == "RGB"


def test_render_caps_page_count(make_pdf: Callable[[int], bytes], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_routing, "_MAX_VLOCR_PAGES", 2)
    with pytest.raises(DocsToMarkdownError, match="capped at 2"):
        ocr_routing.render_to_images(make_pdf(3))


def test_render_wraps_image_open_failure() -> None:
    # Passes the BMP magic-byte gate but is not a decodable image.
    with pytest.raises(DocsToMarkdownError):
        ocr_routing.render_to_images(b"BMnot-a-real-bitmap")


def test_render_wraps_a_picture_above_the_pixel_limit() -> None:
    data = _image_bytes(Image.new("RGB", (16, 16)), "BMP")
    data = data[:18] + struct.pack("<ii", 20000, 20000) + data[26:]
    with pytest.raises(DocsToMarkdownError, match="could not open image"):
        ocr_routing.render_to_images(data)


@pytest.mark.parametrize("picture", ["png_bytes", "tiff_bytes"])
def test_render_does_not_blame_the_picture_for_a_memory_shortage(
    picture: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = request.getfixturevalue(picture)

    def no_memory(*_args: object) -> None:
        raise MemoryError

    monkeypatch.setattr(ocr_routing, "_image_page", no_memory)
    with pytest.raises(MemoryError):
        ocr_routing.render_to_images(data)


def test_render_pdf_yields_one_rgb_image_per_page(make_pdf: Callable[[int], bytes]) -> None:
    images = ocr_routing.render_to_images(make_pdf(3))
    assert len(images) == 3
    assert all(isinstance(img, Image.Image) and img.mode == "RGB" for img in images)


def test_render_image_yields_single_image(png_bytes: bytes) -> None:
    images = ocr_routing.render_to_images(png_bytes)
    assert len(images) == 1
    assert images[0].mode == "RGB"


def _image_bytes(image: Image.Image, fmt: str, **kwargs: Any) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def _tiff(widths: list[int]) -> bytes:
    first, *rest = [Image.new("RGB", (width, 10), "white") for width in widths]
    return _image_bytes(first, "TIFF", save_all=True, append_images=rest)


def test_render_tiff_yields_every_page_in_order() -> None:
    images = ocr_routing.render_to_images(_tiff([10, 20, 30]))

    assert [image.size for image in images] == [(10, 10), (20, 10), (30, 10)]
    assert all(image.mode == "RGB" for image in images)


async def test_every_tiff_page_is_read_and_counted() -> None:
    client = _RoutingFakeClient(vl_pages=[_page("one"), _page("two"), _page("three")])

    result = await ocr_routing.route_to_markdown(
        client,
        data=_tiff([10, 20, 30]),
        fmt="tiff",
        ocr=False,
        engine="vl-ocr",
        docling_model="docling",
        vlocr_model="ocr",
        gpu=None,
    )

    assert [item["images"][0].width for item in client.calls[0]["items"]] == [10, 20, 30]
    assert result.markdown == "one\n\ntwo\n\nthree"
    assert result.pages == 3


@pytest.mark.parametrize("cut", [20, 200, 700])
def test_render_refuses_a_tiff_with_a_damaged_later_page(cut: int) -> None:
    data = _tiff([10, 20, 30])
    with pytest.raises(DocsToMarkdownError, match="could not read a TIFF page"):
        ocr_routing.render_to_images(data[:-cut])


def test_render_tiff_skips_smaller_copies_and_masks_of_a_page() -> None:
    page, preview, mask = (Image.new("L", (width, 10), 255) for width in (20, 5, 7))
    # Tag 254 (NewSubfileType): 1 is a reduced copy of another image, 4 a transparency mask.
    preview.encoderinfo = {"tiffinfo": {254: 1}}
    mask.encoderinfo = {"tiffinfo": {254: 4}}
    last = Image.new("L", (30, 10), 255)
    last.encoderinfo = {"tiffinfo": {254: 2}}

    images = ocr_routing.render_to_images(
        _image_bytes(page, "TIFF", save_all=True, append_images=[preview, mask, last])
    )

    assert [image.width for image in images] == [20, 30]


def test_render_tiff_skips_a_smaller_copy_before_its_page() -> None:
    preview, *pages = (Image.new("L", (width, 10), 255) for width in (5, 20, 30))
    preview.encoderinfo = {"tiffinfo": {254: 1}}
    data = _image_bytes(preview, "TIFF", save_all=True, append_images=pages)
    assert [image.width for image in ocr_routing.render_to_images(data)] == [20, 30]


def test_render_reads_a_tiff_that_holds_only_a_smaller_copy() -> None:
    data = _image_bytes(Image.new("L", (5, 10), 255), "TIFF", tiffinfo={254: 1})
    assert [image.width for image in ocr_routing.render_to_images(data)] == [5]


def test_render_caps_tiff_pages_and_total_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_routing, "_MAX_VLOCR_PAGES", 2)
    with pytest.raises(DocsToMarkdownError, match="TIFF has more than 2 pages"):
        ocr_routing.render_to_images(_tiff([10, 10, 10]))

    monkeypatch.setattr(ocr_routing, "_MAX_TOTAL_PIXELS", 150)
    with pytest.raises(DocsToMarkdownError, match="VL-OCR budget by page 2"):
        ocr_routing.render_to_images(_tiff([10, 10]))


def test_render_reads_one_image_of_an_animation() -> None:
    frames = [Image.new("RGB", (10, 10), color) for color in ("white", "red")]
    data = _image_bytes(frames[0], "GIF", save_all=True, append_images=frames[1:])
    assert len(ocr_routing.render_to_images(data)) == 1


def test_render_puts_a_transparent_tiff_page_on_white() -> None:
    page = Image.new("RGBA", (20, 10), (0, 0, 0, 0))
    page.paste((0, 0, 0, 255), (0, 0, 10, 10))

    (rendered,) = ocr_routing.render_to_images(_image_bytes(page, "TIFF"))

    assert rendered.getpixel((2, 5)) == (0, 0, 0)
    assert rendered.getpixel((17, 5)) == (255, 255, 255)


def test_render_turns_a_tiff_page_upright() -> None:
    # Orientation 6: turn by 90 degrees to view.
    data = _image_bytes(Image.new("RGB", (40, 80), "white"), "TIFF", tiffinfo={0x0112: 6})

    (rendered,) = ocr_routing.render_to_images(data)

    assert rendered.size == (80, 40)


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P", "L"])
def test_render_puts_a_transparent_image_on_white(mode: str) -> None:
    # Black everywhere, and opaque only in the left half.
    image = Image.new("RGBA", (20, 10), (0, 0, 0, 0))
    image.paste((0, 0, 0, 255), (0, 0, 10, 10))
    if mode == "P":
        palette = Image.new("P", image.size, 1)
        palette.putpalette([0, 0, 0, 0, 0, 0])
        palette.paste(0, (0, 0, 10, 10))
        data = _image_bytes(palette, "PNG", transparency=1)
    elif mode == "L":
        gray = Image.new("L", image.size, 7)
        gray.paste(0, (0, 0, 10, 10))
        data = _image_bytes(gray, "PNG", transparency=7)
    else:
        data = _image_bytes(image.convert(mode), "PNG")

    (rendered,) = ocr_routing.render_to_images(data)

    assert rendered.mode == "RGB"
    assert rendered.getpixel((2, 5)) == (0, 0, 0)
    assert rendered.getpixel((17, 5)) == (255, 255, 255)


def test_the_comment_of_a_transparent_image_is_not_sent() -> None:
    image = Image.new("RGBA", (20, 10), (0, 0, 0, 0))
    info = PngInfo()
    info.add_text("comment", "x" * 70_000)

    (rendered,) = ocr_routing.render_to_images(_image_bytes(image, "PNG", pnginfo=info))

    assert b"xxxx" not in to_jpeg_bytes(rendered)


def test_the_comment_of_an_opaque_image_is_not_sent() -> None:
    image = Image.new("RGB", (20, 10), (255, 255, 255))
    info = PngInfo()
    info.add_text("comment", "x" * 70_000)

    (rendered,) = ocr_routing.render_to_images(_image_bytes(image, "PNG", pnginfo=info))

    assert b"xxxx" not in to_jpeg_bytes(rendered)


def test_late_exif_chunk_after_idat_keeps_png_upright_without_comment() -> None:
    page = Image.new("RGB", (64, 32), (0, 0, 255))
    page.paste((255, 0, 0), (0, 0, 32, 32))
    exif = Image.Exif()
    exif[0x0112] = 6
    info = PngInfo()
    info.add_text("comment", "x" * 70_000)
    raw = _image_bytes(page.transpose(Image.Transpose.ROTATE_90), "PNG", exif=exif, pnginfo=info)

    # Move the eXIf chunk after IDAT so Pillow only populates image.info["exif"] on load().
    pos = 8
    chunks: list[tuple[bytes, bytes]] = []
    while pos < len(raw):
        (length,) = struct.unpack(">I", raw[pos : pos + 4])
        ctype = raw[pos + 4 : pos + 8]
        end = pos + 12 + length
        chunks.append((ctype, raw[pos:end]))
        pos = end
    late_exif = (
        raw[:8]
        + b"".join(chunk for ctype, chunk in chunks if ctype not in (b"eXIf", b"IEND"))
        + b"".join(chunk for ctype, chunk in chunks if ctype == b"eXIf")
        + b"".join(chunk for ctype, chunk in chunks if ctype == b"IEND")
    )
    assert "exif" not in Image.open(io.BytesIO(late_exif)).info

    (rendered,) = ocr_routing.render_to_images(late_exif)
    jpeg_bytes = to_jpeg_bytes(rendered)
    assert b"xxxx" not in jpeg_bytes
    sent = Image.open(io.BytesIO(jpeg_bytes))
    assert sent.width > sent.height
    left = sent.getpixel((sent.width // 8, sent.height // 2))
    assert isinstance(left, tuple)
    assert left[0] > 200 > left[2]


def _filled_form_pdf() -> bytes:
    """One 200 x 100 pt page whose text field paints its whole box black."""
    stream = b"0 0 0 rg 0 0 100 20 re f"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Annots [4 0 R] >>",
        b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (Jane) /F 4 /P 3 0 R /Rect [50 40 150 60] "
        b"/AP << /N 5 0 R >> >>",
        b"<< /Type /XObject /Subtype /Form /BBox [0 0 100 20] /Length %d >>\nstream\n%s\nendstream"
        % (len(stream), stream),
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def test_render_pdf_draws_filled_form_fields() -> None:
    (image,) = ocr_routing.render_to_images(_filled_form_pdf(), scale=1.0)

    assert image.size == (200, 100)
    assert image.getpixel((100, 50)) == (0, 0, 0)
    assert image.getpixel((20, 50)) == (255, 255, 255)


@pytest.mark.parametrize(("fmt", "mode"), [("JPEG", "RGB"), ("PNG", "RGBA"), ("PNG", "PA")])
@pytest.mark.parametrize("max_pixels", [None, 1024])
def test_a_photo_of_a_page_is_sent_upright(
    max_pixels: int | None, fmt: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if max_pixels is not None:
        monkeypatch.setattr(ocr_routing, "_MAX_PAGE_PIXELS", max_pixels)
    page = Image.new("RGB", (64, 32), (0, 0, 255))
    page.paste((255, 0, 0), (0, 0, 32, 32))
    exif = Image.Exif()
    exif[0x0112] = 6
    stored = page.transpose(Image.Transpose.ROTATE_90)
    if mode == "PA":
        photo = _image_bytes(stored.convert("P"), fmt, exif=exif, transparency=255)
    else:
        photo = _image_bytes(stored.convert(mode), fmt, exif=exif)
    assert Image.open(io.BytesIO(photo)).has_transparency_data == (mode != "RGB")

    [image] = ocr_routing.render_to_images(photo)
    sent = Image.open(io.BytesIO(to_jpeg_bytes(image)))

    assert sent.width > sent.height
    left = sent.getpixel((sent.width // 8, sent.height // 2))
    assert isinstance(left, tuple)
    assert left[0] > 200 > left[2]


def test_render_rejects_non_renderable_format() -> None:
    with pytest.raises(DocsToMarkdownError):
        ocr_routing.render_to_images(b"PK\x03\x04 not a pdf")


def test_render_raises_on_corrupt_pdf() -> None:
    with pytest.raises(DocsToMarkdownError):
        ocr_routing.render_to_images(b"%PDF-garbage-not-a-real-pdf")


# --- route_to_markdown: explicit engines ------------------------------------


async def _route(client: _RoutingFakeClient, **kwargs: Any) -> ocr_routing.RouteResult:
    defaults: dict[str, Any] = {
        "data": b"%PDF-fake",
        "fmt": "pdf",
        "ocr": False,
        "engine": "auto",
        "docling_model": "docling",
        "vlocr_model": "mineru",
        "gpu": None,
    }
    defaults.update(kwargs)
    return await ocr_routing.route_to_markdown(client, **defaults)


async def test_engine_vl_ocr_stitches_pages_in_order() -> None:
    client = _RoutingFakeClient(vl_pages=[_page("PAGE ONE"), _page("PAGE TWO"), _page("PAGE THREE")])

    result = await _route(client, engine="vl-ocr", render=_fake_render(3))

    assert result.engine == "vl-ocr"
    assert result.pages == 3
    assert result.markdown == "PAGE ONE\n\nPAGE TWO\n\nPAGE THREE"
    assert [(page.number, page.markdown, page.start) for page in result.ocr_pages] == [
        (1, "PAGE ONE", 0),
        (2, "PAGE TWO", 10),
        (3, "PAGE THREE", 20),
    ]
    for page in result.ocr_pages:
        assert result.markdown[page.start : page.start + len(page.markdown)] == page.markdown
    # Single batched VL-OCR call, one image item per page, routed to the VL-OCR model.
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == "mineru"
    assert len(client.calls[0]["items"]) == 3


async def test_engine_docling_never_falls_back_even_when_empty() -> None:
    client = _RoutingFakeClient(docling={"markdown": ""}, vl_pages=[_page("recovered")])

    result = await _route(client, engine="docling", render=_fake_render(1))

    assert result.engine == "docling"
    assert result.markdown == ""
    assert len(client.calls) == 1  # no VL-OCR call


async def test_invalid_engine_raises() -> None:
    client = _RoutingFakeClient(docling={"markdown": "x"})
    with pytest.raises(DocsToMarkdownError):
        await _route(client, engine="nope")


# --- route_to_markdown: auto routing ----------------------------------------


async def test_auto_keeps_docling_for_born_digital() -> None:
    client = _RoutingFakeClient(
        docling={"markdown": "# Real digital page\n\nlots of extracted text", "document": {"pages": {"1": {}}}},
        vl_pages=[_page("should not be used")],
    )

    result = await _route(client, engine="auto", render=_fake_render(1))

    assert result.engine == "docling"
    assert result.markdown.startswith("# Real digital page")
    assert result.ocr_pages == ()
    assert len(client.calls) == 1  # Docling only; no fallback


async def test_auto_falls_back_to_vl_ocr_for_scanned_pdf() -> None:
    client = _RoutingFakeClient(docling={"markdown": "   "}, vl_pages=[_page("OCR p1"), _page("OCR p2")])

    result = await _route(client, engine="auto", render=_fake_render(2))

    assert result.engine == "vl-ocr"
    assert result.markdown == "OCR p1\n\nOCR p2"
    assert result.pages == 2
    assert [(page.number, page.start) for page in result.ocr_pages] == [(1, 0), (2, 8)]
    assert len(client.calls) == 2  # Docling first, then VL-OCR


async def test_auto_fallback_after_docling_error_keeps_pages() -> None:
    client = _RoutingFakeClient(docling={"error": "no text layer"}, vl_pages=[_page("A"), _page("B")])

    result = await _route(client, engine="auto", render=_fake_render(2))

    assert [(page.number, page.markdown, page.start) for page in result.ocr_pages] == [(1, "A", 0), (2, "B", 3)]


def test_stitch_pages_keeps_a_blank_page_in_place() -> None:
    markdown, pages = ocr_routing.stitch_pages(["first", "", "third"])

    assert markdown == "first\n\n\n\nthird"
    assert [(page.number, page.markdown, page.start) for page in pages] == [
        (1, "first", 0),
        (2, "", 7),
        (3, "third", 9),
    ]
    assert markdown[pages[2].start :] == "third"


async def test_auto_falls_back_when_docling_errors() -> None:
    client = _RoutingFakeClient(docling={"error": "no text layer"}, vl_pages=[_page("OCR recovered")])

    result = await _route(client, engine="auto", render=_fake_render(1))

    assert result.engine == "vl-ocr"
    assert result.markdown == "OCR recovered"


async def test_auto_no_fallback_for_non_renderable_format() -> None:
    # A near-empty docx (zip magic) is not rasterizable — Docling result stands.
    client = _RoutingFakeClient(docling={"markdown": ""}, vl_pages=[_page("unused")])

    result = await _route(client, data=b"PK\x03\x04docx", fmt="docx", engine="auto", render=_fake_render(1))

    assert result.engine == "docling"
    assert result.markdown == ""
    assert len(client.calls) == 1


async def test_auto_keeps_docling_when_vl_ocr_recovers_nothing() -> None:
    # Docling near-empty, but VL-OCR also yields nothing → don't discard Docling.
    client = _RoutingFakeClient(docling={"markdown": "tiny"}, vl_pages=[[]])

    result = await _route(client, engine="auto", render=_fake_render(1))

    assert result.engine == "docling"
    assert result.markdown == "tiny"


def _not_found() -> RequestError:
    return RequestError("no such model", code="MODEL_NOT_FOUND", status_code=404)


@pytest.mark.parametrize("docling_markdown", ["", "tiny"])
async def test_auto_raises_when_vl_ocr_model_is_not_found_on_text_poor_docling(docling_markdown: str) -> None:
    # Docling found (almost) no text, so this is a scan, and the VL-OCR model isn't
    # served. An empty "success" would hide that the document was never read, so the
    # error names the model, keeps the cluster's message and names the setting.
    client = _RoutingFakeClient(docling={"markdown": docling_markdown}, vl_error=_not_found())

    with pytest.raises(DocsToMarkdownError) as excinfo:
        await _route(client, engine="auto", render=_fake_render(1))
    message = str(excinfo.value)
    assert f"Docling returned only {len(docling_markdown)} characters" in message
    assert "'mineru'" in message
    assert "no such model" in message
    assert "SIE_MCP_VLOCR_MODEL" in message
    assert isinstance(excinfo.value.__cause__, RequestError)
    assert len(client.calls) == 2  # Docling, then the attempted VL-OCR fallback


async def test_auto_keeps_docling_errors_reason_when_vl_ocr_model_is_not_found() -> None:
    client = _RoutingFakeClient(docling={"error": "no text layer"}, vl_error=_not_found())

    with pytest.raises(DocsToMarkdownError, match=r"Docling failed \(.*no text layer.*SIE_MCP_VLOCR_MODEL"):
        await _route(client, engine="auto", render=_fake_render(1))


async def test_auto_vl_ocr_failure_other_than_not_found_has_no_setting_hint() -> None:
    # A cold start or a 5xx is not fixed by changing the model setting.
    client = _RoutingFakeClient(docling={"markdown": ""}, vl_error=SIEError("timed out while provisioning"))

    with pytest.raises(DocsToMarkdownError, match="timed out while provisioning") as excinfo:
        await _route(client, engine="auto", render=_fake_render(1))
    assert "SIE_MCP_VLOCR_MODEL" not in str(excinfo.value)


async def test_auto_render_failure_reports_the_render_error() -> None:
    def _too_many_pages(data: bytes, *, scale: float) -> list[Any]:
        raise DocsToMarkdownError("PDF has 150 pages; VL-OCR is capped at 100")

    client = _RoutingFakeClient(docling={"markdown": ""})

    with pytest.raises(DocsToMarkdownError, match="capped at 100") as excinfo:
        await _route(client, engine="auto", render=_too_many_pages)
    assert "SIE_MCP_VLOCR_MODEL" not in str(excinfo.value)


@pytest.mark.parametrize("docling_markdown", ["", "   "])
async def test_auto_raises_when_neither_engine_returns_text(docling_markdown: str) -> None:
    client = _RoutingFakeClient(docling={"markdown": docling_markdown}, vl_pages=[[]])

    with pytest.raises(DocsToMarkdownError, match="neither Docling nor the VL-OCR"):
        await _route(client, engine="auto", render=_fake_render(1))


async def test_auto_raises_when_docling_errors_and_vl_ocr_returns_no_text() -> None:
    client = _RoutingFakeClient(docling={"error": "no text layer"}, vl_pages=[[]])

    with pytest.raises(DocsToMarkdownError, match=r"Docling failed .*returned no text"):
        await _route(client, engine="auto", render=_fake_render(1))


async def test_vl_ocr_page_error_raises_instead_of_dropping_the_page() -> None:
    client = _RoutingFakeClient(
        docling={"markdown": ""},
        vl_pages=[_page("p1"), _page("unused"), _page("p3")],
        vl_page_errors={1: {"code": "INFERENCE_ERROR", "message": "out of memory"}},
    )

    with pytest.raises(DocsToMarkdownError, match=r"failed on 1 of 3 pages \(page 2: out of memory\)"):
        await _route(client, engine="vl-ocr", render=_fake_render(3))


async def test_engine_vl_ocr_raises_on_empty_result() -> None:
    client = _RoutingFakeClient(vl_pages=[[], []])

    with pytest.raises(DocsToMarkdownError, match=r"returned no text for 2 page"):
        await _route(client, engine="vl-ocr", render=_fake_render(2))


async def test_engine_vl_ocr_names_the_setting_when_the_model_is_not_found() -> None:
    client = _RoutingFakeClient(vl_error=_not_found())

    with pytest.raises(DocsToMarkdownError, match=r"'mineru'.*no such model.*SIE_MCP_VLOCR_MODEL"):
        await _route(client, engine="vl-ocr", render=_fake_render(1))


async def test_auto_threshold_keeps_docling_at_16_chars_without_calling_vl_ocr() -> None:
    client = _RoutingFakeClient(docling={"markdown": "x" * 16}, vl_error=_not_found())

    result = await _route(client, engine="auto", render=_fake_render(1))

    assert result.engine == "docling"
    assert len(client.calls) == 1


async def test_auto_threshold_tries_vl_ocr_below_16_chars() -> None:
    client = _RoutingFakeClient(docling={"markdown": "x" * 15}, vl_error=_not_found())

    with pytest.raises(DocsToMarkdownError, match="only 15 characters"):
        await _route(client, engine="auto", render=_fake_render(1))


async def test_auto_propagates_docling_error_when_not_renderable() -> None:
    client = _RoutingFakeClient(docling={"error": "unsupported format"})

    with pytest.raises(DocsToMarkdownError):
        await _route(client, data=b"PK\x03\x04docx", fmt="docx", engine="auto")


async def test_a_failed_docling_item_is_an_error_not_empty_markdown() -> None:
    error = {"code": "INPUT_TOO_LONG", "message": "Only 40 of 60 pages were read"}
    client = _RoutingFakeClient(docling_error=error)

    with pytest.raises(DocsToMarkdownError, match="Only 40 of 60 pages were read"):
        await _route(client, engine="docling")


async def test_auto_falls_back_when_the_docling_item_failed() -> None:
    error = {"code": "INPUT_TOO_LONG", "message": "Only 1 of 2 pages were read"}
    client = _RoutingFakeClient(docling_error=error, vl_pages=[_page("A"), _page("B")])

    result = await _route(client, engine="auto", render=_fake_render(2))

    assert result.engine == "vl-ocr"
    assert result.markdown == "A\n\nB"


@pytest.mark.parametrize("limit", ["_MAX_VLOCR_PAGES", "_MAX_TOTAL_PIXELS"])
async def test_auto_does_not_send_the_caller_back_to_the_docling_engine_that_failed(
    limit: str, make_pdf: Callable[[int], bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ocr_routing, limit, 1)
    error = {"code": "INPUT_TOO_LONG", "message": "Only 1 of 2 pages were read"}
    client = _RoutingFakeClient(docling_error=error)

    with pytest.raises(DocsToMarkdownError, match=r"Only 1 of 2 pages were read.*Split the document\.$") as excinfo:
        await _route(client, data=make_pdf(2), engine="auto", render=ocr_routing.render_to_images)
    assert "engine='docling'" not in str(excinfo.value)


# --- route_to_markdown: ocr flag is engine-scoped ---------------------------


async def test_auto_ignores_ocr_flag_so_scanned_pdf_falls_back() -> None:
    # engine=auto + ocr=True must NOT run Docling's built-in OCR: doing so returns
    # garbled, non-empty text that masks the scan from the near-empty fallback. With
    # OCR forced off the scan lands empty and falls back to VL-OCR cleanly.
    client = _RoutingFakeClient(docling={"markdown": ""}, vl_pages=[_page("clean OCR")])

    result = await _route(client, engine="auto", ocr=True, render=_fake_render(1))

    assert result.engine == "vl-ocr"
    assert result.markdown == "clean OCR"
    # The Docling front-door pass ran with built-in OCR disabled (no options).
    assert client.calls[0]["options"] is None


async def test_docling_engine_honors_ocr_flag() -> None:
    # When Docling is pinned, the caller's ocr flag enables its built-in OCR.
    client = _RoutingFakeClient(docling={"markdown": "scanned text via docling ocr"})

    result = await _route(client, engine="docling", ocr=True, render=_fake_render(1))

    assert result.engine == "docling"
    assert client.calls[0]["options"] == {"ocr": True}


# --- rendered-pixel budget --------------------------------------------------


def test_clamp_scale_reduces_oversized_page() -> None:
    # A 5000x5000 pt page at scale 2.0 → 1e8 px, far above the budget; clamp it down.
    clamped = ocr_routing._clamp_scale(5000, 5000, 2.0)
    assert clamped < 2.0
    assert (5000 * clamped) * (5000 * clamped) <= ocr_routing._MAX_PAGE_PIXELS + 1


def test_clamp_scale_keeps_small_page_unchanged() -> None:
    assert ocr_routing._clamp_scale(200, 300, 2.0) == 2.0


def test_downscale_to_budget_shrinks_large_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_routing, "_MAX_PAGE_PIXELS", 1024)
    out = ocr_routing._downscale_to_budget(Image.new("RGB", (256, 256)))
    assert out.width * out.height <= 1024


def test_downscale_to_budget_leaves_small_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_routing, "_MAX_PAGE_PIXELS", 1024)
    out = ocr_routing._downscale_to_budget(Image.new("RGB", (16, 16)))
    assert out.size == (16, 16)


def test_render_downscales_oversized_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_routing, "_MAX_PAGE_PIXELS", 1024)
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), "white").save(buf, format="PNG")  # 65536 px ≫ 1024
    images = ocr_routing.render_to_images(buf.getvalue())
    assert len(images) == 1
    assert images[0].width * images[0].height <= 1024


def test_render_caps_total_pixels(make_pdf: Callable[[int], bytes], monkeypatch: pytest.MonkeyPatch) -> None:
    # Each 200x300pt page renders to 400x600 = 240k px; two pages exceed a 300k cap,
    # so the total-budget guard fails loudly on the second page (no silent truncation).
    monkeypatch.setattr(ocr_routing, "_MAX_TOTAL_PIXELS", 300_000)
    with pytest.raises(DocsToMarkdownError, match="VL-OCR budget"):
        ocr_routing.render_to_images(make_pdf(2))


def test_render_allows_total_pixels_within_budget(make_pdf: Callable[[int], bytes]) -> None:
    # A 3-page doc (~720k px) stays well under the default budget and renders fully.
    images = ocr_routing.render_to_images(make_pdf(3))
    assert len(images) == 3
