"""VL-OCR quality routing for ``docs_to_markdown``.

Born-digital documents convert cleanly through Docling, but scanned / image-only
pages carry no text layer for Docling to read — its built-in OCR is the baseline
this path improves on. We rasterize such pages and route them to a vision-language
OCR model (GLM-OCR, the default pinned in :mod:`sie_mcp.config`), then stitch the
per-page markdown back together in page order.

Two return shapes have to be reconciled here: Docling fills
``ExtractResult["data"]["markdown"]``, whereas the VL-OCR models (GLM-OCR,
LightOnOCR, MinerU) return generated text in ``ExtractResult["entities"]`` (each
``{text, label, score}``) — see ``sie_server.adapters.glm_ocr``. This module owns both the rendering mechanism
and the engine-selection policy; orchestration stays client-side in the MCP edge
so the gateway and workers remain stateless per request.
"""

import io
import itertools
import logging
import math
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import pypdfium2 as pdfium
from PIL import Image
from PIL.TiffImagePlugin import TiffImageFile
from sie_sdk import RequestError, SIEError

from sie_mcp.docling_pages import page_starts

logger = logging.getLogger(__name__)

EngineName = Literal["auto", "docling", "vl-ocr"]
ENGINES: tuple[EngineName, ...] = ("auto", "docling", "vl-ocr")

# PDF user space is 72 DPI; scale 2.0 → ~144 DPI, a quality/size balance that keeps
# rasterized pages legible for VL-OCR without ballooning the request payload.
_RENDER_SCALE = 2.0
# Page boundary in the stitched markdown — a blank line reads as a paragraph break,
# preserving document structure without injecting synthetic page markers.
_PAGE_SEPARATOR = "\n\n"
# Below this many characters (after stripping the ends), a renderable document is treated as
# imaged/scanned and (in ``auto``) re-run through VL-OCR. Born-digital pages clear
# this comfortably; a text-layer-less scan lands at ~0.
_NEAR_EMPTY_MARKDOWN_CHARS = 16
# Cap pages sent to VL-OCR. Each page is rasterized to a bitmap and JPEG-encoded
# into the request body, so an unbounded count would exhaust edge memory and the
# gateway request-size limit. Above this we fail loudly (no silent truncation) —
# windowed processing of very large scans is future work.
_MAX_VLOCR_PAGES = 100
# Cap rendered pixels per page so a single pathologically large page (page
# dimensions are attacker-controlled) can't exhaust edge memory. We downscale
# rather than fail. ~25 MP is generous — an A4 scan at 600 DPI is ~35 MP, and
# our ~144 DPI render lands far below this for normal pages.
_MAX_PAGE_PIXELS = 25_000_000
# Cap total rendered pixels across a document so the per-page cap doesn't
# multiply into a huge envelope: ``_MAX_VLOCR_PAGES`` × ``_MAX_PAGE_PIXELS`` is
# 2.5 Gpx (~7.5 GB of RGB) before encode/transport overhead, since every page is
# held in memory at once for the single batched ``extract`` call. ~500 Mpx caps
# the held RGB at ~1.5 GB while clearing a 100-page born-digital scan (~2 Mpx/page
# at our render scale) with wide headroom. We fail loudly (no silent truncation);
# windowed processing of very large scans is future work.
_MAX_TOTAL_PIXELS = 500_000_000

_PDF_MAGIC = b"%PDF-"
# Image magic bytes covering the formats Pillow can open for VL-OCR. TIFF in
# particular is a common scanned-document container, so it must route too.
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"
_TIFF_MAGIC = (b"II*\x00", b"MM\x00*")
_GIF_MAGIC = (b"GIF87a", b"GIF89a")
_BMP_MAGIC = b"BM"


class DocsToMarkdownError(Exception):
    """Raised when the cluster could not convert the document."""


class ExtractClient(Protocol):
    """The slice of ``SIEAsyncClient`` this module needs (keeps routing unit-testable)."""

    async def extract(self, model: str, items: Any, **kwargs: Any) -> Any:
        """Run an extract request against the SIE cluster."""


@dataclass(frozen=True)
class OcrPage:
    """One VL-OCR page of the stitched markdown.

    ``markdown`` is ``RouteResult.markdown[start : start + len(markdown)]``.
    """

    number: int
    markdown: str
    start: int


@dataclass(frozen=True)
class RouteResult:
    """Outcome of routing a document to markdown.

    ``document`` carries Docling's per-item document dict (page metadata) when the
    Docling path won, and ``missing_pages`` the numbers of the pages it could not read;
    ``pages`` carries the rendered page count on the VL-OCR path, and ``ocr_pages`` each
    page's number, markdown and start offset in ``markdown``.
    """

    markdown: str
    engine: Literal["docling", "vl-ocr"]
    document: Any = None
    pages: int | None = None
    ocr_pages: tuple[OcrPage, ...] = ()
    missing_pages: tuple[int, ...] = ()


def entities_to_markdown(result: Any) -> str:
    """Map a VL-OCR ``ExtractResult``'s ``entities`` to one page's markdown.

    The default text-recognition task yields a single text entity per
    page; concatenating every entity's text in order also preserves table/equation
    entities should a layout task be used. Returns ``""`` for a page with no text.
    """
    entities = result.get("entities") if isinstance(result, dict) else None
    if not isinstance(entities, list):
        return ""
    parts = [
        entity["text"]
        for entity in entities
        if isinstance(entity, dict) and isinstance(entity.get("text"), str) and entity["text"].strip()
    ]
    return _PAGE_SEPARATOR.join(parts)


def _is_tiff(data: bytes) -> bool:
    return data[:4] in _TIFF_MAGIC


def _is_pdf(data: bytes) -> bool:
    return data[:5] == _PDF_MAGIC


def _is_image(data: bytes) -> bool:
    return (
        data[:8] == _PNG_MAGIC
        or data[:3] == _JPEG_MAGIC
        or _is_tiff(data)
        or data[:6] in _GIF_MAGIC
        or data[:2] == _BMP_MAGIC
        or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


def is_renderable(data: bytes) -> bool:
    """True when the bytes can be rasterized to page images for VL-OCR (PDF or image)."""
    return _is_pdf(data) or _is_image(data)


def _clamp_scale(width_pt: float, height_pt: float, scale: float) -> float:
    """Reduce ``scale`` so a page renders within ``_MAX_PAGE_PIXELS``; leave it as-is otherwise."""
    pixels = (width_pt * scale) * (height_pt * scale)
    if pixels <= _MAX_PAGE_PIXELS or pixels <= 0:
        return scale
    return scale * math.sqrt(_MAX_PAGE_PIXELS / pixels)


def _downscale_to_budget(image: Image.Image) -> Image.Image:
    """Return ``image`` shrunk to ``_MAX_PAGE_PIXELS`` if it exceeds the budget, else unchanged."""
    pixels = image.width * image.height
    if pixels <= _MAX_PAGE_PIXELS:
        return image
    factor = math.sqrt(_MAX_PAGE_PIXELS / pixels)
    size = (max(1, int(image.width * factor)), max(1, int(image.height * factor)))
    return image.resize(size)


def _render_pdf(data: bytes, *, scale: float) -> list[Image.Image]:
    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        msg = f"could not open PDF for VL-OCR rendering: {exc}"
        raise DocsToMarkdownError(msg) from exc
    try:
        pdf.init_forms()  # Without it, the values of form fields are not drawn.
        n_pages = len(pdf)
        if n_pages > _MAX_VLOCR_PAGES:
            msg = f"PDF has {n_pages} pages; VL-OCR is capped at {_MAX_VLOCR_PAGES} per request. Split the document."
            raise DocsToMarkdownError(msg)
        images: list[Image.Image] = []
        total_pixels = 0
        for page in pdf:
            # Close every page even if rendering raises mid-loop (no handle leak),
            # and surface render failures as DocsToMarkdownError so ``auto`` can degrade.
            try:
                width_pt, height_pt = page.get_size()
                bitmap = page.render(scale=_clamp_scale(width_pt, height_pt, scale))
                image = bitmap.to_pil().convert("RGB")
            finally:
                page.close()
            # Bound total held memory: stop before the accumulated bitmaps blow the
            # budget (every page lives in ``images`` until the single batched extract).
            total_pixels += image.width * image.height
            if total_pixels > _MAX_TOTAL_PIXELS:
                msg = (
                    f"rendered pixels exceed the {_MAX_TOTAL_PIXELS:,}px VL-OCR budget "
                    f"by page {len(images) + 1}. Split the document."
                )
                raise DocsToMarkdownError(msg)
            images.append(image)
        return images
    except pdfium.PdfiumError as exc:
        msg = f"could not render PDF page for VL-OCR: {exc}"
        raise DocsToMarkdownError(msg) from exc
    finally:
        pdf.close()


def _image_page(image: Image.Image) -> Image.Image:
    """The current frame of ``image`` as an RGB page, on white where it is transparent."""
    # Load before snapshotting info: PNG chunks after IDAT (such as eXIf) populate image.info lazily.
    image.load()
    # The SDK turns the page upright by its EXIF orientation tag. A comment would go into the JPEG.
    info = {key: value for key, value in image.info.items() if key != "comment"}
    if not image.has_transparency_data:
        page = _downscale_to_budget(image.convert("RGB"))
    else:
        rgba = _downscale_to_budget(image.convert("RGBA"))
        page = Image.new("RGB", rgba.size, "white")
        page.paste(rgba, mask=rgba)
    page.info = info
    return page


# The TIFF tag that tells pages from smaller copies (bit 0) and transparency masks (bit 2) of a page.
_TIFF_SUBFILE_TYPE = 254
_TIFF_NOT_A_PAGE = 0b101


def _tiff_page_frames(image: TiffImageFile) -> list[int]:
    """The frames that are pages; the first one when the file marks none as a page."""
    frames: list[int] = []
    for frame in itertools.count():
        try:
            image.seek(frame)
        except EOFError:
            break
        if image.tag_v2.get(_TIFF_SUBFILE_TYPE, 0) & _TIFF_NOT_A_PAGE:
            continue
        if len(frames) == _MAX_VLOCR_PAGES:
            msg = f"TIFF has more than {_MAX_VLOCR_PAGES} pages, the VL-OCR cap per request. Split the document."
            raise DocsToMarkdownError(msg)
        frames.append(frame)
    return frames or [0]


def _tiff_pages(data: bytes) -> list[Image.Image]:
    pages: list[Image.Image] = []
    total_pixels = 0
    image = TiffImageFile(io.BytesIO(data))
    for frame in _tiff_page_frames(image):
        image.seek(frame)
        page = _image_page(image)
        total_pixels += page.width * page.height
        if total_pixels > _MAX_TOTAL_PIXELS:
            msg = (
                f"rendered pixels exceed the {_MAX_TOTAL_PIXELS:,}px VL-OCR budget "
                f"by page {len(pages) + 1}. Split the document."
            )
            raise DocsToMarkdownError(msg)
        pages.append(page)
    return pages


def _render_tiff(data: bytes) -> list[Image.Image]:
    """One RGB image per page. Copies and masks of a page are not pages."""
    try:
        return _tiff_pages(data)
    except (DocsToMarkdownError, MemoryError):
        raise
    except Exception as exc:
        # PIL has no common error for damaged data: a page can also fail with a
        # SyntaxError, TypeError, KeyError or DecompressionBombError.
        msg = f"could not read a TIFF page for VL-OCR rendering: {exc}"
        raise DocsToMarkdownError(msg) from exc


def render_to_images(data: bytes, *, scale: float = _RENDER_SCALE) -> list[Image.Image]:
    """Rasterize a document to one RGB image per page (PDF, TIFF) or a single image (PNG/JPEG)."""
    if _is_pdf(data):
        return _render_pdf(data, scale=scale)
    if _is_tiff(data):
        return _render_tiff(data)
    if _is_image(data):
        try:
            return [_image_page(Image.open(io.BytesIO(data)))]
        except MemoryError:
            raise
        except Exception as exc:
            # As for a TIFF page, PIL has no common error for damaged data;
            # wrap so a magic-byte false positive degrades cleanly in ``auto``.
            msg = f"could not open image for VL-OCR rendering: {exc}"
            raise DocsToMarkdownError(msg) from exc
    msg = "VL-OCR can only rasterize PDF or image inputs; use engine='docling' for this format."
    raise DocsToMarkdownError(msg)


async def _docling_markdown(
    client: ExtractClient,
    *,
    data: bytes,
    fmt: str | None,
    ocr: bool,
    model: str,
    gpu: str | None,
) -> RouteResult:
    """Run the Docling front door."""
    document: dict[str, Any] = {"data": data}
    if fmt:
        document["format"] = fmt
    options = {"ocr": True} if ocr else None
    result = await client.extract(model, {"document": document}, options=options, gpu=gpu)

    payload = _docling_payload(result)
    markdown = payload.get("markdown") or ""
    error = _item_error(result) or payload.get("error")
    if error and not markdown:
        raise DocsToMarkdownError(str(error))
    return RouteResult(
        markdown=markdown,
        engine="docling",
        document=payload.get("document"),
        missing_pages=tuple(payload.get("missing_pages") or ()),
    )


def _docling_payload(result: Any) -> dict[str, Any]:
    """Pull the Docling per-item dict (``{text, markdown, document}``) out of an ExtractResult."""
    data = result.get("data") if isinstance(result, dict) else None
    if isinstance(data, list):
        data = data[0] if data else None
    return data if isinstance(data, dict) else {}


@dataclass(frozen=True)
class DoclingTextItem:
    """One text item of a Docling document and the page it starts on.

    ``page`` is ``None`` for an item without provenance, as in formats that have no
    pages (DOCX, HTML). ``page_spans`` are the ``{page, start, end}`` offsets in ``text``
    of the part on each page, as ``offload.assign_pages`` takes them; the ``page`` of a
    part is ``None`` where it is not certain.
    """

    text: str
    label: str
    page: int | None
    page_spans: tuple[dict[str, int | None], ...] = ()


def docling_text_items(document: Any) -> list[DoclingTextItem]:
    """Read each text item, in document order, from a Docling ``export_to_dict()`` document.

    This is the ``document`` the Docling path returns in ``RouteResult``. An item that
    continues across a page break has one provenance entry per page: its ``page`` is the
    first, and its ``page_spans`` tell which page an offset in its text is on.
    """
    texts = document.get("texts") if isinstance(document, dict) else None
    if not isinstance(texts, list):
        return []
    items: list[DoclingTextItem] = []
    for item in texts:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        text = item["text"]
        starts = page_starts(text, item.get("prov"))
        ends = [start for start, _ in starts[1:]] + [len(text)]
        items.append(
            DoclingTextItem(
                text=text,
                label=str(item.get("label", "")),
                page=starts[0][1],
                page_spans=tuple(
                    {"page": page, "start": start, "end": end} for (start, page), end in zip(starts, ends, strict=True)
                )
                if starts[0][1] is not None
                else (),
            )
        )
    return items


async def _vl_ocr_markdown(
    client: ExtractClient,
    *,
    data: bytes,
    model: str,
    gpu: str | None,
    scale: float,
    render: Any,
) -> tuple[str, tuple[OcrPage, ...]]:
    """Rasterize, OCR each page on the cluster, and stitch markdown in page order."""
    images = render(data, scale=scale)
    if not images:
        return "", ()
    items = [{"images": [image]} for image in images]
    results = await client.extract(model, items, gpu=gpu)
    if not isinstance(results, list):
        results = [results]
    if len(results) != len(images):
        msg = f"VL-OCR model {model!r} returned {len(results)} results for {len(images)} pages"
        raise DocsToMarkdownError(msg)
    # The SDK reports a per-page failure on the item instead of raising. A page that
    # failed must not be stitched in as an empty page, or the document would come back
    # as a success with pages silently missing.
    failed = [
        f"page {number}: {_item_error(result)}" for number, result in enumerate(results, start=1) if _item_error(result)
    ]
    if failed:
        msg = f"VL-OCR model {model!r} failed on {len(failed)} of {len(images)} pages ({'; '.join(failed)})"
        raise DocsToMarkdownError(msg)
    return stitch_pages([entities_to_markdown(result) for result in results])


def stitch_pages(page_markdowns: list[str]) -> tuple[str, tuple[OcrPage, ...]]:
    """Join per-page markdown with ``_PAGE_SEPARATOR`` and record where each page starts."""
    pages: list[OcrPage] = []
    start = 0
    for number, markdown in enumerate(page_markdowns, start=1):
        pages.append(OcrPage(number=number, markdown=markdown, start=start))
        start += len(markdown) + len(_PAGE_SEPARATOR)
    return _PAGE_SEPARATOR.join(page_markdowns), tuple(pages)


def _item_error(result: Any) -> str:
    """The per-item error the SDK attached to one extract result, or ``""``."""
    error = result.get("error") if isinstance(result, dict) else None
    if not error:
        return ""
    if isinstance(error, dict):
        return str(error.get("message") or error.get("code") or error)
    return str(error)


async def route_to_markdown(
    client: ExtractClient,
    *,
    data: bytes,
    fmt: str | None,
    ocr: bool,
    engine: str,
    docling_model: str,
    vlocr_model: str,
    gpu: str | None,
    render: Any = render_to_images,
    scale: float = _RENDER_SCALE,
) -> RouteResult:
    """Convert a document to markdown, choosing the engine per ``engine``.

    - ``docling``: Docling only (the current front door, all formats). The caller's
      ``ocr`` flag turns Docling's built-in OCR on here.
    - ``vl-ocr``: rasterize and run the VL-OCR model per page; stitch in order.
    - ``auto``: Docling first, falling back to VL-OCR when Docling yields empty /
      near-empty markdown for a rasterizable input (scanned PDFs, image-only docs).

    In ``auto`` the engine owns the OCR decision, so the caller's ``ocr`` flag is
    ignored: Docling's built-in OCR is the baseline VL-OCR supersedes, and running it
    would hand back garbled, run-together text that is both worse than VL-OCR *and*
    non-empty — masking the scan from the near-empty fallback trigger. Docling stays
    the text-layer front door (OCR off); scans land near-empty and fall back cleanly.

    In ``auto``, VL-OCR runs only when Docling raised or returned fewer than
    ``_NEAR_EMPTY_MARKDOWN_CHARS`` characters. If VL-OCR returns less text than
    Docling, Docling's result is kept. If the VL-OCR call fails, or neither engine
    returns any text, the call raises ``DocsToMarkdownError`` instead of returning
    near-empty markdown as a success; the message says what Docling returned and why
    VL-OCR failed, and names ``SIE_MCP_VLOCR_MODEL`` only when the model was not
    found. ``vl-ocr`` raises the same way when the call fails or returns no text.
    Per-page hybrid routing (Docling for digital
    pages, VL-OCR only for scanned pages within one mixed doc) is a future thickening;
    today a mixed doc is best served by forcing ``engine='vl-ocr'``.
    """
    if engine not in ENGINES:
        msg = f"unknown engine {engine!r}; expected one of {', '.join(ENGINES)}"
        raise DocsToMarkdownError(msg)

    async def _vl_ocr() -> tuple[str, tuple[OcrPage, ...]]:
        return await _vl_ocr_markdown(client, data=data, model=vlocr_model, gpu=gpu, scale=scale, render=render)

    if engine == "vl-ocr":
        try:
            markdown, ocr_pages = await _vl_ocr()
        except SIEError as exc:
            raise _vl_ocr_failed(vlocr_model, exc, docling="") from exc
        if not markdown.strip():
            msg = f"VL-OCR model {vlocr_model!r} returned no text for {len(ocr_pages)} page(s)"
            raise DocsToMarkdownError(msg)
        return _vl_ocr_result(markdown, ocr_pages)

    # Honor ``ocr`` only when Docling is pinned; in ``auto`` VL-OCR is the OCR path.
    docling_ocr = ocr and engine == "docling"
    if ocr and not docling_ocr:
        # Surface the override so a caller who set ocr=True doesn't silently wonder
        # why Docling's built-in OCR never ran (VL-OCR fallback owns scans in auto).
        logger.debug("ocr=True ignored under engine=%r; VL-OCR fallback owns OCR in auto", engine)
    try:
        docling = await _docling_markdown(client, data=data, fmt=fmt, ocr=docling_ocr, model=docling_model, gpu=gpu)
    except DocsToMarkdownError as docling_error:
        # Docling refused (e.g. no text layer). For a rasterizable input, try VL-OCR
        # before giving up; otherwise the error stands.
        if engine == "auto" and is_renderable(data):
            docling_note = f"Docling failed ({docling_error})"
            try:
                vl_markdown, ocr_pages = await _vl_ocr()
            except (DocsToMarkdownError, SIEError) as exc:
                raise _vl_ocr_failed(vlocr_model, exc, docling=docling_note) from exc
            if vl_markdown.strip():
                return _vl_ocr_result(vl_markdown, ocr_pages)
            msg = f"{docling_note}, and the VL-OCR fallback model {vlocr_model!r} returned no text"
            raise DocsToMarkdownError(msg) from docling_error
        raise

    markdown = docling.markdown
    if engine == "auto" and _looks_text_poor(markdown) and is_renderable(data):
        try:
            vl_markdown, ocr_pages = await _vl_ocr()
        except (DocsToMarkdownError, SIEError) as exc:
            # Docling found almost no text, so this is most likely a scan and the
            # VL-OCR text was the real result. Returning Docling's near-empty
            # markdown as a success would hide that the document was never read.
            note = f"Docling returned only {len(markdown.strip())} characters"
            raise _vl_ocr_failed(vlocr_model, exc, docling=note) from exc
        # Only prefer VL-OCR when it actually recovered more text than Docling.
        if len(vl_markdown.strip()) > len(markdown.strip()):
            return _vl_ocr_result(vl_markdown, ocr_pages)
        if not markdown.strip():
            msg = f"neither Docling nor the VL-OCR fallback model {vlocr_model!r} returned any text"
            raise DocsToMarkdownError(msg)

    return docling


def _vl_ocr_result(markdown: str, ocr_pages: tuple[OcrPage, ...]) -> RouteResult:
    return RouteResult(markdown=markdown, engine="vl-ocr", pages=len(ocr_pages), ocr_pages=ocr_pages)


def _vl_ocr_failed(model: str, exc: Exception, *, docling: str) -> DocsToMarkdownError:
    """Explain a failed VL-OCR call: what Docling returned, and VL-OCR's own error.

    The ``SIE_MCP_VLOCR_MODEL`` hint is given only when the model was not found; a
    page cap, a render error or a cold-start timeout is not fixed by changing it.
    """
    prefix = f"{docling}, and the VL-OCR" if docling else "The VL-OCR"
    msg = f"{prefix} model {model!r} failed: {exc}"
    if is_model_not_found(exc):
        msg += ". Set SIE_MCP_VLOCR_MODEL to a VL-OCR model your SIE deployment serves"
    return DocsToMarkdownError(msg)


def is_model_not_found(exc: BaseException) -> bool:
    """Whether the cluster said the model isn't there.

    The native endpoints send ``MODEL_NOT_FOUND``; the OpenAI-shaped chat and
    generate endpoints send ``model_not_found``.
    """
    return isinstance(exc, RequestError) and (exc.code or "").upper() == "MODEL_NOT_FOUND"


def _looks_text_poor(markdown: str) -> bool:
    """Heuristic: Docling produced too little text to be a born-digital extraction."""
    return len(markdown.strip()) < _NEAR_EMPTY_MARKDOWN_CHARS
