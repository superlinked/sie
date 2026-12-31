from __future__ import annotations

import io
import re
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pypdfium2 as pdfium
import pytest
import yaml
from docling.datamodel.base_models import Cluster, ConversionStatus, InputFormat, LayoutPrediction, Page
from docling_core.types.doc import BoundingBox, DocItemLabel, DoclingDocument, TableCell, TableData
from huggingface_hub.utils import filter_repo_objects
from PIL import Image
from sie_sdk.cache import HF_IGNORE_PATTERNS, HF_LEGACY_WEIGHT_PATTERNS
from sie_server.adapters.docling.adapter import _RAPIDOCR_PP_OCRV4_DETECTOR, _TINY_PDF_BYTES, DoclingAdapter
from sie_server.adapters.docling.pipeline import NoAutotunePdfPipeline, document_timeout_s
from sie_server.config.model import ModelConfig
from sie_server.types.inputs import Item

DOCLING_CONFIG = Path(__file__).resolve().parents[2] / "models" / "docling.yaml"


def test_catalog_download_keeps_the_ocr_detector() -> None:
    config = ModelConfig.model_validate(yaml.safe_load(DOCLING_CONFIG.read_text(encoding="utf-8")))
    ignore_patterns = (
        HF_IGNORE_PATTERNS + HF_LEGACY_WEIGHT_PATTERNS
        if config.hf_ignore_patterns is None
        else config.hf_ignore_patterns
    )
    detector = _RAPIDOCR_PP_OCRV4_DETECTOR.as_posix()
    assert list(filter_repo_objects([detector], ignore_patterns=ignore_patterns)) == [detector]


def _pdf(page_count: int) -> bytes:
    """Return a PDF with ``page_count`` copies of one page."""
    document = pdfium.PdfDocument.new()
    source = pdfium.PdfDocument(_TINY_PDF_BYTES)
    for _ in range(page_count):
        document.import_pages(source)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _docling_with_layout(
    monkeypatch: pytest.MonkeyPatch, before_page: Callable[[int], None], **limits: float
) -> DoclingAdapter:
    """Build an adapter on Docling's real PDF pipeline without model files.

    One stand-in takes the place of the layout and the table model. It calls
    ``before_page`` with the number of each page and marks the page as one text,
    so ``_pages_in`` can read from the result which pages it holds.
    """

    def _layout(_result: Any, pages: Iterable[Page]) -> Iterable[Page]:
        for page in pages:
            before_page(page.page_no)
            assert page.size is not None
            box = BoundingBox(l=0, t=0, r=page.size.width, b=page.size.height)
            cluster = Cluster(id=0, label=DocItemLabel.TEXT, bbox=box)
            page.predictions.layout = LayoutPrediction(clusters=[cluster])
            yield page

    def _no_tables(_result: Any, pages: Iterable[Page]) -> Iterable[Page]:
        return pages

    pipeline = "docling.pipeline.standard_pdf_pipeline"
    monkeypatch.setattr(f"{pipeline}.get_layout_factory", lambda **_: MagicMock(create_instance=lambda **_: _layout))
    monkeypatch.setattr(
        f"{pipeline}.get_table_structure_factory", lambda **_: MagicMock(create_instance=lambda **_: _no_tables)
    )
    adapter = DoclingAdapter(**{"document_timeout_s": 60.0, **limits})
    adapter._loaded = True
    adapter._device = "cpu"
    return adapter


def _pages_in(document: dict[str, Any]) -> list[int]:
    return [text["prov"][0]["page_no"] for text in document["texts"]]


class TestDocumentReadInPart:
    def test_a_document_that_is_read_to_its_end_names_no_missing_pages(self, monkeypatch: pytest.MonkeyPatch) -> None:
        adapter = _docling_with_layout(monkeypatch, lambda _page: None)

        out = adapter.extract([Item(document={"data": _pdf(6), "format": "pdf"})])

        assert out.errors is None
        assert out.pages == [6]
        assert out.data is not None
        assert _pages_in(out.data[0]["document"]) == [1, 2, 3, 4, 5, 6]
        assert "missing_pages" not in out.data[0]

    def test_a_document_that_runs_out_of_time_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _slow_from_page_5(page: int) -> None:
            if page > 4:
                time.sleep(3)

        adapter = _docling_with_layout(monkeypatch, _slow_from_page_5, document_timeout_s=2)

        out = adapter.extract([Item(document={"data": _pdf(6), "format": "pdf"})])

        assert out.data == [{}]
        assert out.pages == [0]
        assert out.errors is not None
        assert out.errors[0] is not None
        assert out.errors[0].code == "INPUT_TOO_LONG"
        # A page can share its batch with a slow one, so the number is not fixed.
        assert re.fullmatch(
            r"Only [0-4] of 6 pages were read in the 2 seconds that a document may take\. Send it in smaller parts\.",
            out.errors[0].message,
        )

    @pytest.mark.parametrize(("page_count", "advice"), [(1, ""), (2, " Send it in smaller parts.")])
    def test_a_document_without_a_finished_page_fails(
        self, monkeypatch: pytest.MonkeyPatch, page_count: int, advice: str
    ) -> None:
        adapter = _docling_with_layout(monkeypatch, lambda _page: time.sleep(1), document_timeout_s=0.2)

        out = adapter.extract([Item(document={"data": _pdf(page_count), "format": "pdf"})])

        assert out.data == [{}]
        assert out.pages == [0]
        assert out.errors is not None
        assert out.errors[0] is not None
        assert out.errors[0].code == "INPUT_TOO_LONG"
        assert out.errors[0].message == (
            f"Only 0 of {page_count} pages were read in the 0.2 seconds that a document may take.{advice}"
        )

    def test_a_request_gets_the_time_it_asks_for_up_to_the_cap(self, monkeypatch: pytest.MonkeyPatch) -> None:
        adapter = _docling_with_layout(
            monkeypatch, lambda _page: time.sleep(1), document_timeout_s=0.2, max_document_timeout_s=30
        )
        items = [Item(document={"data": _pdf(1), "format": "pdf"})]

        def _error(options: dict[str, Any] | None) -> str | None:
            out = adapter.extract(items, options=options)
            assert out.pages == [0 if out.errors else 1]
            return out.errors[0].message if out.errors and out.errors[0] else None

        assert _error({"document_timeout_s": 30}) is None
        assert "in the 0.2 seconds" in (_error(None) or "")
        assert "in the 0.1 seconds" in (_error({"document_timeout_s": 0.1}) or "")
        adapter._max_document_timeout_s = 0.3
        assert "in the 0.3 seconds" in (_error({"document_timeout_s": 600}) or "")
        for unusable in (0, -1, True, "90", float("nan"), 10**400):
            assert _error({"document_timeout_s": unusable}) == "document_timeout_s must be a positive finite number"
        (converter,) = adapter._converters.values()
        assert len(converter.initialized_pipelines) == 1, "the models are loaded once"

    def test_a_request_keeps_its_limit_when_loading_the_models_failed_before(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        adapter = _docling_with_layout(
            monkeypatch, lambda _page: time.sleep(1), document_timeout_s=0.2, max_document_timeout_s=30
        )
        items = [Item(document={"data": _pdf(1), "format": "pdf"})]
        load = NoAutotunePdfPipeline.__init__
        faults = [RuntimeError("out of memory")]

        def _load(pipeline: NoAutotunePdfPipeline, pipeline_options: Any) -> None:
            if faults:
                raise faults.pop()
            load(pipeline, pipeline_options)

        monkeypatch.setattr(NoAutotunePdfPipeline, "__init__", _load)

        failed = adapter.extract(items, options={"document_timeout_s": 30})
        read = adapter.extract(items, options={"document_timeout_s": 30})

        assert failed.errors is not None
        assert failed.errors[0] is not None
        assert failed.errors[0].message == "Document conversion failed"
        assert read.errors is None
        assert read.pages == [1]

    def test_html_with_a_limit_converts_without_the_pdf_models(self, monkeypatch: pytest.MonkeyPatch) -> None:
        adapter = DoclingAdapter(max_document_timeout_s=150)
        adapter._loaded = True
        adapter._device = "cpu"
        monkeypatch.setattr(
            "docling.pipeline.standard_pdf_pipeline.get_layout_factory",
            MagicMock(side_effect=RuntimeError("no models")),
        )

        out = adapter.extract(
            [Item(document={"data": b"<p>Hello</p>", "format": "html"})], options={"document_timeout_s": 150}
        )

        assert out.errors is None
        assert out.data is not None
        assert "Hello" in out.data[0]["text"]

    def test_pages_that_fail_are_named_next_to_the_others(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _fail_from_page_5(page: int) -> None:
            if page > 4:
                raise RuntimeError("layout failed")

        adapter = _docling_with_layout(monkeypatch, _fail_from_page_5)

        out = adapter.extract([Item(document={"data": _pdf(6), "format": "pdf"})])

        assert out.errors is None
        assert out.data is not None
        found = _pages_in(out.data[0]["document"])
        missing = out.data[0]["missing_pages"]
        assert found + missing == [1, 2, 3, 4, 5, 6]
        # A failed page takes its batch with it. A batch has at most four pages,
        # so page 1 is never in one with page 5.
        assert 1 in found
        assert {5, 6} <= set(missing)
        assert out.pages == [len(found)]


def _make_adapter(*, ocr_factory: Any = None) -> tuple[DoclingAdapter, MagicMock]:
    """Build a loaded adapter whose `_make_converter` returns mocks.

    Returns the adapter and the patched factory so tests can inspect calls.
    Each invocation of the factory yields a *new* MagicMock-backed converter;
    the adapter caches them via `_get_converter` so within a single
    `ocr_enabled` value only the first extract triggers a build.
    """
    adapter = DoclingAdapter()
    adapter._loaded = True

    factory = MagicMock(name="_make_converter")

    def _new_converter(*, ocr_enabled: bool) -> MagicMock:
        if ocr_enabled and ocr_factory is not None:
            return ocr_factory(ocr_enabled=ocr_enabled)
        tag = "ocr" if ocr_enabled else "default"
        return _stub_converter(tag)

    factory.side_effect = _new_converter
    adapter._make_converter = factory  # type: ignore[method-assign]
    return adapter, factory


def _stub_converter(tag: str) -> MagicMock:
    """Return a MagicMock that mimics DocumentConverter.convert() return shape."""
    converter = MagicMock(name=f"DocumentConverter[{tag}]")

    def _convert(stream: Any, **_kwargs: Any) -> MagicMock:
        result = MagicMock()
        result.status = ConversionStatus.SUCCESS
        result.document.export_to_text.return_value = f"text:{tag}"
        result.document.export_to_markdown.return_value = f"# md:{tag}"
        result.document.export_to_dict.return_value = {"name": stream.name}
        result.document.num_pages.return_value = 0
        result.pages = []
        return result

    converter.convert.side_effect = _convert
    return converter


class TestDoclingExtract:
    @pytest.mark.parametrize("format_hint", ["png", "pdf"])
    def test_exports_recognized_text_nested_in_pictures(self, format_hint: str) -> None:
        document = DoclingDocument(name="scanned-receipt")
        document.add_text(label=DocItemLabel.TEXT, text="Receipt summary")
        picture = document.add_picture()
        document.add_text(label=DocItemLabel.TEXT, text="Coffee beans 9.40", parent=picture)
        document.add_text(label=DocItemLabel.TEXT, text="TOTAL 15.40", parent=picture)
        converter = MagicMock()
        converter.convert.return_value = SimpleNamespace(
            status=ConversionStatus.SUCCESS,
            document=document,
            pages=[object()],
            input=SimpleNamespace(format=InputFormat.IMAGE if format_hint == "png" else InputFormat.PDF),
        )
        adapter, _ = _make_adapter()
        adapter._make_converter = MagicMock(return_value=converter)  # type: ignore[method-assign]
        item = (
            Item(images=[{"data": b"image", "format": format_hint}])
            if format_hint == "png"
            else Item(document={"data": b"pdf", "format": format_hint})
        )

        out = adapter.extract([item], options={"ocr": True})

        assert out.errors is None
        assert out.pages == [1]
        assert out.data is not None
        for output_format in ("text", "markdown"):
            rendered = out.data[0][output_format]
            for expected in ("Receipt summary", "Coffee beans 9.40", "TOTAL 15.40"):
                assert rendered.count(expected) == 1
        assert out.data[0]["document"] == document.export_to_dict()

    def test_restores_unmapped_glyph_names_in_text_and_table_cells(self) -> None:
        leaked = "Net sales /dollarsign209,586, up 5/percentsign; x/dollarsigny; 10/eurosign"
        restored = "Net sales $209,586, up 5%; x$y; 10€"
        untouched = "See /design, /assign, /g36, /bulletsign and /usr/bin"
        document = DoclingDocument(name="annual-report")
        document.add_text(label=DocItemLabel.TEXT, text=leaked)
        document.add_text(label=DocItemLabel.TEXT, text=untouched)
        cell = TableCell(
            text="/dollarsign1,200",
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=0,
            end_col_offset_idx=1,
        )
        document.add_table(data=TableData(num_rows=1, num_cols=1, table_cells=[cell]))
        converter = MagicMock()
        converter.convert.return_value = SimpleNamespace(
            status=ConversionStatus.SUCCESS,
            document=document,
            pages=[object()],
            input=SimpleNamespace(format=InputFormat.PDF),
        )
        adapter, _ = _make_adapter()
        adapter._make_converter = MagicMock(return_value=converter)  # type: ignore[method-assign]

        out = adapter.extract([Item(document={"data": b"pdf", "format": "pdf"})])

        assert out.errors is None
        assert out.data is not None
        payload = out.data[0]
        for output_format in ("text", "markdown"):
            assert restored in payload[output_format]
            assert untouched in payload[output_format]
            assert "$1,200" in payload[output_format]
        texts = payload["document"]["texts"]
        assert [(text["text"], text["orig"]) for text in texts] == [(restored, restored), (untouched, untouched)]
        assert payload["document"]["tables"][0]["data"]["table_cells"][0]["text"] == "$1,200"

    @pytest.mark.parametrize(
        ("leaked", "restored"),
        [
            pytest.param("1990 /u2014 2000", "1990 — 2000", id="four-digit"),
            pytest.param("let /u1D465 be", "let \U0001d465 be", id="five-digit"),
            pytest.param("2/u1D4652 + /u1D466/u1D467", "2\U0001d4652 + \U0001d466\U0001d467", id="glued-to-digits"),
            pytest.param(
                "/u20142 and pages 10/u201320", "\u20142 and pages 10\u201320", id="four-digit-glued-to-digits"
            ),
            pytest.param("/u1D465C or /u1D465x", "\U0001d465C or \U0001d465x", id="glued-to-letters"),
            pytest.param("H/u1ECCC and /u1F002", "H\u1eccC and \u1f002", id="bmp-glued-to-hex-digits"),
            pytest.param("/u0041BC", "ABC", id="four-digit-glued-to-hex-letters"),
            pytest.param("/uD835/uDC65", "/uD835/uDC65", id="surrogates"),
            pytest.param("/u12, /u1d465, /uFFG0", "/u12, /u1d465, /uFFG0", id="invalid"),
        ],
    )
    def test_restores_unicode_glyph_names(self, leaked: str, restored: str) -> None:
        document = DoclingDocument(name="paper")
        document.add_text(label=DocItemLabel.TEXT, text=leaked)
        cell = TableCell(
            text=leaked,
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=0,
            end_col_offset_idx=1,
        )
        document.add_table(data=TableData(num_rows=1, num_cols=1, table_cells=[cell]))
        converter = MagicMock()
        converter.convert.return_value = SimpleNamespace(
            status=ConversionStatus.SUCCESS,
            document=document,
            pages=[object()],
            input=SimpleNamespace(format=InputFormat.PDF),
        )
        adapter, _ = _make_adapter()
        adapter._make_converter = MagicMock(return_value=converter)  # type: ignore[method-assign]

        out = adapter.extract([Item(document={"data": b"pdf", "format": "pdf"})])

        assert out.errors is None
        assert out.data is not None
        payload = out.data[0]
        assert restored in payload["text"]
        text = payload["document"]["texts"][0]
        assert (text["text"], text["orig"]) == (restored, restored)
        assert payload["document"]["tables"][0]["data"]["table_cells"][0]["text"] == restored

    @pytest.mark.parametrize("input_format", [InputFormat.HTML, InputFormat.DOCX, InputFormat.IMAGE])
    def test_keeps_glyph_name_text_from_non_pdf_inputs(self, input_format: InputFormat) -> None:
        literal = "Static files live under /dollarsign-assets"
        document = DoclingDocument(name="site")
        document.add_text(label=DocItemLabel.TEXT, text=literal)
        converter = MagicMock()
        converter.convert.return_value = SimpleNamespace(
            status=ConversionStatus.SUCCESS,
            document=document,
            pages=[object()],
            input=SimpleNamespace(format=input_format),
        )
        adapter, _ = _make_adapter()
        adapter._make_converter = MagicMock(return_value=converter)  # type: ignore[method-assign]

        out = adapter.extract([Item(document={"data": b"document", "format": input_format.value})])

        assert out.errors is None
        assert out.data is not None
        for output_format in ("text", "markdown"):
            assert literal in out.data[0][output_format]
        assert out.data[0]["document"]["texts"][0]["text"] == literal

    def test_returns_text_markdown_and_document(self) -> None:
        adapter, _ = _make_adapter()

        out = adapter.extract([Item(document={"data": b"%PDF-1.4 fake", "format": "pdf"})])

        assert out.batch_size == 1
        assert out.entities == [[]]
        assert out.data is not None
        assert out.data[0]["text"] == "text:default"
        assert out.data[0]["markdown"] == "# md:default"
        assert out.data[0]["document"] == {"name": "document.pdf"}

    def test_passes_supported_conversion_limits(self) -> None:
        adapter, _ = _make_adapter()

        adapter.extract([Item(document={"data": b"%PDF", "format": "pdf"})])

        converter = adapter._converters[False]
        kwargs = converter.convert.call_args.kwargs
        assert kwargs == {
            "raises_on_error": False,
            "max_num_pages": 100,
            "max_file_size": 16 * 1024 * 1024,
        }

    def test_surfaces_real_page_count_for_metering(self) -> None:
        # §7 parse dimension: the adapter reads the processed ConversionResult pages
        # and surfaces them on ExtractOutput.pages so the result
        # seam can bill "$ per 1k pages".
        adapter = DoclingAdapter()
        adapter._loaded = True

        def _paged_converter(*, ocr_enabled: bool) -> MagicMock:
            _ = ocr_enabled
            converter = MagicMock(name="DocumentConverter[paged]")

            def _convert(stream: Any, **_kwargs: Any) -> MagicMock:
                result = MagicMock()
                result.status = ConversionStatus.SUCCESS
                result.document.export_to_text.return_value = "text"
                result.document.export_to_markdown.return_value = "# md"
                result.document.export_to_dict.return_value = {"name": stream.name}
                result.document.num_pages.return_value = 3
                result.pages = [object(), object(), object()]
                return result

            converter.convert.side_effect = _convert
            return converter

        adapter._make_converter = MagicMock(side_effect=_paged_converter)  # type: ignore[method-assign]

        out = adapter.extract([Item(document={"data": b"%PDF-1.4 fake", "format": "pdf"})])

        assert out.pages == [3]

    def test_partial_conversion_uses_processed_pages_not_document_pages(self) -> None:
        adapter = DoclingAdapter()
        adapter._loaded = True
        converter = MagicMock()
        document = MagicMock()
        document.export_to_text.return_value = "text"
        document.export_to_markdown.return_value = "# md"
        document.export_to_dict.return_value = {}
        document.num_pages.return_value = 5
        converter.convert.return_value = SimpleNamespace(
            status=ConversionStatus.PARTIAL_SUCCESS,
            document=document,
            pages=[SimpleNamespace(page_no=1), SimpleNamespace(page_no=4)],
            errors=[],
            input=SimpleNamespace(format=InputFormat.PDF, page_count=5),
        )
        adapter._make_converter = MagicMock(return_value=converter)  # type: ignore[method-assign]

        out = adapter.extract([Item(document={"data": b"%PDF", "format": "pdf"})])

        assert out.pages == [2]
        assert out.data is not None
        assert out.data[0]["text"] == "text"
        assert out.data[0]["missing_pages"] == [2, 3, 5]
        assert out.errors is None

    def test_failed_conversion_retains_processed_pages(self) -> None:
        adapter = DoclingAdapter()
        adapter._loaded = True
        converter = MagicMock()
        document = MagicMock()
        converter.convert.return_value = SimpleNamespace(
            status=ConversionStatus.FAILURE,
            document=document,
            pages=[object(), object()],
        )
        adapter._make_converter = MagicMock(return_value=converter)  # type: ignore[method-assign]

        out = adapter.extract([Item(document={"data": b"%PDF", "format": "pdf"})])

        assert out.data == [{}]
        assert out.pages == [2]
        assert out.errors is not None
        assert out.errors[0] is not None
        assert out.errors[0].code == "INFERENCE_ERROR"
        assert out.errors[0].message == "Document conversion failed"
        document.export_to_text.assert_not_called()

    def test_export_failure_retains_pages_and_sanitizes_error(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        adapter = DoclingAdapter()
        adapter._loaded = True
        converter = MagicMock()
        document = MagicMock()
        document.export_to_text.side_effect = RuntimeError("customer-42 secret")
        converter.convert.return_value = SimpleNamespace(
            status=ConversionStatus.SUCCESS,
            document=document,
            pages=[object(), object(), object()],
            input=SimpleNamespace(format=InputFormat.PDF),
        )
        adapter._make_converter = MagicMock(return_value=converter)  # type: ignore[method-assign]

        out = adapter.extract([Item(id="private-id", document={"data": b"%PDF", "format": "pdf"})])

        assert out.data == [{}]
        assert out.pages == [3]
        assert out.errors is not None
        assert out.errors[0] is not None
        assert out.errors[0].message == "Document export failed"
        assert "customer-42" not in caplog.text
        assert "private-id" not in caplog.text

    def test_empty_processed_pages_do_not_fall_back_to_document_page_count(self) -> None:
        adapter = DoclingAdapter()
        adapter._loaded = True
        converter = MagicMock()
        document = MagicMock()
        document.export_to_text.return_value = "text"
        document.export_to_markdown.return_value = "# md"
        document.export_to_dict.return_value = {}
        document.num_pages.return_value = 4
        converter.convert.return_value = SimpleNamespace(
            status=ConversionStatus.SUCCESS,
            document=document,
            pages=[],
            input=SimpleNamespace(format=InputFormat.PDF),
        )
        adapter._make_converter = MagicMock(return_value=converter)  # type: ignore[method-assign]

        out = adapter.extract([Item(document={"data": b"%PDF", "format": "pdf"})])

        assert out.pages == [0]

    def test_image_input_emits_pages_without_generic_image_units(self) -> None:
        adapter, _ = _make_adapter()
        item = Item(images=[{"data": b"png", "format": "png"}])

        assert adapter.count_input_images([item]) is None

    def test_per_item_error_reports_zero_pages(self) -> None:
        # A per-item failure before parsing surfaces authoritative zero pages,
        # allowing settlement to release the admission reserve.
        adapter, _ = _make_adapter()

        out = adapter.extract([Item(text="no document here")])

        assert out.data == [{}]
        assert out.errors is not None
        assert out.errors[0] is not None
        assert out.errors[0].code == "INVALID_INPUT"
        assert out.pages == [0]

    def test_format_hint_drives_stream_name(self) -> None:
        adapter, _ = _make_adapter()

        out = adapter.extract([Item(document={"data": b"<html></html>", "format": "html"})])

        assert out.data is not None
        assert out.data[0]["document"] == {"name": "document.html"}

    def test_missing_format_falls_back_to_generic_name(self) -> None:
        adapter, _ = _make_adapter()

        out = adapter.extract([Item(document={"data": b"raw"})])

        assert out.data is not None
        assert out.data[0]["document"] == {"name": "document"}

    def test_non_document_item_yields_per_item_error(self) -> None:
        adapter, factory = _make_adapter()

        out = adapter.extract([Item(text="just text, no document")])

        assert out.data == [{}]
        assert out.errors is not None
        assert out.errors[0] is not None
        assert out.errors[0].code == "INVALID_INPUT"
        # No converter is constructed for a malformed item
        factory.assert_not_called()

    def test_image_only_item_routes_to_converter(self) -> None:
        adapter, factory = _make_adapter()

        out = adapter.extract([Item(images=[{"data": b"\x89PNG\r\n\x1a\nfake", "format": "png"}])])

        assert out.data is not None
        assert out.data[0]["text"] == "text:default"
        # Stream name should reflect the image format hint
        assert out.data[0]["document"] == {"name": "document.png"}
        factory.assert_called_once_with(ocr_enabled=False)

    @pytest.mark.parametrize("field", ["images", "document"])
    def test_a_photo_reaches_docling_upright(self, field: str) -> None:
        exif = Image.Exif()
        exif[0x0112] = 6
        stored = io.BytesIO()
        Image.new("RGB", (32, 64), "white").save(stored, "JPEG", exif=exif)
        media: dict[str, Any] = {"data": stored.getvalue(), "format": "jpeg"}
        adapter, _ = _make_adapter()
        converter = _stub_converter("default")
        adapter._make_converter = MagicMock(return_value=converter)  # type: ignore[method-assign]

        adapter.extract([Item(images=[media]) if field == "images" else Item(document=media)])  # type: ignore[arg-type]

        photo = Image.open(converter.convert.call_args.args[0].stream)
        assert photo.size == (64, 32)
        assert photo.getexif().get(0x0112, 1) == 1

    @pytest.mark.parametrize("over_the_limit", [False, True])
    def test_the_size_limit_is_for_the_photo_as_it_was_sent(self, over_the_limit: bool) -> None:
        exif = Image.Exif()
        exif[0x0112] = 6
        stored = io.BytesIO()
        Image.effect_noise((64, 128), 80).save(stored, "JPEG", exif=exif, quality=20)
        sent = stored.getvalue()
        adapter, _ = _make_adapter()
        adapter._max_file_size_bytes = len(sent) - over_the_limit
        converter = _stub_converter("default")
        adapter._make_converter = MagicMock(return_value=converter)  # type: ignore[method-assign]

        adapter.extract([Item(images=[{"data": sent, "format": "jpeg"}])])

        converted = converter.convert.call_args.args[0].stream.getvalue()
        limit = converter.convert.call_args.kwargs["max_file_size"]
        if over_the_limit:
            assert converted == sent
            assert len(converted) > limit
        else:
            assert len(sent) < len(converted) <= limit

    def test_image_without_format_defaults_to_png_name(self) -> None:
        adapter, _ = _make_adapter()

        out = adapter.extract([Item(images=[{"data": b"\x89PNG"}])])

        assert out.data is not None
        # When no format is supplied, the adapter defaults to "png" so Docling
        # has a usable extension hint.
        assert out.data[0]["document"] == {"name": "document.png"}

    def test_document_wins_when_both_document_and_images_present(self) -> None:
        adapter, _ = _make_adapter()

        out = adapter.extract(
            [
                Item(
                    document={"data": b"%PDF-1.4 real", "format": "pdf"},
                    images=[
                        {"data": b"\x89PNG ignored-1", "format": "png"},
                        {"data": b"\x89PNG ignored-2", "format": "png"},
                    ],
                )
            ]
        )

        assert out.data is not None
        # Document path uses ``document.pdf`` stream name; image path would
        # have produced ``document.png``.
        assert out.data[0]["document"] == {"name": "document.pdf"}

    def test_document_with_non_bytes_data_yields_typed_invalid_input(self) -> None:
        # A base64-str ``document.data`` (the queue path builds Item from an
        # unvalidated dict, so a str can slip past the wire boundary) must
        # surface a typed 400 describing the bytes-contract violation — NOT the
        # contradictory image-branch "Document or image input is required",
        # which denies the document the caller actually sent.
        adapter, factory = _make_adapter()

        # A str where the DocumentInput contract wants bytes; cast keeps the
        # test type-correct while still exercising the queue-path violation.
        malformed = cast("Any", {"data": "%PDF-1.4 base64-str-not-bytes", "format": "pdf"})
        out = adapter.extract([Item(document=malformed)])

        assert out.data == [{}]
        assert out.errors is not None
        assert out.errors[0] is not None
        assert out.errors[0].code == "INVALID_INPUT"
        assert "bytes" in out.errors[0].message
        assert out.errors[0].message != "Document or image input is required"
        # The item never reaches conversion, so no converter is built.
        factory.assert_not_called()

    def test_neither_document_nor_image_yields_per_item_error(self) -> None:
        adapter, factory = _make_adapter()

        out = adapter.extract([Item(text="just text")])

        assert out.data == [{}]
        assert out.errors is not None
        assert out.errors[0] is not None
        assert out.errors[0].code == "INVALID_INPUT"
        assert out.errors[0].message == "Document or image input is required"
        factory.assert_not_called()

    def test_empty_images_list_yields_per_item_error(self) -> None:
        adapter, factory = _make_adapter()

        out = adapter.extract([Item(images=[])])

        assert out.data == [{}]
        assert out.errors is not None
        assert out.errors[0] is not None
        assert out.errors[0].code == "INVALID_INPUT"
        assert out.errors[0].message == "Document or image input is required"
        factory.assert_not_called()

    def test_multiple_images_yield_typed_invalid_input(self) -> None:
        adapter, factory = _make_adapter()

        out = adapter.extract(
            [
                Item(
                    images=[
                        {"data": b"page-1", "format": "png"},
                        {"data": b"page-2", "format": "png"},
                    ]
                )
            ]
        )

        assert out.data == [{}]
        assert out.errors is not None
        assert out.errors[0] is not None
        assert out.errors[0].code == "INVALID_INPUT"
        assert out.errors[0].message == "Docling OCR requires exactly one image per item"
        factory.assert_not_called()

    def test_per_item_failure_does_not_poison_batch(self) -> None:
        adapter = DoclingAdapter()
        adapter._loaded = True

        converter = MagicMock(name="DocumentConverter[shared]")

        def _good_result(name: str, stream_name: str) -> MagicMock:
            r = MagicMock()
            r.status = ConversionStatus.SUCCESS
            r.document.export_to_text.return_value = f"text:{name}"
            r.document.export_to_markdown.return_value = f"# md:{name}"
            r.document.export_to_dict.return_value = {"name": stream_name}
            return r

        calls = {"n": 0}

        def _convert_side_effect(stream: Any, **_kwargs: Any) -> MagicMock:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("boom")
            return _good_result(f"doc{calls['n']}", stream.name)

        converter.convert.side_effect = _convert_side_effect
        factory = MagicMock(name="_make_converter", return_value=converter)
        adapter._make_converter = factory  # type: ignore[method-assign]

        out = adapter.extract(
            [
                Item(document={"data": b"a", "format": "pdf"}),
                Item(document={"data": b"b", "format": "pdf"}),
                Item(document={"data": b"c", "format": "pdf"}),
            ]
        )

        assert out.data is not None
        assert [d.get("text") for d in out.data] == ["text:doc1", None, "text:doc3"]
        assert out.errors is not None
        assert out.errors[0] is None
        assert out.errors[1] is not None
        assert out.errors[1].message == "Document conversion failed"
        assert out.errors[2] is None
        assert factory.call_count == 1  # converter built once, not three times

    def test_extract_before_load_raises(self) -> None:
        adapter = DoclingAdapter()
        with pytest.raises(RuntimeError, match="load"):
            adapter.extract([Item(document={"data": b"x"})])

    def test_ocr_opt_in_passes_flag_to_factory(self) -> None:
        adapter, factory = _make_adapter()

        adapter.extract([Item(document={"data": b"x", "format": "pdf"})], options={"ocr": True})
        adapter.extract([Item(document={"data": b"x", "format": "pdf"})], options={"ocr": True})

        # Cache means we built once even though we extracted twice.
        assert factory.call_count == 1
        assert factory.call_args.kwargs == {"ocr_enabled": True}

    def test_ocr_default_off_passes_false(self) -> None:
        adapter, factory = _make_adapter()

        adapter.extract([Item(document={"data": b"x", "format": "pdf"})])

        assert factory.call_count == 1
        assert factory.call_args.kwargs == {"ocr_enabled": False}

    def test_batch_reuses_cached_converter(self) -> None:
        adapter, factory = _make_adapter()

        items = [Item(document={"data": b"x", "format": "pdf"}) for _ in range(3)]
        out = adapter.extract(items)

        assert out.batch_size == 3
        # One cached converter shared across the whole batch.
        assert factory.call_count == 1
        assert factory.call_args.kwargs == {"ocr_enabled": False}

    def test_extract_caches_converter_across_calls(self) -> None:
        adapter, factory = _make_adapter()
        adapter.extract([Item(document={"data": b"x", "format": "pdf"})])
        adapter.extract([Item(document={"data": b"y", "format": "pdf"})])
        assert factory.call_count == 1

    def test_extract_caches_per_ocr_key(self) -> None:
        adapter, factory = _make_adapter()
        adapter.extract([Item(document={"data": b"x", "format": "pdf"})])  # ocr=False
        adapter.extract([Item(document={"data": b"y", "format": "pdf"})], options={"ocr": True})  # ocr=True
        assert factory.call_count == 2
        adapter.extract([Item(document={"data": b"z", "format": "pdf"})])  # ocr=False (cached)
        assert factory.call_count == 2


class TestDoclingSpec:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_num_pages": 0},
            {"max_num_pages": True},
            {"max_num_pages": 1.5},
            {"max_file_size_bytes": -1},
            {"max_file_size_bytes": False},
            {"document_timeout_s": 0},
            {"document_timeout_s": float("nan")},
            {"document_timeout_s": float("inf")},
            {"document_timeout_s": True},
            {"max_document_timeout_s": 0},
        ],
    )
    def test_conversion_limits_fail_closed(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="must be a positive"):
            DoclingAdapter(**kwargs)

    @pytest.mark.parametrize("ocr", [False, True])
    def test_the_profile_lets_a_document_or_image_ask_for_150_seconds(self, ocr: bool) -> None:
        config = ModelConfig.model_validate(yaml.safe_load(DOCLING_CONFIG.read_text(encoding="utf-8")))
        adapter = DoclingAdapter(**config.profiles["default"].adapter_options.loadtime)
        adapter._loaded = True
        converter = _stub_converter("any")
        convert = converter.convert.side_effect
        limits = []

        def _convert(stream: Any, **kwargs: Any) -> MagicMock:
            limits.append(document_timeout_s.get())
            return convert(stream, **kwargs)

        converter.convert.side_effect = _convert
        adapter._make_converter = MagicMock(return_value=converter)  # type: ignore[method-assign]
        pdf = Item(document={"data": _TINY_PDF_BYTES, "format": "pdf"})
        image = Item(images=[{"data": b"image", "format": "png"}])

        adapter.extract([pdf, image], options={"ocr": ocr, "document_timeout_s": 600})
        adapter.extract([pdf, image], options={"ocr": ocr})

        assert limits == [150, 150, 90, 90]

    def test_the_cap_is_not_below_the_limit(self) -> None:
        with pytest.raises(ValueError, match="at least document_timeout_s"):
            DoclingAdapter(document_timeout_s=90, max_document_timeout_s=60)

    def test_capabilities(self) -> None:
        adapter = DoclingAdapter()
        assert adapter.capabilities.inputs == ["document", "image"]
        assert adapter.capabilities.outputs == ["json"]

    def test_unload_clears_converter_cache(self) -> None:
        adapter, _factory = _make_adapter()
        adapter.extract([Item(document={"data": b"x", "format": "pdf"})])
        assert adapter._converters  # populated
        assert adapter._loaded

        adapter.unload()  # must not raise
        assert adapter._converters == {}
        assert not adapter._loaded

        with pytest.raises(RuntimeError, match=r"load.* before extract"):
            adapter.extract([Item(document={"data": b"x", "format": "pdf"})])

    def test_staged_artifact_prewarm_fails_closed(self, tmp_path: Path) -> None:
        adapter = DoclingAdapter(package_artifact_root=tmp_path)
        adapter._make_converter = MagicMock(side_effect=RuntimeError("missing staged model"))  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="staged artifact initialization failed"):
            adapter.load("cpu")

        assert not adapter._loaded

    def test_staged_artifact_prewarm_exercises_ocr_converter(self, tmp_path: Path) -> None:
        """The OCR pre-warm is a probe, not a load gate (#2872).

        Missing OCR assets are an ``ocr``-profile dependency. They must not
        take down the born-digital ``default`` profile, which never opens an
        OCR file. The probe still runs, load() still succeeds, and the failed
        OCR converter is dropped so an ``ocr`` request rebuilds it.
        """
        adapter = DoclingAdapter(package_artifact_root=tmp_path)
        default_converter = _stub_converter("default")
        ocr_converter = _stub_converter("ocr")
        ocr_converter.convert.side_effect = FileNotFoundError("missing staged OCR model")
        adapter._make_converter = MagicMock(  # type: ignore[method-assign]
            side_effect=[default_converter, ocr_converter]
        )

        adapter.load("cpu")

        assert default_converter.convert.call_count == 1
        assert ocr_converter.convert.call_count == 1
        assert adapter._loaded
        # The default (non-OCR) converter stays cached; the failed OCR one does not.
        assert set(adapter._converters) == {False}

    def test_default_profile_survives_missing_ocr_assets(self, tmp_path: Path) -> None:
        """A born-digital parse still serves when only the OCR assets are missing."""
        adapter = DoclingAdapter(package_artifact_root=tmp_path)
        default_converter = _stub_converter("default")
        ocr_converter = _stub_converter("ocr")
        ocr_converter.convert.side_effect = FileNotFoundError("missing staged OCR model")
        adapter._make_converter = MagicMock(  # type: ignore[method-assign]
            side_effect=[default_converter, ocr_converter]
        )
        adapter.load("cpu")

        result = adapter.extract([Item(document={"data": b"%PDF-1.4", "format": "pdf"})])

        assert result.errors is None
        assert adapter._make_converter.call_count == 2  # cached default converter reused

    def test_local_model_source_is_used_as_artifact_root(self, tmp_path: Path) -> None:
        adapter = DoclingAdapter(model_name_or_path=tmp_path)

        assert adapter._resolve_artifacts_path() == tmp_path.resolve()

    def test_hub_model_source_resolves_exact_revision(self, tmp_path: Path) -> None:
        adapter = DoclingAdapter(
            model_name_or_path="superlinked/docling-artifacts",
            revision="a" * 40,
        )

        with patch("huggingface_hub.snapshot_download", return_value=str(tmp_path)) as download:
            assert adapter._resolve_artifacts_path() == tmp_path.resolve()

        download.assert_called_once_with(
            repo_id="superlinked/docling-artifacts",
            revision="a" * 40,
        )

    def test_ordinary_model_source_prewarm_fails_closed(self, tmp_path: Path) -> None:
        adapter = DoclingAdapter(model_name_or_path=tmp_path)
        adapter._make_converter = MagicMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("missing immutable model asset")
        )

        with pytest.raises(RuntimeError, match="staged artifact initialization failed"):
            adapter.load("cpu")

        assert not adapter._loaded

    def test_ordinary_and_package_artifact_sources_are_mutually_exclusive(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="exactly one"):
            DoclingAdapter(model_name_or_path=tmp_path, package_artifact_root=tmp_path)


class TestDoclingMakeConverter:
    def test_make_converter_no_ocr_passes_do_ocr_false(self) -> None:
        # Docling's PdfPipelineOptions defaults do_ocr=True, so we must pass
        # do_ocr=False explicitly on the default path — otherwise the `ocr`
        # profile is a no-op vs the default profile.
        adapter = DoclingAdapter()
        assert adapter._device is None

        with (
            patch("docling.document_converter.DocumentConverter") as mock_cls,
            patch("docling.datamodel.pipeline_options.PdfPipelineOptions") as mock_opts,
            patch("docling.document_converter.PdfFormatOption") as mock_fmt_opt,
            patch("docling.document_converter.ImageFormatOption"),
        ):
            adapter._make_converter(ocr_enabled=False)

        mock_opts.assert_called_once()
        kwargs = mock_opts.call_args.kwargs
        assert kwargs["do_ocr"] is False
        assert kwargs["document_timeout"] == 90.0
        # #2919: the recogniser language is pinned, never docling's ["chinese"]
        # default — word-joined English output was a defect on a billed profile.
        assert kwargs["ocr_options"].lang == ["en"]
        assert kwargs["ocr_options"].det_model_path is None
        mock_fmt_opt.assert_called_once()
        mock_cls.assert_called_once()
        assert "format_options" in mock_cls.call_args.kwargs

    def test_make_converter_ocr_passes_pdf_pipeline_options(self) -> None:
        adapter = DoclingAdapter()

        with (
            patch("docling.document_converter.DocumentConverter") as mock_cls,
            patch("docling.datamodel.pipeline_options.PdfPipelineOptions") as mock_opts,
            patch("docling.document_converter.PdfFormatOption") as mock_fmt_opt,
            patch("docling.document_converter.ImageFormatOption"),
        ):
            adapter._make_converter(ocr_enabled=True)

        mock_opts.assert_called_once()
        kwargs = mock_opts.call_args.kwargs
        assert kwargs["do_ocr"] is True
        assert kwargs["document_timeout"] == 90.0
        # #2919: the OCR profile serves the English RapidOCR set from the pinned
        # artifact revision; both language sets ship, so this stays a data flip.
        assert kwargs["ocr_options"].lang == ["en"]
        assert kwargs["ocr_options"].det_model_path is None
        mock_fmt_opt.assert_called_once()
        mock_cls.assert_called_once()
        assert "format_options" in mock_cls.call_args.kwargs

    def test_make_converter_passes_verified_staged_artifact_root(self, tmp_path: Path) -> None:
        adapter = DoclingAdapter(package_artifact_root=tmp_path)

        with (
            patch("docling.document_converter.DocumentConverter"),
            patch("docling.datamodel.pipeline_options.PdfPipelineOptions") as mock_opts,
            patch("docling.document_converter.PdfFormatOption"),
            patch("docling.document_converter.ImageFormatOption"),
        ):
            adapter._make_converter(ocr_enabled=False)

        assert mock_opts.call_args.kwargs["artifacts_path"] == tmp_path
        assert mock_opts.call_args.kwargs["ocr_options"].det_model_path == str(
            tmp_path / "RapidOcr/onnx/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx"
        )

    def test_make_converter_passes_resolved_ordinary_artifact_root(self, tmp_path: Path) -> None:
        adapter = DoclingAdapter(model_name_or_path=tmp_path)
        adapter._artifacts_path = adapter._resolve_artifacts_path()

        with (
            patch("docling.document_converter.DocumentConverter"),
            patch("docling.datamodel.pipeline_options.PdfPipelineOptions") as mock_opts,
            patch("docling.document_converter.PdfFormatOption"),
            patch("docling.document_converter.ImageFormatOption"),
        ):
            adapter._make_converter(ocr_enabled=True)

        assert mock_opts.call_args.kwargs["artifacts_path"] == tmp_path.resolve()
        assert mock_opts.call_args.kwargs["ocr_options"].det_model_path == str(
            tmp_path.resolve() / "RapidOcr/onnx/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx"
        )

    def test_make_converter_no_ocr_uses_accelerator_options_when_device_set(self) -> None:
        adapter = DoclingAdapter()
        adapter._device = "cuda"

        with (
            patch("docling.document_converter.DocumentConverter") as mock_cls,
            patch("docling.datamodel.pipeline_options.PdfPipelineOptions") as mock_opts,
            patch("docling.datamodel.accelerator_options.AcceleratorOptions") as mock_accel,
            patch("docling.document_converter.PdfFormatOption") as mock_fmt_opt,
            patch("docling.document_converter.ImageFormatOption"),
        ):
            adapter._make_converter(ocr_enabled=False)

        mock_accel.assert_called_once_with(device="cuda")
        kwargs = mock_opts.call_args.kwargs
        assert kwargs["accelerator_options"] is mock_accel.return_value
        assert kwargs["do_ocr"] is False
        mock_fmt_opt.assert_called_once()
        mock_cls.assert_called_once()
        assert "format_options" in mock_cls.call_args.kwargs

    def test_make_converter_ocr_threads_accelerator_options(self) -> None:
        adapter = DoclingAdapter()
        adapter._device = "cuda:0"

        with (
            patch("docling.document_converter.DocumentConverter") as mock_cls,
            patch("docling.datamodel.pipeline_options.PdfPipelineOptions") as mock_opts,
            patch("docling.datamodel.accelerator_options.AcceleratorOptions") as mock_accel,
            patch("docling.document_converter.PdfFormatOption"),
            patch("docling.document_converter.ImageFormatOption"),
        ):
            adapter._make_converter(ocr_enabled=True)

        mock_accel.assert_called_once_with(device="cuda:0")
        kwargs = mock_opts.call_args.kwargs
        assert kwargs.get("do_ocr") is True
        assert kwargs.get("accelerator_options") is mock_accel.return_value
        mock_cls.assert_called_once()

    @pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps", "cpu", "auto"])
    def test_make_converter_passes_known_device_strings_through(self, device: str) -> None:
        adapter = DoclingAdapter()
        adapter._device = device

        with (
            patch("docling.document_converter.DocumentConverter"),
            patch("docling.datamodel.pipeline_options.PdfPipelineOptions"),
            patch("docling.datamodel.accelerator_options.AcceleratorOptions") as mock_accel,
            patch("docling.document_converter.PdfFormatOption"),
            patch("docling.document_converter.ImageFormatOption"),
        ):
            adapter._make_converter(ocr_enabled=True)

        mock_accel.assert_called_once_with(device=device)

    def test_make_converter_invalid_device_falls_back_to_auto(self) -> None:
        adapter = DoclingAdapter()
        adapter._device = "definitely-not-a-device"

        with (
            patch("docling.document_converter.DocumentConverter"),
            patch("docling.datamodel.pipeline_options.PdfPipelineOptions"),
            patch("docling.datamodel.accelerator_options.AcceleratorOptions") as mock_accel,
            patch("docling.document_converter.PdfFormatOption"),
            patch("docling.document_converter.ImageFormatOption"),
        ):
            mock_accel.side_effect = [ValueError("invalid device"), MagicMock()]
            adapter._make_converter(ocr_enabled=True)

        actual = [c.kwargs for c in mock_accel.call_args_list]
        assert actual == [
            {"device": "definitely-not-a-device"},
            {"device": "auto"},
        ]


class TestDoclingOcrPrecedence:
    """The DoclingAdapter only sees the merged ``options`` dict produced by
    ``resolve_runtime_options`` (api/options.py); it does not know about
    profiles. These tests pin down the contract that the merged dict drives
    ``ocr_enabled`` regardless of where the value came from.
    """

    def test_profile_runtime_ocr_true_makes_extract_ocr_default(self) -> None:
        """When profile resolution sets options={'ocr': True}, the adapter
        builds an OCR-enabled converter even with no per-request overrides.
        """
        adapter, factory = _make_adapter()

        # Simulates what the worker passes through after the 'ocr' profile is
        # resolved server-side: profile.runtime.ocr=true becomes options.ocr=true
        # before reaching the adapter.
        adapter.extract(
            [Item(document={"data": b"x", "format": "pdf"})],
            options={"ocr": True},
        )

        assert factory.call_count == 1
        assert factory.call_args.kwargs == {"ocr_enabled": True}

    def test_request_ocr_false_overrides_profile_ocr_true(self) -> None:
        """Per-request override wins. ``resolve_runtime_options`` emits the
        already-merged dict, so the adapter sees options={'ocr': False}
        even if the profile would have defaulted ocr=True.
        """
        adapter, factory = _make_adapter()

        adapter.extract(
            [Item(document={"data": b"x", "format": "pdf"})],
            options={"ocr": False},
        )

        assert factory.call_count == 1
        assert factory.call_args.kwargs == {"ocr_enabled": False}

    def test_request_ocr_true_works_without_profile_default(self) -> None:
        """Regression: per-request ocr=true keeps working when no profile
        default is set (i.e., the historical 'default' profile path).
        """
        adapter, factory = _make_adapter()

        adapter.extract(
            [Item(document={"data": b"x", "format": "pdf"})],
            options={"ocr": True},
        )

        assert factory.call_count == 1
        assert factory.call_args.kwargs == {"ocr_enabled": True}
