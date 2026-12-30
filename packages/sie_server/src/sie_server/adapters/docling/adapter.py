from __future__ import annotations

import io
import logging
import math
import re
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from sie_server.adapters._base_adapter import BaseAdapter
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.core.inference_output import ExtractItemError, ExtractOutput
from sie_server.types.inputs import InvalidMediaError, is_image_input, media_bytes
from sie_server.types.responses import ErrorCode

if TYPE_CHECKING:
    from sie_server.types.inputs import Item


logger = logging.getLogger(__name__)


def _processed_page_count(result: Any) -> int:
    """Return the pages Docling actually processed for this conversion.

    ``ConversionResult.pages`` is authoritative for partial conversions,
    including an empty list. Older Docling result shapes without that field
    fall back to the exported document count. Metering is best-effort and must
    never fail a parse.
    """
    try:
        pages = getattr(result, "pages", None)
        if pages is not None:
            return max(len(pages), 0)
        doc = result.document
        num_pages = getattr(doc, "num_pages", None)
        if callable(num_pages):
            return max(int(num_pages()), 0)
        pages = getattr(doc, "pages", None)
        if pages:
            return max(len(pages), 0)
    except Exception:  # noqa: BLE001 — metering must never fail the parse
        return 0
    return 0


# Docling's error for every page that it did not finish in ``document_timeout``.
_TIMEOUT_ERROR = "document timeout exceeded"


def _missing_pages(result: Any) -> list[int]:
    """Return the numbers of the pages that Docling did not finish.

    Only for a partial conversion of a PDF or an image. Other formats, such as
    PPTX, can have a page count although Docling lists no pages for them.
    """
    finished = {page.page_no for page in result.pages}
    return [number for number in range(1, result.input.page_count + 1) if number not in finished]


# docling-parse emits a font glyph name it cannot map to Unicode as literal
# ``/name`` text, joined to its neighbours without a separator. A non-standard
# ``<word>sign`` name (``/dollarsign``) names the Unicode ``<WORD> SIGN``
# character when one exists.
_LEAKED_SIGN_GLYPH_NAME = re.compile(r"/(?P<word>[A-Za-z]+?)sign")


# An Adobe Glyph List ``u`` name (``/u1D465``) spells its code point in uppercase
# hex, and a leaked name runs into the text that follows it, so its length is a
# guess. Five digits are read only inside Mathematical Alphanumeric Symbols
# (U+1D400 to U+1D7FF), the block of the leaked math letters; any other name is
# four digits, so ``/u20132`` is an en dash followed by ``2`` and ``/u1ECCC`` is
# U+1ECC followed by ``C``.
_LEAKED_UNICODE_GLYPH_NAME = re.compile(r"/u(?P<digits>[0-9A-F]{4,5})")


def _sign_character(match: re.Match[str]) -> str:
    try:
        character = unicodedata.lookup(f"{match.group('word')} SIGN")
    except KeyError:
        return match.group(0)
    return character if len(character) == 1 else match.group(0)


def _unicode_character(match: re.Match[str]) -> str:
    digits = match.group("digits")
    if len(digits) == 5 and 0x1D400 <= int(digits, 16) <= 0x1D7FF:
        return chr(int(digits, 16))
    code = int(digits[:4], 16)
    if 0xD800 <= code <= 0xDFFF:
        return match.group(0)
    return chr(code) + digits[4:]


def _restore_glyph_text(text: str) -> str:
    text = _LEAKED_SIGN_GLYPH_NAME.sub(_sign_character, text)
    return _LEAKED_UNICODE_GLYPH_NAME.sub(_unicode_character, text)


def _restore_glyph_names(doc: Any) -> None:
    """Replace leaked glyph names in the document's text and table cells with their characters."""
    for item in doc.texts:
        item.text = _restore_glyph_text(item.text)
        item.orig = _restore_glyph_text(item.orig)
    for table in doc.tables:
        for cell in table.data.table_cells:
            cell.text = _restore_glyph_text(cell.text)


_ERR_REQUIRES_DOCUMENT = "Document or image input is required"
_ERR_EXACTLY_ONE_IMAGE = "Docling OCR requires exactly one image per item"
_ERR_CONVERSION_FAILED = "Document conversion failed"
_ERR_EXPORT_FAILED = "Document export failed"

# The retained PP-OCRv4 detector covers the compact, wide catalog fixture that
# the English PP-OCRv3 detector truncates after its first word. Keep English
# recognition for word boundaries while selecting that detector from the same
# immutable artifact root.
_RAPIDOCR_PP_OCRV4_DETECTOR = Path("RapidOcr/onnx/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx")


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        msg = f"{name} must be a positive integer"
        raise ValueError(msg)
    return value


def _positive_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"{name} must be a positive finite number"
        raise ValueError(msg)
    try:
        parsed = float(value)
    except OverflowError:
        parsed = math.inf
    if not math.isfinite(parsed) or parsed <= 0:
        msg = f"{name} must be a positive finite number"
        raise ValueError(msg)
    return parsed


# Minimal one-page PDF used to warm Docling's layout/table model downloads
# during load() so the first user request doesn't pay the download latency.
_TINY_PDF_BYTES = (
    b"%PDF-1.1\n%\xc2\xa5\xc2\xb1\xc3\xab\n\n1 0 obj\n  << /Type /Catalog\n     /Pages 2 0 R\n  >>\n"
    b"endobj\n\n2 0 obj\n  << /Type /Pages\n     /Kids [3 0 R]\n     /Count 1\n     /MediaBox [0 0 300 144]\n  >>\n"
    b"endobj\n\n3 0 obj\n  <<  /Type /Page\n      /Parent 2 0 R\n      /Resources\n       <<"
    b" /Font\n           <<\n             /F1\n              << /Type /Font\n                 /Subtype /Type1\n"
    b"                 /BaseFont /Times-Roman\n              >>\n           >>\n       >>\n      /Contents 4 0 R\n  >>\n"
    b"endobj\n\n4 0 obj\n  << /Length 55 >>\nstream\n  BT\n    /F1 18 Tf\n    0 0 Td\n    (Hello, world!) Tj\n  ET\nendstream\n"
    b"endobj\n\nxref\n0 5\n0000000000 65535 f \n0000000018 00000 n \n0000000077 00000 n \n0000000178 00000 n \n0000000457 00000 n \n"
    b"trailer\n  <<  /Root 1 0 R\n      /Size 5\n  >>\nstartxref\n565\n%%EOF\n"
)


class DoclingAdapter(BaseAdapter):
    """Composite-document parser backed by Docling's `DocumentConverter`.

    Supports PDF, DOCX, HTML, and other formats Docling auto-detects from bytes.
    Docling expects one artifact root containing its layout, table, and OCR
    assets. The adapter accepts that root through the same ``model_name_or_path``
    contract as other adapters: a local ``weights_path`` is used directly and an
    ``hf_id`` is resolved at its pinned revision. The legacy package-artifact
    root remains supported while existing configs migrate to the ordinary model
    source contract.

    Result shape (per item, in ``ExtractOutput.data``):

        {
            "text": "...",          # plain text rendering
            "markdown": "...",      # Markdown rendering (preserves tables, headings)
            "document": {...},      # full DoclingDocument JSON for downstream chunkers
            "missing_pages": [3],   # pages that could not be read; only when there are any
        }

    A PDF or image that is not finished within ``document_timeout_s`` fails with
    ``INPUT_TOO_LONG`` rather than being returned in part. Docling has no time
    limit for the other formats. A request may ask for another limit with
    ``options={"document_timeout_s": 120}``, and gets at most the adapter's
    ``max_document_timeout_s``, which is ``document_timeout_s`` when not set.

    OCR is disabled by default for speed and predictability. Pass
    ``options={"ocr": True}`` per request to enable it.

    Concurrency: one ``DocumentConverter`` is cached per ``ocr_enabled`` value
    on the adapter instance. ``self._device`` is set once in ``load()`` and is
    stable for the adapter's lifetime, so the effective cache key is
    ``(self._device, ocr_enabled)`` and at most two converters ever exist per
    adapter instance. Cross-request serialization is provided by
    ``ModelWorker._inference_executor`` (max_workers=1), so the cache itself
    does not need a lock. Items within one batch are processed serially
    (rather than via a per-item thread pool) to sidestep the converter's known
    thread-safety issue (https://github.com/docling-project/docling/issues/115);
    at GPU-bound concurrency the upstream worker is already saturating the
    device, so intra-batch parallelism does not buy real throughput.
    """

    spec: ClassVar[AdapterSpec] = AdapterSpec(
        inputs=("document", "image"),
        outputs=("json",),
        unload_fields=(),
    )

    def __init__(
        self,
        model_name_or_path: str | Path | None = None,
        *,
        revision: str | None = None,
        compute_precision: str | None = None,  # unused; device is threaded via load()
        max_num_pages: int = 100,
        max_file_size_bytes: int = 16 * 1024 * 1024,
        document_timeout_s: float = 90.0,
        max_document_timeout_s: float | None = None,
        package_artifact_root: str | Path | None = None,
        package_artifact_manifest_sha256: str | None = None,
        **kwargs: Any,
    ) -> None:
        _ = (compute_precision, kwargs)
        if model_name_or_path is not None and package_artifact_root is not None:
            raise ValueError("Docling requires exactly one ordinary or package artifact source")
        self._max_num_pages = _positive_int("max_num_pages", max_num_pages)
        self._max_file_size_bytes = _positive_int("max_file_size_bytes", max_file_size_bytes)
        self._document_timeout_s = _positive_finite_float("document_timeout_s", document_timeout_s)
        self._max_document_timeout_s = (
            self._document_timeout_s
            if max_document_timeout_s is None
            else _positive_finite_float("max_document_timeout_s", max_document_timeout_s)
        )
        if self._max_document_timeout_s < self._document_timeout_s:
            raise ValueError("max_document_timeout_s must be at least document_timeout_s")
        self._loaded = False
        self._device: str | None = None
        self._converters: dict[bool, Any] = {}
        self._model_name_or_path = model_name_or_path
        self._revision = revision
        self._package_artifact_root = Path(package_artifact_root) if package_artifact_root is not None else None
        self._package_artifact_manifest_sha256 = package_artifact_manifest_sha256
        self._artifacts_path: Path | None = None

    def load(self, device: str) -> None:
        self._device = device
        self._artifacts_path = self._resolve_artifacts_path()
        # Pre-warm: triggers Docling's lazy download of layout/table models so
        # the first real request doesn't block on a multi-hundred-MB pull.
        # Models cache globally, so subsequent per-task converters are cheap.
        # This is the born-digital parse path that BOTH profiles depend on, so
        # a staged artifact root keeps it fail-closed.
        install_transformers_security_fixes()
        try:
            warm_converter = self._get_converter(ocr_enabled=False)
            _payload, _pages, warm_error = self._convert_bytes(
                warm_converter,
                _TINY_PDF_BYTES,
                format_hint="pdf",
            )
            if warm_error is not None:
                raise RuntimeError(warm_error.message)
        except Exception as exc:
            if self._artifacts_path is not None:
                raise RuntimeError("Docling staged artifact initialization failed") from exc
            logger.exception("Docling pre-warm failed; first real request may be slow")
        # DocumentConverter construction is lazy, so exercise the OCR converter
        # too — but only as a readiness PROBE, never as a load gate. OCR assets
        # are an ``ocr``-profile dependency: Docling threads ``do_ocr`` into the
        # OCR model's ``enabled`` flag, so the ``default`` profile never opens
        # one. Gating load() on this turned a missing OCR file into a total
        # outage for both profiles, including the cheaper and more commonly
        # used born-digital path (#2872). Drop the failed converter instead, so
        # an ``ocr`` request rebuilds it and surfaces a per-item error.
        try:
            ocr_converter = self._get_converter(ocr_enabled=True)
            _payload, _pages, ocr_warm_error = self._convert_bytes(
                ocr_converter,
                _TINY_PDF_BYTES,
                format_hint="pdf",
            )
            if ocr_warm_error is not None:
                raise RuntimeError(ocr_warm_error.message)
        except Exception:
            self._converters.pop(True, None)
            logger.exception(
                "Docling OCR pre-warm failed; the 'ocr' profile will error per request "
                "until its OCR assets resolve. The 'default' profile is unaffected."
            )
        self._loaded = True

    def _resolve_artifacts_path(self) -> Path | None:
        """Resolve an ordinary local or immutable Hub model source for Docling."""
        if self._package_artifact_root is not None:
            return self._package_artifact_root
        if self._model_name_or_path is None:
            return None
        if isinstance(self._model_name_or_path, Path):
            path = self._model_name_or_path.resolve()
            if not path.is_dir():
                raise ValueError("Docling local artifact source must be an existing directory")
            return path

        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                repo_id=self._model_name_or_path,
                revision=self._revision,
            )
        ).resolve()

    def unload(self) -> None:
        self._converters.clear()
        self._artifacts_path = None
        self._loaded = False
        super().unload()

    def count_input_images(self, items: list[Item]) -> None:
        """OCR images are pages; avoid also emitting the generic image unit."""
        del items

    def extract(
        self,
        items: list[Item],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
        options: dict[str, Any] | None = None,
        prepared_items: list[Any] | None = None,
    ) -> ExtractOutput:
        _ = (labels, output_schema, instruction, prepared_items)
        if not self._loaded:
            msg = "DoclingAdapter.load() must be called before extract()"
            raise RuntimeError(msg)

        ocr_enabled = bool(options and options.get("ocr"))
        asked = options.get("document_timeout_s") if options else None
        try:
            timeout_s = (
                self._document_timeout_s
                if asked is None
                else min(_positive_finite_float("document_timeout_s", asked), self._max_document_timeout_s)
            )
        except ValueError as exc:
            error = ExtractItemError(code=ErrorCode.INVALID_INPUT.value, message=str(exc))
            results: list[tuple[dict[str, Any], int, ExtractItemError | None]] = [({}, 0, error) for _ in items]
        else:
            results = self._run_extract(items, ocr_enabled=ocr_enabled, timeout_s=timeout_s)

        data = [result for result, _pages, _error in results]
        # Unit-meter seam (§7): the canonical parse/OCR billing dimension is
        # PAGES ("$ per 1k pages", design §7). Docling's document model knows
        # exactly how many pages it parsed per item, so surface that real count
        # to the queue executor (folded into ``ItemOutcome.units.pages``).
        # Zero is authoritative too: a terminal conversion failure before the
        # first page releases the reserve instead of charging a fallback unit.
        page_counts = [pages for _result, pages, _error in results]
        errors = [error for _result, _pages, error in results]
        emit_errors = errors if any(error is not None for error in errors) else None

        return ExtractOutput(
            entities=[[] for _ in items],
            data=data,
            errors=emit_errors,
            batch_size=len(items),
            pages=page_counts,
        )

    def _run_extract(
        self,
        items: list[Item],
        *,
        ocr_enabled: bool,
        timeout_s: float,
    ) -> list[tuple[dict[str, Any], int, ExtractItemError | None]]:
        """Run extract per-item, serially.

        Items are processed one at a time so we can share a single cached
        DocumentConverter (see class docstring). At GPU-bound concurrency the
        worker-level inference executor is already saturating the device, so
        intra-batch parallelism does not buy real throughput.

        Returns per item a ``(result, page_count, error)`` tuple. ``page_count``
        is the number of document pages Docling processed, including for partial
        conversions and export failures, and 0 for a document that ran out of time.
        """
        return [self._extract_one(item, ocr_enabled=ocr_enabled, timeout_s=timeout_s) for item in items]

    def _extract_one(
        self,
        item: Item,
        *,
        ocr_enabled: bool,
        timeout_s: float,
    ) -> tuple[dict[str, Any], int, ExtractItemError | None]:
        # Prefer document when both are provided: PDF/DOCX/HTML carry layout
        # that Docling's pipeline exploits; an image is the rasterized
        # fallback for callers that only have a page render.
        document = item.document
        if document is not None:
            # Route document bytes through the typed media boundary rather than
            # reading ``document["data"]`` raw. ``is_document_input`` gated on
            # ``isinstance(data, bytes)``, so a base64-str ``data`` (e.g. the
            # queue path, which builds Item from an unvalidated dict) silently
            # fell to the image branch and returned the contradictory "Document
            # or image input is required". ``media_bytes`` maps that to a
            # correct typed 400 (INVALID_INPUT on both HTTP and queue paths).
            try:
                payload = media_bytes(document, kind="document")
            except InvalidMediaError as exc:
                return {}, 0, ExtractItemError(code=ErrorCode.INVALID_INPUT.value, message=str(exc))
            format_hint = document.get("format")
        else:
            images = item.images or []
            if not images:
                return {}, 0, ExtractItemError(code=ErrorCode.INVALID_INPUT.value, message=_ERR_REQUIRES_DOCUMENT)
            if len(images) != 1:
                return (
                    {},
                    0,
                    ExtractItemError(
                        code=ErrorCode.INVALID_INPUT.value,
                        message=_ERR_EXACTLY_ONE_IMAGE,
                    ),
                )
            first_image = images[0]
            if not is_image_input(first_image):
                return {}, 0, ExtractItemError(code=ErrorCode.INVALID_INPUT.value, message=_ERR_REQUIRES_DOCUMENT)
            payload = first_image["data"]
            format_hint = first_image.get("format") or "png"
        try:
            converter = self._get_converter(ocr_enabled=ocr_enabled)
            with self._time_limit(converter, timeout_s):
                return self._convert_bytes(converter, payload, format_hint=format_hint, timeout_s=timeout_s)
        except Exception as exc:  # noqa: BLE001 - per-item failure must not poison the batch
            logger.warning("Docling conversion raised error_type=%s", type(exc).__name__)
            return {}, 0, ExtractItemError(code=ErrorCode.INFERENCE_ERROR.value, message=_ERR_CONVERSION_FAILED)

    def _get_converter(self, *, ocr_enabled: bool) -> Any:
        """Return the cached DocumentConverter for this ocr_enabled value, building lazily on first use."""
        cached = self._converters.get(ocr_enabled)
        if cached is not None:
            return cached
        converter = self._make_converter(ocr_enabled=ocr_enabled)
        self._converters[ocr_enabled] = converter
        return converter

    @contextmanager
    def _time_limit(self, converter: Any, timeout_s: float) -> Iterator[None]:
        """Run one conversion with another time limit than the converter's own.

        Docling reads the limit from its loaded pipeline. A converter with other
        options would load the models a second time.
        """
        if timeout_s == self._document_timeout_s:
            yield
            return
        from docling.datamodel.base_models import InputFormat  # ty: ignore[unresolved-import]

        from sie_server.adapters.docling.pipeline import NoAutotunePdfPipeline

        # A format that does not use this pipeline converts without it. A PDF
        # meets the same error in its conversion.
        with suppress(Exception):
            converter.initialize_pipeline(InputFormat.PDF)
        pipelines = [p for p in converter.initialized_pipelines.values() if isinstance(p, NoAutotunePdfPipeline)]
        try:
            for pipeline in pipelines:
                pipeline.pipeline_options.document_timeout = timeout_s
            yield
        finally:
            for pipeline in pipelines:
                pipeline.pipeline_options.document_timeout = self._document_timeout_s

    def _convert_bytes(
        self,
        converter: Any,
        data: bytes,
        *,
        format_hint: str | None,
        timeout_s: float | None = None,
    ) -> tuple[dict[str, Any], int, ExtractItemError | None]:
        from docling.datamodel.base_models import (  # ty: ignore[unresolved-import]
            ConversionStatus,
            DocumentStream,
            InputFormat,
        )

        # Docling auto-detects format from bytes; the hint becomes the source name
        # (used for logging + extension-based fallback when sniffing is ambiguous).
        source_name = f"document.{format_hint}" if format_hint else "document"
        stream = DocumentStream(name=source_name, stream=io.BytesIO(data))
        result = converter.convert(
            stream,
            raises_on_error=False,
            max_num_pages=self._max_num_pages,
            max_file_size=self._max_file_size_bytes,
        )
        pages = _processed_page_count(result)
        if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
            return (
                {},
                pages,
                ExtractItemError(
                    code=ErrorCode.INFERENCE_ERROR.value,
                    message=_ERR_CONVERSION_FAILED,
                ),
            )
        missing_pages: list[int] = []
        if result.status == ConversionStatus.PARTIAL_SUCCESS:
            missing_pages = _missing_pages(result)
            if any(_TIMEOUT_ERROR in error.error_message for error in result.errors):
                total = result.input.page_count
                message = (
                    f"Only {total - len(missing_pages)} of {total} pages were read in the "
                    f"{timeout_s or self._document_timeout_s:g} seconds that a document may take."
                )
                if total > 1:
                    message += " Send it in smaller parts."
                # An item refused with INPUT_TOO_LONG has no billable units.
                return {}, 0, ExtractItemError(code=ErrorCode.INPUT_TOO_LONG.value, message=message)
        doc = result.document
        try:
            if result.input.format == InputFormat.PDF:
                _restore_glyph_names(doc)
            payload: dict[str, Any] = {
                "text": doc.export_to_text(traverse_pictures=True),
                "markdown": doc.export_to_markdown(traverse_pictures=True),
                "document": doc.export_to_dict(),
            }
        except Exception as exc:  # noqa: BLE001 - preserve processed pages on export failure
            logger.warning("Docling export raised error_type=%s", type(exc).__name__)
            return (
                {},
                pages,
                ExtractItemError(
                    code=ErrorCode.INFERENCE_ERROR.value,
                    message=_ERR_EXPORT_FAILED,
                ),
            )
        if missing_pages:
            payload["missing_pages"] = missing_pages
        return payload, pages, None

    def _make_converter(self, *, ocr_enabled: bool) -> Any:
        """Build a fresh DocumentConverter. Callers should usually go through _get_converter() for caching.

        Threads self._device through Docling's AcceleratorOptions so layout, table,
        and OCR models actually run on the configured device. Without this, Docling
        silently defaults to CPU regardless of how SIE was launched.
        """
        from docling.document_converter import DocumentConverter  # ty: ignore[unresolved-import]

        accelerator_options = self._build_accelerator_options()

        from docling.datamodel.base_models import InputFormat  # ty: ignore[unresolved-import]
        from docling.datamodel.pipeline_options import (  # ty: ignore[unresolved-import]
            PdfPipelineOptions,
            RapidOcrOptions,
        )
        from docling.document_converter import ImageFormatOption, PdfFormatOption  # ty: ignore[unresolved-import]

        from sie_server.adapters.docling.pipeline import NoAutotunePdfPipeline

        # Pass do_ocr explicitly on both paths. Docling's PdfPipelineOptions defaults
        # do_ocr=True, so an unset default would silently OCR every PDF and make the
        # `ocr` profile a no-op vs. the default profile.
        #
        # The OCR language is pinned to English (#2919, #2441 Decision 3): with no
        # ocr_options, RapidOcrOptions' `["chinese"]` default applied and English
        # pages came back word-joined ("Documentreference"). The pinned artifact
        # revision ships BOTH language sets, so this stays a one-line flip if the
        # served traffic mix ever argues for CJK.
        artifacts_path = self._artifacts_path or self._package_artifact_root
        ocr_kwargs: dict[str, Any] = {"lang": ["en"]}
        if artifacts_path is not None:
            ocr_kwargs["det_model_path"] = str(artifacts_path / _RAPIDOCR_PP_OCRV4_DETECTOR)
        pdf_kwargs: dict[str, Any] = {
            "do_ocr": ocr_enabled,
            "document_timeout": self._document_timeout_s,
            "ocr_options": RapidOcrOptions(**ocr_kwargs),
        }
        if artifacts_path is not None:
            pdf_kwargs["artifacts_path"] = artifacts_path
        if accelerator_options is not None:
            pdf_kwargs["accelerator_options"] = accelerator_options
        pdf_opts = PdfPipelineOptions(**pdf_kwargs)
        # Reuse the same PdfPipelineOptions for IMAGE input: Docling's image
        # pipeline shares the layout/OCR model stack with the PDF pipeline,
        # and re-using the option object keeps device/ocr settings in lock-step.
        # ImageFormatOption attaches the ImageDocumentBackend so Docling doesn't
        # auto-correct + deprecation-warn on every image request.
        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_cls=NoAutotunePdfPipeline, pipeline_options=pdf_opts),
                InputFormat.IMAGE: ImageFormatOption(pipeline_cls=NoAutotunePdfPipeline, pipeline_options=pdf_opts),
            }
        )

    def _build_accelerator_options(self) -> Any:
        """Translate self._device into a Docling AcceleratorOptions, or None."""
        if not self._device:
            return None
        from docling.datamodel.accelerator_options import AcceleratorOptions  # ty: ignore[unresolved-import]

        try:
            return AcceleratorOptions(device=str(self._device))
        except Exception as e:  # noqa: BLE001 - pydantic validation; fall back to auto
            logger.warning(
                "Docling: invalid device %r, falling back to 'auto' (%s)",
                self._device,
                e,
            )
            try:
                return AcceleratorOptions(device="auto")
            except Exception:
                logger.exception("Docling: failed to build AcceleratorOptions even with 'auto'")
                return None
