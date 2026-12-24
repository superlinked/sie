"""The page of each extracted field, on multi-page documents.

The scanned documents go through the ``extract_entities`` MCP tool as a client calls
it: a generated PDF is rendered, read page by page, joined and searched in windows.
Only the models are fakes. The OCR fake recognizes a page by the size of its image,
so it does not depend on the order in which the pages are sent.
"""

import base64
import io
import json
import re
from collections.abc import Sequence
from typing import Any

import pypdfium2 as pdfium
import pytest

pytest.importorskip("mcp")

from mcp.shared.memory import create_connected_server_and_client_session
from sie_mcp import ocr_routing, offload
from sie_mcp import server as server_module
from sie_mcp.config import MCPConfig

_FIELDS = ("Acme Corporation", "Globex Inc", "EUR 5,000")
_FILLER = "The committee reviewed the figures, then adjourned. "  # 9 GLiNER words
_BASE_PAGE_WIDTH = 200


def _pdf(n_pages: int) -> bytes:
    """A PDF of blank pages, page ``n`` being ``n`` points wider than ``_BASE_PAGE_WIDTH``."""
    pdf = pdfium.PdfDocument.new()
    for number in range(1, n_pages + 1):
        pdf.new_page(_BASE_PAGE_WIDTH + number, 100)
    buf = io.BytesIO()
    pdf.save(buf)
    pdf.close()
    return buf.getvalue()


class _FakeCluster:
    """Docling finds no text layer, VL-OCR reads ``pages``, GLiNER finds ``_FIELDS``."""

    def __init__(self, pages: Sequence[str] = ()) -> None:
        self.pages = pages
        self.windows = 0

    async def close(self) -> None:
        pass

    async def extract(self, model: str, items: Any, **kwargs: Any) -> Any:
        if isinstance(items, dict):
            return {"entities": [], "data": {"markdown": "", "document": {}}}
        if "images" in items[0]:
            return [self._read(item["images"][0]) for item in items]
        self.windows += len(items)
        return [{"entities": self._find(item["text"])} for item in items]

    def _read(self, image: Any) -> dict[str, Any]:
        number = round(image.width / ocr_routing._RENDER_SCALE) - _BASE_PAGE_WIDTH
        text = self.pages[number - 1]
        return {"entities": [{"text": text, "label": "text", "score": 1.0}] if text else []}

    def _find(self, text: str) -> list[dict[str, Any]]:
        """Each field, whatever whitespace is between its words, and the part of one that an edge of ``text`` cuts."""
        entities = []
        for field in _FIELDS:
            first, last = map(re.escape, field.split())
            for match in re.finditer(rf"{first}\s+{last}|\A{last}|{first}\Z", text):
                entities.append(
                    {"text": match.group(), "label": "field", "score": 0.9, "start": match.start(), "end": match.end()}
                )
        return sorted(entities, key=lambda entity: entity["start"])


async def _fields_of_scan(monkeypatch: pytest.MonkeyPatch, pages: Sequence[str]) -> tuple[list[tuple[str, int]], int]:
    """Each field the ``extract_entities`` tool returns with its page, and how many windows were searched."""
    cluster = _FakeCluster(pages)
    monkeypatch.setenv("SIE_BASE_URL", "http://localhost:8080")
    monkeypatch.setattr(server_module, "SIEAsyncClient", lambda *args, **kwargs: cluster)
    server = server_module.build_server(MCPConfig.from_env())
    async with create_connected_server_and_client_session(server) as session:
        result = await session.call_tool(
            "extract_entities",
            {
                "labels": ["field"],
                "document_base64": base64.b64encode(_pdf(len(pages))).decode(),
                "filename": "contract.pdf",
            },
        )
    assert not result.isError, result.content
    entities = json.loads(result.content[0].text)["entities"]
    return [(entity["text"], entity["page"]) for entity in entities], cluster.windows


@pytest.mark.parametrize(
    ("pages", "expected"),
    [
        pytest.param(
            ["Supplier: Acme Corporation.", "Payment terms.", "Signed for Acme Corporation."],
            [("Acme Corporation", 1), ("Acme Corporation", 3)],
            id="same value on two pages",
        ),
        pytest.param(
            ["Supplier: Acme Corporation", "Acme Corporation pays EUR 5,000", "EUR 5,000 is due."],
            [("Acme Corporation", 1), ("Acme Corporation", 2), ("EUR 5,000", 2), ("EUR 5,000", 3)],
            id="same value on both sides of a page break",
        ),
        pytest.param(
            ["This agreement is with Acme", "Corporation. The other party is Globex Inc."],
            [("Acme\n\nCorporation", 1), ("Globex Inc", 2)],
            id="value split by a page break",
        ),
        pytest.param(
            ["", "Acme Corporation", "", " \n", "Globex Inc", ""],
            [("Acme Corporation", 2), ("Globex Inc", 5)],
            id="empty pages",
        ),
        pytest.param(
            ["Acme Corporation", "![](figure-1.png)", "Globex Inc"],
            [("Acme Corporation", 1), ("Globex Inc", 3)],
            id="page with only an image",
        ),
        pytest.param(
            ["Parties\n\nAcme Corporation\n\n", "\n\nFee\n\n\n\nEUR 5,000", "Annex\n\nGlobex Inc"],
            [("Acme Corporation", 1), ("EUR 5,000", 2), ("Globex Inc", 3)],
            id="blank lines in the pages",
        ),
        pytest.param(
            ["😀𝒜漢ő" * 20 + " Acme Corporation", "e\u0301😀 Globex Inc", "€ EUR 5,000", "Acme Corporation"],
            [("Acme Corporation", 1), ("Globex Inc", 2), ("EUR 5,000", 3), ("Acme Corporation", 4)],
            id="characters of several bytes and of two UTF-16 units",
        ),
        pytest.param(
            [_FILLER * 600 + "Acme Corporation", "Globex Inc", "Acme Corporation"],
            [("Acme Corporation", 1), ("Globex Inc", 2), ("Acme Corporation", 3)],
            id="very long first page",
        ),
        pytest.param(
            ["Acme Corporation\n", "Globex Inc\r\n", "EUR 5,000"],
            [("Acme Corporation", 1), ("Globex Inc", 2), ("EUR 5,000", 3)],
            id="last page without a newline",
        ),
        pytest.param(
            [f"Page {number}. {field}." for number, field in enumerate(_FIELDS * 4, start=1)],
            [(field, number) for number, field in enumerate(_FIELDS * 4, start=1)],
            id="more than nine pages",
        ),
    ],
)
async def test_scanned_document_field_has_its_true_page(
    monkeypatch: pytest.MonkeyPatch, pages: list[str], expected: list[tuple[str, int]]
) -> None:
    fields, _ = await _fields_of_scan(monkeypatch, pages)

    assert fields == expected


async def test_page_break_at_every_place_in_the_window_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    margin = 8
    first_break = offload.EXTRACT_WINDOW_WORDS - offload.EXTRACT_OVERLAP_WORDS - margin
    for words in range(first_break, offload.EXTRACT_WINDOW_WORDS + margin):
        pages = [
            "lorem " * words + "Acme",
            "Corporation pays Globex Inc",
            "",
            "Globex Inc pays EUR 5,000" + " ipsum" * 40,
        ]

        fields, windows = await _fields_of_scan(monkeypatch, pages)

        assert windows > 1
        assert fields == [("Acme\n\nCorporation", 1), ("Globex Inc", 2), ("Globex Inc", 4), ("EUR 5,000", 4)], words


def _docling_text(*parts: tuple[str, int]) -> dict[str, Any]:
    """A text item as Docling writes it: a paragraph in ``(text, page)`` parts, joined across page breaks."""
    text = ""
    prov: list[dict[str, Any]] = []
    for part, page in parts:
        start = len(text) + 1 if prov else 0
        prov.append({"page_no": page, "bbox": {}, "charspan": [start, start + len(part)]})
        if text.endswith("\u00ad"):
            text = text[:-1] + part
        else:
            text = f"{text} {part}" if text else part
    return {"label": "text", "prov": prov, "orig": text, "text": text}


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        pytest.param(
            [
                _docling_text(("Supplier: Acme Corporation.", 1)),
                _docling_text(("Payment terms.", 2)),
                _docling_text(("Signed for Acme Corporation.", 3)),
            ],
            [("Acme Corporation", 1), ("Acme Corporation", 3)],
            id="same value on two pages",
        ),
        pytest.param(
            [_docling_text(("Acme Corporation pays the fee,", 1), ("Acme Corporation keeps the goods", 2))],
            [("Acme Corporation", 1), ("Acme Corporation", 2)],
            id="same value on both sides of a page break",
        ),
        pytest.param(
            [_docling_text(("This agreement is with Acme", 1), ("Corporation. The other party is Globex Inc.", 2))],
            [("Acme Corporation", 1), ("Globex Inc", 2)],
            id="value split by a page break",
        ),
        pytest.param(
            [_docling_text(("in the case of termi\u00ad", 1), ("nation the fee is EUR 5,000", 2))],
            [("EUR 5,000", 2)],
            id="word hyphenated at a page break",
        ),
        pytest.param(
            [_docling_text(("the parties are,", 1), ("Acme Corporation and,", 2), ("Globex Inc", 4))],
            [("Acme Corporation", 2), ("Globex Inc", 4)],
            id="paragraph over three pages with a page without text between",
        ),
        pytest.param(
            [_docling_text(("Parties\n\nAcme Corporation", 1)), _docling_text(("Fee\n\nEUR 5,000", 2))],
            [("Acme Corporation", 1), ("EUR 5,000", 2)],
            id="blank lines in the items",
        ),
        pytest.param(
            [_docling_text(("😀𝒜漢ő" * 20 + " Acme Corporation is", 1), ("e\u0301😀 Globex Inc", 2), ("EUR 5,000", 3))],
            [("Acme Corporation", 1), ("Globex Inc", 2), ("EUR 5,000", 3)],
            id="characters of several bytes and of two UTF-16 units",
        ),
        pytest.param(
            [_docling_text((_FILLER * 600 + "and Acme Corporation is", 1), ("a party, as is Globex Inc", 2))],
            [("Acme Corporation", 1), ("Globex Inc", 2)],
            id="very long first page",
        ),
    ],
)
async def test_docling_item_field_has_its_true_page(
    texts: list[dict[str, Any]], expected: list[tuple[str, int]]
) -> None:
    fields = []
    for item in ocr_routing.docling_text_items({"texts": texts}):
        result = await offload.extract_entities(
            _FakeCluster(), content=item.text, labels=["field"], page_spans=item.page_spans
        )
        fields += [(entity["text"], entity["page"]) for entity in result["entities"]]

    assert fields == expected
