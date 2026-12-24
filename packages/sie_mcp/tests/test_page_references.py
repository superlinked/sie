"""The page of each extracted field, on multi-page documents.

The documents go through the ``extract_entities`` MCP tool as a client calls it. A scan
is a generated PDF that is rendered, read page by page, joined and searched in windows.
A document with a text layer is a Docling document that Docling itself exports. Only the
models are fakes. The OCR fake recognizes a page by the size of its image, so it does not
depend on the order in which the pages are sent.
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
    """Docling returns ``docling``, VL-OCR reads ``pages``, GLiNER finds ``_FIELDS``."""

    def __init__(self, pages: Sequence[str] = (), docling: dict[str, Any] | None = None) -> None:
        self.pages = pages
        self.docling = docling or {"markdown": "", "document": {}}
        self.windows = 0
        self.conversions = 0

    async def close(self) -> None:
        pass

    async def extract(self, model: str, items: Any, **kwargs: Any) -> Any:
        if isinstance(items, dict):
            self.conversions += 1
            return {"entities": [], "data": self.docling}
        if "images" in items[0]:
            self.conversions += 1
            return [self._read(item["images"][0]) for item in items]
        self.windows += len(items)
        return [{"entities": self._find(item["text"])} for item in items]

    async def chat_completions(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": "A contract."}}]}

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


async def _tool_answer(
    monkeypatch: pytest.MonkeyPatch, cluster: _FakeCluster, tool: str, n_pages: int = 1, **arguments: Any
) -> dict[str, Any]:
    """What an MCP tool returns for a PDF of ``n_pages``."""
    monkeypatch.setenv("SIE_BASE_URL", "http://localhost:8080")
    monkeypatch.setattr(server_module, "SIEAsyncClient", lambda *args, **kwargs: cluster)
    server = server_module.build_server(MCPConfig.from_env())
    async with create_connected_server_and_client_session(server) as session:
        result = await session.call_tool(
            tool,
            {
                "document_base64": base64.b64encode(_pdf(n_pages)).decode(),
                "filename": "contract.pdf",
                **arguments,
            },
        )
    assert not result.isError, result.content
    return json.loads(result.content[0].text)


async def _tool_entities(
    monkeypatch: pytest.MonkeyPatch, cluster: _FakeCluster, n_pages: int = 1
) -> list[dict[str, Any]]:
    answer = await _tool_answer(monkeypatch, cluster, "extract_entities", n_pages, labels=["field"])
    return answer["entities"]


async def _fields_of_scan(monkeypatch: pytest.MonkeyPatch, pages: Sequence[str]) -> tuple[list[tuple[str, int]], int]:
    """Each field of a scanned document with its page, and how many windows were searched."""
    cluster = _FakeCluster(pages)
    entities = await _tool_entities(monkeypatch, cluster, len(pages))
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


def _digital(*blocks: tuple[str, Any, int]) -> dict[str, Any]:
    """What the Docling model returns for a document of ``(kind, content, page)`` blocks.

    A caption or footnote belongs to the table, image or code before it. A linked block has a hyperlink.
    """
    pytest.importorskip("docling_core")
    from docling_core.types.doc import (
        BoundingBox,
        ContentLayer,
        DocItemLabel,
        DoclingDocument,
        ProvenanceItem,
        TableCell,
        TableData,
    )
    from pydantic import AnyUrl

    doc = DoclingDocument(name="contract")
    box = BoundingBox(l=0, t=0, r=1, b=1)
    owner: Any = None
    for block, content, page in blocks:
        prov = ProvenanceItem(page_no=page, bbox=box, charspan=(0, len(content)))
        kind = block.removeprefix("linked ")
        url = AnyUrl("https://example.com/a_b") if kind != block else None
        if kind == "paragraph":
            item = doc.add_text(label=DocItemLabel.TEXT, text=content["text"])
            item.prov = [ProvenanceItem(**{**entry, "bbox": box}) for entry in content["prov"]]
        elif kind == "heading":
            doc.add_heading(text=content, prov=prov)
        elif kind == "list":
            marker, text = content
            doc.add_list_item(text=text, marker=marker, prov=prov, parent=doc.add_list_group())
        elif kind == "table":
            cells = [
                TableCell(
                    text=text,
                    start_row_offset_idx=row,
                    end_row_offset_idx=row + 1,
                    start_col_offset_idx=column,
                    end_col_offset_idx=column + 1,
                )
                for row, texts in enumerate(content)
                for column, text in enumerate(texts)
            ]
            data = TableData(num_rows=len(content), num_cols=len(content[0]), table_cells=cells)
            owner = doc.add_table(data=data, prov=prov)
        elif kind == "image":
            owner = doc.add_picture(prov=prov)
        elif kind == "code":
            owner = doc.add_code(text=content, prov=prov)
        elif kind in ("caption", "footnote"):
            item = doc.add_text(label=DocItemLabel(kind), text=content, prov=prov, hyperlink=url, parent=owner)
            (owner.captions if kind == "caption" else owner.footnotes).append(item.get_ref())
        elif kind == "page header":
            doc.add_text(label=DocItemLabel.PAGE_HEADER, text=content, prov=prov, content_layer=ContentLayer.FURNITURE)
        else:
            doc.add_text(label=DocItemLabel.TEXT, text=content, prov=prov, hyperlink=url)
    return {"markdown": doc.export_to_markdown(traverse_pictures=True), "document": doc.export_to_dict()}


@pytest.mark.parametrize(
    ("blocks", "expected"),
    [
        pytest.param(
            [
                ("heading", "1. Parties", 1),
                ("text", "Supplier: Acme Corporation.", 1),
                ("text", "Payment terms.", 2),
                ("text", "Signed for Acme Corporation.", 3),
            ],
            [("Acme Corporation", 1), ("Acme Corporation", 3)],
            id="same value on two pages",
        ),
        pytest.param(
            [("text", "Acme Corporation", 1), ("text", "Globex Inc", 2), ("text", "Acme Corporation", 4)],
            [("Acme Corporation", 1), ("Globex Inc", 2), ("Acme Corporation", 4)],
            id="same line on two pages",
        ),
        pytest.param(
            [
                (
                    "paragraph",
                    _docling_text(
                        ("This agreement is with Acme", 1), ("Corporation. The other party is Globex Inc.", 2)
                    ),
                    1,
                ),
                ("text", "The fee is EUR 5,000.", 2),
            ],
            [("Acme Corporation", 1), ("Globex Inc", 2), ("EUR 5,000", 2)],
            id="paragraph over a page break",
        ),
        pytest.param(
            [
                ("table", [["Party", "Fee"], ["Acme Corporation", "EUR 5,000"]], 1),
                ("table", [["Party", "Fee"], ["Globex Inc", "EUR 5,000"], ["Acme Corporation", "a|b"]], 2),
                ("table", [["Party", "Fee"], ["Acme Corporation", "EUR 5,000"]], 3),
            ],
            [
                ("Acme Corporation", 1),
                ("EUR 5,000", 1),
                ("Globex Inc", 2),
                ("EUR 5,000", 2),
                ("Acme Corporation", 2),
                ("Acme Corporation", 3),
                ("EUR 5,000", 3),
            ],
            id="tables",
        ),
        pytest.param(
            [
                ("list", ("(a)", "Acme Corporation"), 1),
                ("list", ("2.", "Globex Inc"), 2),
                ("list", ("-", "EUR 5,000"), 3),
            ],
            [("Acme Corporation", 1), ("Globex Inc", 2), ("EUR 5,000", 3)],
            id="list items",
        ),
        pytest.param(
            [("text", "Acme Corporation", 1), ("image", "", 3), ("text", "Globex Inc", 4)],
            [("Acme Corporation", 1), ("Globex Inc", 4)],
            id="empty page and page with only an image",
        ),
        pytest.param(
            [
                ("page header", "Acme Corporation", 1),
                ("text", "Terms.", 1),
                ("page header", "Acme Corporation", 2),
                ("text", "Acme Corporation", 2),
            ],
            [("Acme Corporation", 2)],
            id="page header that repeats the value",
        ),
        pytest.param(
            [
                (
                    "paragraph",
                    _docling_text(("😀𝒜漢ő <a_b> & " * 20 + "Acme Corporation is", 1), ("e\u0301_😀 & Globex Inc", 2)),
                    1,
                ),
                ("text", "R&D_fee: EUR 5,000", 3),
            ],
            [("Acme Corporation", 1), ("Globex Inc", 2), ("EUR 5,000", 3)],
            id="escaped characters and characters of several bytes",
        ),
        pytest.param(
            [("text", _FILLER * 600 + "Acme Corporation", 1), ("text", "Globex Inc", 2)],
            [("Acme Corporation", 1), ("Globex Inc", 2)],
            id="very long first page",
        ),
        pytest.param(
            [
                ("table", [["Party", "Fee"], ["X", "1"]], 1),
                ("footnote", "Source: Acme Corporation", 1),
                ("text", "Terms.", 2),
                ("image", "", 3),
                ("linked caption", "Source: Acme Corporation", 3),
            ],
            [("Acme Corporation", 3)],
            id="footnote of a table that repeats as a linked caption",
        ),
        pytest.param(
            [
                ("table", [["Acme Corporation", "Globex Inc"]], 1),
                ("caption", "Fees of Acme Corporation", 1),
                ("caption", "in EUR 5,000", 1),
                ("image", "", 2),
                ("caption", "Globex Inc", 2),
                ("code", "fee = 5", 3),
                ("caption", "EUR 5,000", 3),
            ],
            [
                ("Acme Corporation", 1),
                ("EUR 5,000", 1),
                ("Acme Corporation", 1),
                ("Globex Inc", 1),
                ("Globex Inc", 2),
                ("EUR 5,000", 3),
            ],
            id="captions of a table, an image and code",
        ),
        pytest.param(
            [
                ("text", "Acme Corporation", 1),
                ("linked text", "Acme Corporation", 2),
                ("linked text", "see R&D_fee: EUR 5,000", 3),
            ],
            [("Acme Corporation", 1), ("Acme Corporation", 2), ("EUR 5,000", 3)],
            id="links",
        ),
        pytest.param(
            [
                ("code", "the_fee = 'EUR 5,000' if a < b", 1),
                ("code", "a_b = 1\n\npay('Acme Corporation', a_b & 1)", 2),
            ],
            [("EUR 5,000", 1), ("Acme Corporation", 2)],
            id="code, which is not escaped",
        ),
        pytest.param(
            [("table", [["Acme\nCorporation", "EUR\n5,000"]], 1), ("table", [["Globex\nInc", "x"]], 2)],
            [("Acme Corporation", 1), ("EUR 5,000", 1), ("Globex Inc", 2)],
            id="line breaks in table cells",
        ),
    ],
)
async def test_text_layer_document_field_has_its_true_page(
    monkeypatch: pytest.MonkeyPatch, blocks: list[tuple[str, Any, int]], expected: list[tuple[str, int]]
) -> None:
    docling = _digital(*blocks)
    cluster = _FakeCluster(docling=docling)

    entities = await _tool_entities(monkeypatch, cluster)

    assert [(entity["text"], entity.get("page")) for entity in entities] == expected
    # The offsets still refer to the markdown, and the document is converted once.
    assert all(docling["markdown"][entity["start"] : entity["end"]] == entity["text"] for entity in entities)
    assert cluster.conversions == 1


@pytest.mark.parametrize("scan", [True, False])
@pytest.mark.parametrize(
    ("tool", "arguments"), [("summarize_document", {}), ("extract_entities", {"labels": ["field"]}), ("redact_pii", {})]
)
async def test_answer_without_the_markdown_has_no_offsets_into_it(
    monkeypatch: pytest.MonkeyPatch, tool: str, arguments: dict[str, Any], scan: bool
) -> None:
    if scan:
        cluster = _FakeCluster(["Acme Corporation", "Globex Inc"])
    else:
        cluster = _FakeCluster(docling=_digital(("text", "Acme Corporation", 1), ("text", "Globex Inc", 2)))

    converted = await _tool_answer(monkeypatch, cluster, "docs_to_markdown", 2)
    answer = await _tool_answer(monkeypatch, cluster, tool, 2, **arguments)

    page_spans = converted["metadata"].pop("page_spans")
    assert [span["page"] for span in page_spans] == [1, 2]
    assert answer["metadata"]["document_metadata"] == converted["metadata"]
