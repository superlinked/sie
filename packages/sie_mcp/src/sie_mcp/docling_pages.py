"""Which page each part of a Docling document's markdown is on.

Docling returns markdown without page numbers and, beside it, the document whose items
carry them. ``markdown_page_spans`` finds the items in the markdown again, line by line.
A wrong page is worse than none, so a line gets a page only if it is the text of an item,
occurs in the markdown as often as in the document, and is in the order of the document
together with the other lines found. A line that Docling writes in another way than
expected here is left without a page.
"""

import html
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from itertools import accumulate
from typing import Any

# ``(offset, page)`` pairs in offset order: each page holds up to the next offset, and
# ``None`` stands for a part whose page is not certain.
PageStarts = list[tuple[int, int | None]]

# Heading, list and checkbox markup in front of the text of a line.
_MARKUP = re.compile(r"\s*(?:(?:#{1,6}|[-*+]|\d+\.|\[[ x]\])\s+)*")
# A line of only these is blank, the rule under a table header or a code fence.
_RULE_CHARS = " \t|-:`"
_UNDERSCORE = re.compile(r"(?<!\\)_")
# What Docling writes for an item that has no text. For a chart it writes no placeholder.
_PLACEHOLDERS = {"picture": "<!-- image -->", "formula": "<!-- formula-not-decoded -->"}
# Docling joins the parts of a paragraph with a space and counts one for each join, but
# after a soft hyphen it drops the hyphen and adds no space. The part after that has its
# offsets from before the change, so the next part starts before the counted end of it.
_SOFT_HYPHEN_SHIFT = 2


def page_starts(text: str, prov: Any) -> PageStarts:
    """The pages of an item's ``text``. Its provenance has one entry per page, with the offsets of the part there.

    The offsets are those from when Docling joined the parts. The server can shorten the
    text after that, so a part can start up to that many characters earlier.
    """
    entries = [
        entry
        for entry in (prov if isinstance(prov, list) else [])
        if isinstance(entry, dict) and type(entry.get("page_no")) is int
    ]
    pages = [entry["page_no"] for entry in entries]
    if len(set(pages)) <= 1:
        return [(0, pages[0] if pages else None)]
    starts: list[int] = []
    ends: list[int] = []
    for entry in entries:
        match entry.get("charspan"):
            case [int() as start, int() as end]:
                starts.append(start)
                ends.append(end)
            case _:
                return [(0, pages[0]), (1, None)]
    shortened = ends[-1] - len(text)
    if shortened < 0 or starts != sorted(set(starts)):
        return [(0, pages[0]), (1, None)]
    result: PageStarts = [(0, pages[0])]
    following = [*starts[2:], ends[-1] + 1]
    for start, end, next_start, page in zip(starts[1:], ends[1:], following, pages[1:], strict=True):
        if shortened or next_start <= end or text[start - 1 : start] != " ":
            result.append((max(start - shortened - _SOFT_HYPHEN_SHIFT, result[-1][0]), None))
        result.append((start, page))
    return result


def markdown_page_spans(markdown: str, document: Any) -> list[dict[str, int | None]]:
    """``{page, start, end}`` offsets into ``markdown``, the export of the Docling ``document``.

    ``page`` is ``None`` for a part whose page is not certain. The list is empty for a
    document without pages, such as DOCX or HTML.
    """
    document_lines: list[PageStarts] = []
    positions: dict[str, list[int]] = defaultdict(list)
    for item in _body_items(document):
        for line, starts in _item_lines(item):
            key, text_start = _line_key(line)
            positions[key].append(len(document_lines))
            document_lines.append(_clip(starts, text_start, len(line)))

    lines: list[tuple[str, int, int, int]] = []
    offset = 0
    for line in markdown.split("\n"):
        if line.strip(_RULE_CHARS):
            key, text_start = _line_key(line)
            lines.append((key, offset, offset + text_start, offset + len(line)))
        offset += len(line) + 1

    # Of equal lines, the first is the first in the document, and so on.
    counts = Counter(key for key, *_ in lines)
    equal = {key: iter(found) for key, found in positions.items() if len(found) == counts[key]}
    found = [next(equal[key]) if key in equal else None for key, *_ in lines]
    # A line is in order if its position is the highest up to it and the lowest from it on.
    highest = accumulate((-1 if position is None else position for position in found), max)
    lowest = accumulate((len(document_lines) if position is None else position for position in reversed(found)), min)
    spans: list[dict[str, int | None]] = []
    for (_, line_start, text_start, end), before, after in zip(lines, highest, reversed(list(lowest)), strict=True):
        for relative, page in document_lines[before] if before == after else [(0, None)]:
            start = text_start + relative if relative else line_start
            if spans and spans[-1]["page"] == page:
                spans[-1]["end"] = end
                continue
            if relative:
                spans[-1]["end"] = start
            spans.append({"page": page, "start": start, "end": end})
    return spans if any(span["page"] is not None for span in spans) else []


def _body_items(document: Any) -> Iterator[dict[str, Any]]:
    """The items of the document's body in the order in which Docling exports them."""
    if not isinstance(document, dict) or not isinstance(document.get("body"), dict):
        return

    def referenced(node: dict[str, Any], name: str) -> dict[str, dict[str, Any]]:
        items = {}
        for child in node.get(name) or []:
            ref = child.get("$ref", "")
            collection, _, index = ref.removeprefix("#/").partition("/")
            if index.isdecimal() and int(index) < len(document.get(collection) or []):
                items[ref] = document[collection][int(index)]
        return items

    # Docling writes the captions of a table, picture or code beside it, in one line, and leaves its footnotes out.
    nodes = [node for collection in document.values() if isinstance(collection, list) for node in collection]
    seen = {ref for node in nodes for name in ("captions", "footnotes") for ref in referenced(node, name)}
    pending = [document["body"]]
    while pending:
        node = pending.pop()
        # Page headers and footers are in another layer, which Docling leaves out.
        if node.get("content_layer", "body") == "body":
            captions = referenced(node, "captions").values()
            caption = {
                "text": " ".join(caption.get("text") or "" for caption in captions),
                "prov": [entry for caption in captions for entry in caption.get("prov") or []],
            }
            yield from (node, caption) if node.get("label") == "code" else (caption, node)
        children = {ref: child for ref, child in referenced(node, "children").items() if ref not in seen}
        seen.update(children)
        pending.extend(reversed(children.values()))


def _item_lines(item: dict[str, Any]) -> Iterator[tuple[str, PageStarts]]:
    """The lines Docling writes for an item, each with its page starts."""
    data = item.get("data")
    if isinstance(data, dict) and isinstance(data.get("grid"), list):
        for row in data["grid"]:
            cells = [(cell.get("text") or "").replace("\n", " ").replace("|", "&#124;") for cell in row]
            yield f"|{'|'.join(cells)}|", page_starts("", item.get("prov"))
        return
    label, before, after = item.get("label"), "", ""
    text = item.get("text") or ""
    if not text:
        if label in _PLACEHOLDERS:
            yield _PLACEHOLDERS[label], page_starts("", item.get("prov"))
        return
    if item.get("hyperlink"):
        before, after = "[", f"]({item['hyperlink']})"
    if label == "list_item" and re.search(r"[a-zA-Z0-9]", item.get("marker") or ""):
        before = f"{item['marker']} {before}"
    escape = str if label == "code" else _escape
    starts = [
        (len(before) + len(escape(text[:start])) if start else 0, page)
        for start, page in page_starts(text, item.get("prov"))
    ]
    offset = 0
    for line in f"{before}{escape(text)}{after}".split("\n"):
        yield line, _clip(starts, offset, offset + len(line))
        offset += len(line) + 1


def _escape(text: str) -> str:
    return html.escape(_UNDERSCORE.sub(r"\\_", text), quote=False)


def _clip(starts: PageStarts, begin: int, end: int) -> PageStarts:
    """The page starts of ``text[begin:end]``, counted from ``begin``."""
    first = [page for start, page in starts if start <= begin][-1]
    return [(0, first), *((start - begin, page) for start, page in starts if begin < start < end)]


def _line_key(line: str) -> tuple[str, int]:
    """The text of a markdown line without markup and table padding, and where it starts in the line."""
    if line.lstrip().startswith("|"):
        return "|".join(cell.strip() for cell in line.split("|")), 0
    markup = _MARKUP.match(line)
    start = markup.end() if markup else 0
    return line[start:].rstrip(), start
