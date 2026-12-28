"""The mapping from a Docling document's markdown to pages never guesses a page."""

from typing import Any

import pytest
from sie_mcp import offload
from sie_mcp.docling_pages import markdown_page_spans, page_starts


def _document(*texts: tuple[str, int | None]) -> dict[str, Any]:
    """The ``export_to_dict()`` document of one-page paragraphs."""
    return {
        "body": {"children": [{"$ref": f"#/texts/{index}"} for index in range(len(texts))]},
        "texts": [
            {
                "label": "text",
                "text": text,
                "prov": [] if page is None else [{"page_no": page, "charspan": [0, len(text)]}],
            }
            for text, page in texts
        ],
    }


def _pages(markdown: str, document: Any, *values: str) -> list[int | None]:
    entities = [{"start": markdown.index(value)} for value in values]
    offload.assign_pages(entities, markdown_page_spans(markdown, document))
    return [entity.get("page") for entity in entities]


def test_adjacent_lines_of_one_page_share_a_span() -> None:
    markdown = "## Title\n\n<!-- image -->\n\nfirst\n\nsecond"
    document = _document(("Title", 1), ("first", 1), ("second", 2))
    document["body"]["children"].insert(1, {"$ref": "#/pictures/0"})
    document["pictures"] = [{"label": "picture", "prov": [{"page_no": 1, "charspan": [0, 0]}]}]

    assert markdown_page_spans(markdown, document) == [
        {"page": 1, "start": 0, "end": 31},
        {"page": 2, "start": 33, "end": 39},
    ]


def test_chart_that_docling_leaves_out_does_not_hide_the_page_of_a_picture() -> None:
    markdown = "first\n\n<!-- image -->"
    document = _document(("first", 1))
    document["body"]["children"] += [{"$ref": "#/pictures/0"}, {"$ref": "#/pictures/1"}]
    document["pictures"] = [
        {"label": label, "prov": [{"page_no": page, "charspan": [0, 0]}]}
        for label, page in (("chart", 1), ("picture", 2))
    ]

    assert _pages(markdown, document, "first", "<!-- image -->") == [1, 2]


def test_line_that_no_item_has_gets_no_page() -> None:
    markdown = "first\n\n**changed**\n\nthird"

    assert _pages(markdown, _document(("first", 1), ("changed", 2), ("third", 3)), "first", "changed", "third") == [
        1,
        None,
        3,
    ]


def test_repeated_line_gets_no_page_when_one_copy_is_written_differently() -> None:
    markdown = "**Acme**\n\nterms\n\nAcme"

    assert markdown_page_spans(markdown, _document(("Acme", 1), ("terms", 2), ("Acme", 3))) == [
        {"page": None, "start": 0, "end": 8},
        {"page": 2, "start": 10, "end": 15},
        {"page": None, "start": 17, "end": 21},
    ]


def test_line_out_of_the_document_order_gets_no_page() -> None:
    # The document has "Acme" once and the markdown too, but between other items.
    markdown = "intro\n\nterms\n\nAcme\n\nend"
    document = _document(("intro", 1), ("Acme", 1), ("terms", 2), ("end", 4))

    assert _pages(markdown, document, "intro", "terms", "Acme", "end") == [1, None, None, 4]


def test_start_of_a_line_counts_as_its_page() -> None:
    markdown = "first\n\n3. Fees"

    assert _pages(markdown, _document(("first", 1), ("3. Fees", 2)), "3. Fees") == [2]


@pytest.mark.parametrize(
    "document",
    [
        None,
        {},
        {"texts": []},
        {"body": {}},
        {"body": {"children": [{"$ref": "#/texts/7"}, {"$ref": "#/body"}, {}]}, "texts": []},
        _document(("first", None)),
    ],
)
def test_document_without_pages_gives_no_spans(document: Any) -> None:
    assert markdown_page_spans("first", document) == []


def _prov(*parts: tuple[int, int, int]) -> list[dict[str, Any]]:
    return [{"page_no": page, "charspan": [start, end]} for page, start, end in parts]


def test_page_starts_of_a_paragraph_over_a_page_break() -> None:
    assert page_starts("the fee is", _prov((1, 0, 3), (2, 4, 10))) == [(0, 1), (4, 2)]


def test_page_starts_are_not_certain_near_a_break_when_the_text_was_shortened() -> None:
    # Docling counted "price /u2013 due" and "now"; the server then wrote "/u2013" as one character.
    text = "price \u2013 due now"

    assert page_starts(text, _prov((1, 0, 16), (2, 17, 20))) == [(0, 1), (10, None), (17, 2)]
    assert text.index("now") == 12


def test_page_starts_of_a_shortened_text_do_not_trust_a_space_at_the_counted_offset() -> None:
    # As above, but the text has a space where Docling counted the one between the pages.
    text = "price \u2013 due now, and here"

    assert text[16] == " "
    assert page_starts(text, _prov((1, 0, 16), (2, 17, 30))) == [(0, 1), (10, None), (17, 2)]


def test_page_starts_are_not_certain_near_a_dropped_soft_hyphen() -> None:
    # "termi\u00ad" and "nation of a" were joined without a space, "contract" with one.
    text = "termination of a contract"

    assert page_starts(text, _prov((1, 0, 6), (2, 7, 18), (3, 17, 25))) == [(0, 1), (5, None), (7, 2), (17, 3)]


def test_page_starts_are_not_certain_near_a_dropped_soft_hyphen_before_a_one_letter_word() -> None:
    # "vitamin\u00ad" and "C is" were joined without a space, so the counted offset of "C is" has the space after "C".
    text = "vitaminC is good"

    assert text[8] == " "
    assert page_starts(text, _prov((1, 0, 8), (2, 9, 13), (3, 12, 16))) == [(0, 1), (7, None), (9, 2), (12, 3)]


def test_page_starts_of_a_text_longer_than_its_offsets_know_only_the_first_page() -> None:
    assert page_starts("the fee is due now", _prov((1, 0, 3), (2, 4, 10))) == [(0, 1), (1, None)]


@pytest.mark.parametrize("charspan", [None, 4, [], [4], [4, 7, 9], [4, None], ["4", "7"], {"start": 4}])
def test_page_starts_with_malformed_offsets_know_only_the_first_page(charspan: Any) -> None:
    malformed = {"page_no": 2, "charspan": charspan}

    assert page_starts("the fee", [*_prov((1, 0, 3)), malformed]) == [(0, 1), (1, None)]
    assert page_starts("the fee", [malformed, *_prov((1, 4, 7))]) == [(0, 2), (1, None)]


def test_page_starts_with_overlapping_offsets_know_only_the_first_page() -> None:
    assert page_starts("the fee", _prov((4, 0, 7), (3, 0, 7))) == [(0, 4), (1, None)]
