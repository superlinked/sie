from __future__ import annotations

import base64
import math
import re
import threading
from itertools import pairwise
from typing import Any

import pytest
from sie_mcp import jobs, offload

# GLiNER's default word splitter (punctuation marks are words too), and how many
# of those words the default GLiNER models read from each text before silently
# dropping the rest.
_GLINER_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")
_GLINER_MAX_WORDS = 384
_FILLER = "The committee reviewed the figures, then adjourned. "  # 9 GLiNER words


class _FakeOffloadClient:
    def __init__(self) -> None:
        self.chat_calls: list[dict[str, Any]] = []
        self.extract_calls: list[dict[str, Any]] = []

    async def chat_completions(self, model: str, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
        (message,) = messages
        assert message["role"] == "user"
        self.chat_calls.append({"model": model, "prompt": message["content"], **kwargs})
        return {"choices": [{"message": {"role": "assistant", "content": f"summary {len(self.chat_calls)}"}}]}

    async def extract(self, model: str, items: Any, **kwargs: Any) -> Any:
        self.extract_calls.append({"model": model, "items": items, **kwargs})
        # Like the SDK: one result for a single item, a list for a list of items.
        if isinstance(items, list):
            return [self._extract_one(model, item["text"]) for item in items]
        return self._extract_one(model, items["text"])

    def _extract_one(self, model: str, text: str) -> dict[str, Any]:
        if model == offload.PII_MODEL:
            return {
                "entities": [
                    {
                        "text": "Alice Example",
                        "label": "person",
                        "start": text.index("Alice Example"),
                        "end": text.index("Alice Example") + len("Alice Example"),
                        "score": 0.97,
                    },
                    {
                        "text": "alice@example.com",
                        "label": "email",
                        "start": text.index("alice@example.com"),
                        "end": text.index("alice@example.com") + len("alice@example.com"),
                        "score": 0.98,
                    },
                ]
            }
        return {
            "entities": [
                {"text": "Alice Example", "label": "person", "score": 0.93},
                {"text": "Superlinked", "label": "organization", "score": 0.88},
            ]
        }


async def test_summarize_document_uses_map_reduce_for_large_content() -> None:
    client = _FakeOffloadClient()
    text = ("alpha " * 1200) + "\n\n" + ("bravo " * 1200)

    result = await offload.summarize_document(
        client,
        content=text,
        model="gen",
        gpu="l4",
        max_output_tokens=128,
    )

    assert result["summary"] == "summary 3"
    assert result["metadata"]["chunks"] == 2
    assert result["metadata"]["token_savings_estimate"] > 0
    assert [call["model"] for call in client.chat_calls] == ["gen", "gen", "gen"]
    assert all(call["gpu"] == "l4" for call in client.chat_calls)


async def test_summarize_document_reduces_many_chunks_hierarchically() -> None:
    client = _FakeOffloadClient()
    chunk_count = offload.SUMMARY_REDUCE_BATCH_SIZE + 1
    text = "\n\n".join("x" * offload.SUMMARY_CHUNK_CHARS for _ in range(chunk_count))

    result = await offload.summarize_document(
        client,
        content=text,
        model="gen",
        max_output_tokens=128,
    )

    reduce_prompts = [call["prompt"] for call in client.chat_calls if "SECTION SUMMARIES:" in call["prompt"]]
    assert result["metadata"]["chunks"] == chunk_count
    assert result["metadata"]["reduce_calls"] == 2
    assert result["metadata"]["reduction_rounds"] == 2
    assert result["summary"] == f"summary {chunk_count + 2}"
    assert len(client.chat_calls) == chunk_count + 2
    assert all(prompt.count("## Section") <= offload.SUMMARY_REDUCE_BATCH_SIZE for prompt in reduce_prompts)


def test_chunk_text_cuts_a_long_section_at_a_line_or_a_space() -> None:
    table = "\n".join(f"| {row} | customer {row} | {100_000 + row * 37} EUR |" for row in range(200))
    chunks = offload.chunk_text(table, 1_000)
    assert "".join(chunks) == table
    assert max(map(len, chunks)) <= 1_000
    assert all(chunk.startswith("| ") and chunk.rstrip("\n").endswith(" EUR |") for chunk in chunks)

    sentence = "word " * 500
    chunks = offload.chunk_text(sentence, 1_002)
    assert "".join(chunks) == sentence
    assert max(map(len, chunks)) <= 1_002
    assert all(set(chunk.split()) == {"word"} for chunk in chunks)

    assert offload.chunk_text("x" * 25, 10) == ["x" * 10, "x" * 10, "x" * 5]


@pytest.mark.parametrize(
    ("start", "line"),
    [("1. Results\n", "x" * 250), ("1. Results\n", "word " * 50), ("a ", "x" * 250), (" ", "x" * 250)],
    ids=["heading", "heading-and-words", "word", "space"],
)
def test_chunk_text_keeps_a_short_start_with_the_text_after_it(start: str, line: str) -> None:
    chunks = offload.chunk_text(start + line, 100)

    assert "".join(chunks) == start + line
    assert chunks[0].startswith(start)
    assert 50 < len(chunks[0]) <= 100


@pytest.mark.parametrize(
    "text",
    ["A\n\n\n" + "x" * 250, "\n" + "x" * 250, "x" * 100 + "\n" + " " * 150 + "\n\nB"],
    ids=["three-line-breaks", "line-break-first", "only-spaces"],
)
def test_chunk_text_returns_no_chunk_without_text(text: str) -> None:
    chunks = offload.chunk_text(text, 100)

    assert all(chunk.strip() for chunk in chunks)
    assert "".join("".join(chunks).split()) == "".join(text.split())


async def _summarize_with(finish_reasons: dict[str, str], content: str) -> dict[str, Any]:
    """Summarize ``content`` with the given ``finish_reason`` for each prompt that holds one of the keys."""

    class _FinishClient(_FakeOffloadClient):
        async def chat_completions(self, model: str, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
            response = await super().chat_completions(model, messages, **kwargs)
            prompt = messages[0]["content"]
            response["choices"][0]["finish_reason"] = next(
                (reason for text, reason in finish_reasons.items() if text in prompt), "stop"
            )
            return response

    return await offload.summarize_document(_FinishClient(), content=content, model="gen")


@pytest.mark.parametrize("reason", ["error", "cancelled"])
async def test_summarize_document_refuses_an_unfinished_summary(reason: str) -> None:
    with pytest.raises(offload.OffloadError, match=f"'{reason}'"):
        await _summarize_with({"DOCUMENT:": reason}, "Alice met Bob.")

    sections = "\n\n".join(["alpha " * 1_500, "bravo " * 1_500])
    with pytest.raises(offload.OffloadError, match=f"'{reason}'"):
        await _summarize_with({"SECTION SUMMARIES:": reason}, sections)


async def test_summarize_document_marks_a_summary_that_was_cut() -> None:
    sections = "\n\n".join(["alpha " * 1_500, "bravo " * 1_500])
    for reason, truncated in (("length", True), ("stop", False)):
        one = await _summarize_with({"DOCUMENT:": reason}, "Alice met Bob.")
        many = await _summarize_with({"SECTION SUMMARIES:": reason}, sections)
        for result in (one, many):
            assert result["summary"]
            assert result["metadata"]["truncated"] is truncated
            assert result["metadata"]["truncated_sections"] == 0


async def test_summarize_document_counts_merged_notes_that_were_cut() -> None:
    sections = "\n\n".join(["alpha " * 1_900] * (offload.SUMMARY_REDUCE_BATCH_SIZE + 2))
    result = await _summarize_with({"SECTION SUMMARIES:": "length"}, sections)
    assert result["metadata"]["reduce_calls"] == 3
    assert result["metadata"]["truncated"] is True
    assert result["metadata"]["truncated_sections"] == 2


async def test_summarize_document_counts_the_sections_whose_notes_were_cut() -> None:
    sections = "\n\n".join(["alpha " * 1_500, "bravo " * 1_500, "charlie " * 1_200])

    result = await _summarize_with({"alpha": "length", "charlie": "length"}, sections)
    assert result["metadata"]["chunks"] == 3
    assert result["metadata"]["truncated_sections"] == 2

    result = await _summarize_with({}, sections)
    assert result["metadata"]["truncated_sections"] == 0

    with pytest.raises(offload.OffloadError, match="'error'"):
        await _summarize_with({"bravo": "error"}, sections)


async def test_summarize_document_sends_each_prompt_as_a_capped_chat_completion() -> None:
    client = _FakeOffloadClient()

    result = await offload.summarize_document(client, content="Alice met Bob.", model="gen", max_output_tokens=96)

    (call,) = client.chat_calls
    assert result["summary"] == "summary 1"
    assert "Alice met Bob." in call["prompt"]
    assert call["max_completion_tokens"] == 96
    assert call["wait_for_capacity"] is True
    assert call["provision_timeout_s"] == offload.REQUEST_TIMEOUT_S


@pytest.mark.parametrize(
    "response",
    [
        {"choices": []},
        {"choices": [{"message": {"role": "assistant", "content": None}}]},
        {"choices": [{"message": {"role": "assistant", "content": "   "}}]},
    ],
)
async def test_summarize_document_refuses_a_completion_without_answer_text(response: dict[str, Any]) -> None:
    class _NoAnswerClient(_FakeOffloadClient):
        async def chat_completions(self, model: str, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
            return response

    with pytest.raises(offload.OffloadError):
        await offload.summarize_document(_NoAnswerClient(), content="Alice met Bob.", model="gen")


async def test_extract_entities_returns_entities_and_markdown_table() -> None:
    client = _FakeOffloadClient()

    result = await offload.extract_entities(
        client,
        content="Alice Example works at Superlinked.",
        labels=["person", "organization"],
        model="ner",
    )

    assert result["metadata"]["entity_count"] == 2
    assert result["entities"][0]["text"] == "Alice Example"
    assert "| Alice Example | person | 0.93 |" in result["markdown_table"]
    assert client.extract_calls[0]["labels"] == ["person", "organization"]
    assert client.extract_calls[0]["options"] is None  # the model's own threshold


def test_entities_table_keeps_each_entity_on_one_row() -> None:
    entities = [
        {"text": "12 Main Street\nSpringfield", "label": "address", "score": 0.9},
        {"text": "R|D Labs", "label": "organization", "score": 0.8},
        {"text": r"C:\R\|D", "label": "path", "score": 0.7},
    ]

    rows = offload.entities_table(entities, ["address", "organization", "path"]).splitlines()[4:]

    assert rows == [
        "| 12 Main Street Springfield | address | 0.90 |",
        r"| R\|D Labs | organization | 0.80 |",
        r"| C:\R\\\|D | path | 0.70 |",
    ]


async def test_redact_pii_returns_redacted_text_without_original_map() -> None:
    client = _FakeOffloadClient()

    result = await offload.redact_pii(
        client,
        content="Alice Example can be reached at alice@example.com.",
    )

    assert result["redacted_text"] == "[PERSON_1] can be reached at [EMAIL_1]."
    assert result["metadata"]["span_count"] == 2
    assert result["metadata"]["label_counts"] == {"person": 1, "email": 1}
    assert result["metadata"]["pii_map_returned"] is False
    assert "Alice Example" not in result["redacted_text"]


def test_redact_text_drops_overlapping_lower_score_spans() -> None:
    redacted, placeholder_map, count = offload.redact_text(
        "Alice Example",
        [
            {"label": "person", "start": 0, "end": 5, "score": 0.5},
            {"label": "person", "start": 0, "end": 13, "score": 0.9},
        ],
    )

    assert redacted == "[PERSON_1]"
    assert placeholder_map == {"[PERSON_1]": "Alice Example"}
    assert count == 1


def test_redact_text_maps_the_placeholder_of_overlapping_detections_to_the_whole_range() -> None:
    text = "Ship to 354 Washington Street, Franklin today."
    entities = [
        {"label": "address", "start": 8, "end": 29, "score": 0.9},
        {"label": "location", "start": 23, "end": 39, "score": 0.4},
    ]

    redacted, placeholder_map, _ = offload.redact_text(text, entities)

    assert redacted == "Ship to [ADDRESS_1] today."
    assert placeholder_map == {"[ADDRESS_1]": "354 Washington Street, Franklin"}


def test_redact_text_masks_every_occurrence_of_a_detected_value() -> None:
    # The model found the name and the fax number only once each, but both appear
    # again elsewhere; every copy must get the same placeholder.
    text = (
        "FAX FROM (555) 010-6621\n"
        "Provider: Lucas Brennan, PA-C\n"
        "Signed, Lucas Brennan. Call back on (555) 010-6621. Lucas Brennanson is someone else."
    )
    name_at = text.index("Lucas Brennan.")
    phone_at = text.rindex("(555) 010-6621")
    redacted, placeholder_map, count = offload.redact_text(
        text,
        [
            {"label": "person", "start": name_at, "end": name_at + 13, "score": 0.9},
            {"label": "phone number", "start": phone_at, "end": phone_at + 14, "score": 0.8},
        ],
    )

    assert redacted == (
        "FAX FROM [PHONE_NUMBER_1]\n"
        "Provider: [PERSON_1], PA-C\n"
        "Signed, [PERSON_1]. Call back on [PHONE_NUMBER_1]. Lucas Brennanson is someone else."
    )
    assert placeholder_map == {"[PERSON_1]": "Lucas Brennan", "[PHONE_NUMBER_1]": "(555) 010-6621"}
    assert count == 4


@pytest.mark.parametrize(
    ("content", "labels"),
    [
        ("", ["person"]),
        ("content", []),
    ],
)
async def test_extract_entities_rejects_bad_input(content: str, labels: list[str]) -> None:
    with pytest.raises(offload.OffloadError):
        await offload.extract_entities(_FakeOffloadClient(), content=content, labels=labels)


def test_assign_pages_maps_each_start_offset_to_its_page() -> None:
    spans = [{"page": 1, "start": 0, "end": 5}, {"page": 2, "start": 7, "end": 7}, {"page": 3, "start": 9, "end": 20}]
    entities: list[dict[str, Any]] = [
        {"text": "a", "start": 0},
        {"text": "b", "start": 4},
        {"text": "gap", "start": 6},
        {"text": "c", "start": 9},
        {"text": "d", "start": 19},
        {"text": "no offset"},
    ]

    offload.assign_pages(entities, spans)

    assert [entity.get("page") for entity in entities] == [1, 1, 1, 3, 3, None]


class _WindowAwareClient:
    """Mimics GLiNER on every text it is sent: returns each known phrase found in the
    first ``_GLINER_MAX_WORDS`` words, with start/end relative to that text. Like the
    real model, it silently ignores everything after that.
    """

    def __init__(self, phrases: list[tuple[str, str]]) -> None:
        self.phrases = phrases
        self.calls: list[dict[str, Any]] = []
        self.windows_seen: list[str] = []

    async def extract(self, model: str, items: Any, **kwargs: Any) -> Any:
        self.calls.append({"model": model, "items": items, **kwargs})
        if isinstance(items, list):
            return [self._extract_one(item["text"]) for item in items]
        return self._extract_one(items["text"])

    def _extract_one(self, text: str) -> dict[str, Any]:
        self.windows_seen.append(text)
        words = list(_GLINER_WORD.finditer(text))
        read = text[: words[_GLINER_MAX_WORDS - 1].end()] if len(words) > _GLINER_MAX_WORDS else text
        entities: list[dict[str, Any]] = []
        for phrase, label in self.phrases:
            idx = read.find(phrase)
            while idx != -1:
                entities.append({"text": phrase, "label": label, "start": idx, "end": idx + len(phrase), "score": 0.9})
                idx = read.find(phrase, idx + 1)
        return {"entities": entities}


async def test_redact_pii_redacts_pii_past_the_model_word_limit() -> None:
    # Each paragraph is 40 filler sentences (360 words) and one email address, so all
    # but the first address sit well past the first 384 words GLiNER reads per text.
    emails = [f"member{index}@example.com" for index in range(10)]
    content = "".join(_FILLER * 40 + f"Write to {email} today. " for email in emails)
    client = _WindowAwareClient([(email, "email") for email in emails])

    result = await offload.redact_pii(client, content=content, labels=["email"], model="pii")

    assert [email for email in emails if email in result["redacted_text"]] == []
    assert result["metadata"]["span_count"] == len(emails)


async def test_extract_entities_finds_entities_past_the_model_word_limit() -> None:
    phrase = "Acme Corporation"
    # About 450 words before the phrase: a short text, but longer than GLiNER reads at once.
    content = _FILLER * 50 + f"They signed with {phrase} in May. " + _FILLER * 5
    abs_start = content.index(phrase)
    client = _WindowAwareClient([(phrase, "organization")])

    result = await offload.extract_entities(client, content=content, labels=["organization"], model="gliner")

    spans = [(entity["start"], entity["end"]) for entity in result["entities"] if entity["text"] == phrase]
    assert spans == [(abs_start, abs_start + len(phrase))]


async def test_extract_entities_chunks_large_content_and_shifts_offsets() -> None:
    phrase = "Acme Corporation"
    # Past the first window, so it is only found in a later chunk.
    content = ("lorem " * (offload.EXTRACT_WINDOW_WORDS + 30)) + phrase + (" ipsum" * 200)
    abs_start = content.index(phrase)

    client = _WindowAwareClient([(phrase, "organization")])
    result = await offload.extract_entities(client, content=content, labels=["organization"], model="gliner")

    assert len(client.windows_seen) > 1  # actually chunked
    assert phrase not in client.windows_seen[0]
    matches = [e for e in result["entities"] if e["text"] == phrase]
    assert len(matches) == 1
    assert matches[0]["start"] == abs_start
    assert matches[0]["end"] == abs_start + len(phrase)


class _ScannedDocumentClient(_WindowAwareClient):
    """VL-OCR returns one page of text per image item; GLiNER behaves as ``_WindowAwareClient``."""

    def __init__(self, pages: list[str], phrases: list[tuple[str, str]]) -> None:
        super().__init__(phrases)
        self.pages = pages

    async def extract(self, model: str, items: Any, **kwargs: Any) -> Any:
        if isinstance(items, list) and items and "images" in items[0]:
            return [{"entities": [{"text": page, "label": "mineru_text", "score": 1.0}]} for page in self.pages]
        return await super().extract(model, items, **kwargs)


async def test_extract_entities_gives_the_page_of_each_entity_in_a_scanned_pdf(make_pdf: Any) -> None:
    pages = [
        _FILLER * 30 + "Acme Corporation signed.",
        _FILLER * 30 + "Globex Inc paid.",
        _FILLER * 30 + "Acme Corporation renewed.",
    ]
    client = _ScannedDocumentClient(pages, [("Acme Corporation", "organization"), ("Globex Inc", "organization")])
    document = await jobs.docs_to_markdown(
        client, document_base64=base64.b64encode(make_pdf(3)).decode(), filename="scan.pdf", engine="vl-ocr"
    )

    result = await offload.extract_entities(
        client,
        content=document["markdown"],
        labels=["organization"],
        model="gliner",
        page_spans=document["metadata"]["page_spans"],
    )

    assert len(client.windows_seen) > 1  # windowed, so offsets were shifted back
    assert [(entity["text"], entity["page"]) for entity in result["entities"]] == [
        ("Acme Corporation", 1),
        ("Globex Inc", 2),
        ("Acme Corporation", 3),
    ]


async def test_extract_entities_without_page_spans_adds_no_page() -> None:
    client = _WindowAwareClient([("Acme Corporation", "organization")])

    result = await offload.extract_entities(client, content="Acme Corporation signed.", labels=["org"], model="gliner")

    assert "page" not in result["entities"][0]


async def test_extract_entities_dedupes_phrase_in_window_overlap() -> None:
    phrase = "Globex Inc"
    # Inside the overlap region, so it is seen in two adjacent windows.
    pos_words = offload.EXTRACT_WINDOW_WORDS - offload.EXTRACT_OVERLAP_WORDS + 20
    content = ("lorem " * pos_words) + phrase + (" ipsum" * 300)
    client = _WindowAwareClient([(phrase, "organization")])

    result = await offload.extract_entities(client, content=content, labels=["organization"], model="gliner")

    assert sum(phrase in window for window in client.windows_seen) == 2
    matches = [e for e in result["entities"] if e["text"] == phrase]
    assert len(matches) == 1
    assert matches[0]["start"] == content.index(phrase)


async def test_redact_pii_chunks_large_content_and_redacts_full_span() -> None:
    ssn = "123-45-6789"
    content = ("lorem " * (offload.EXTRACT_WINDOW_WORDS + 200)) + "SSN: " + ssn + " end"
    client = _WindowAwareClient([(ssn, "social security number")])

    result = await offload.redact_pii(client, content=content, labels=["social security number"], model="pii")

    assert len(client.windows_seen) > 1
    assert ssn not in result["redacted_text"]
    assert "[SOCIAL_SECURITY_NUMBER_1]" in result["redacted_text"]
    assert result["metadata"]["span_count"] == 1


def test_extract_windows_fit_the_model_word_limit_and_cover_the_text() -> None:
    content = _FILLER * 200
    windows = offload._extract_windows(content, offload.EXTRACT_WINDOW_WORDS, offload.EXTRACT_OVERLAP_WORDS)

    assert len(windows) > 1
    assert offload.EXTRACT_WINDOW_WORDS < _GLINER_MAX_WORDS
    for base, window in windows:
        assert content[base : base + len(window)] == window
        assert len(_GLINER_WORD.findall(window)) <= offload.EXTRACT_WINDOW_WORDS
    # Neighbors overlap, and together the windows run from the first word to the last.
    assert windows[0][0] == 0
    assert windows[-1][0] + len(windows[-1][1]) == len(content.rstrip())
    for (base, window), (next_base, _) in pairwise(windows):
        assert next_base < base + len(window)


def test_extract_windows_stay_bounded_for_text_without_word_breaks() -> None:
    content = "x" * 100_000
    windows = offload._extract_windows(content, offload.EXTRACT_WINDOW_WORDS, offload.EXTRACT_OVERLAP_WORDS)

    assert max(len(window) for _, window in windows) <= offload.EXTRACT_WINDOW_WORDS * offload.EXTRACT_MAX_WORD_CHARS
    assert windows[-1][0] + len(windows[-1][1]) == len(content)


async def test_redact_pii_batches_windows_and_sends_its_score_threshold() -> None:
    content = _FILLER * 300
    windows = offload._extract_windows(content, offload.EXTRACT_WINDOW_WORDS, offload.EXTRACT_OVERLAP_WORDS)
    assert len(windows) > offload.EXTRACT_BATCH_WINDOWS
    client = _WindowAwareClient([])

    await offload.redact_pii(client, content=content, labels=["person"], model="pii")

    # Every window is sent once, in order, at most EXTRACT_BATCH_WINDOWS to a request.
    assert [item["text"] for call in client.calls for item in call["items"]] == [window for _, window in windows]
    assert len(client.calls) == math.ceil(len(windows) / offload.EXTRACT_BATCH_WINDOWS)
    assert all(call["options"] == {"threshold": offload.MIN_PII_SCORE} for call in client.calls)


@pytest.mark.parametrize("tool", ["extract", "redact"])
async def test_extraction_rejects_content_over_cap(tool: str) -> None:
    client = _FakeOffloadClient()
    oversized = "z" * (offload.EXTRACT_MAX_CHARS + 1)
    with pytest.raises(offload.OffloadError, match="extraction limit"):
        if tool == "extract":
            await offload.extract_entities(client, content=oversized, labels=["person"], model="g")
        else:
            await offload.redact_pii(client, content=oversized, labels=["person"], model="g")


def test_redact_text_masks_copies_in_other_case_and_across_lines() -> None:
    text = "LUCAS BRENNAN\nSigned, Lucas\nBrennan. Notes by Lucas Brennan."
    at = text.rindex("Lucas Brennan")
    redacted, _, count = offload.redact_text(text, [{"label": "person", "start": at, "end": at + 13, "score": 0.9}])

    assert redacted == "[PERSON_1]\nSigned, [PERSON_1]. Notes by [PERSON_1]."
    assert count == 3


def test_redact_text_masks_a_one_word_value_only_in_its_own_spelling_or_capitals() -> None:
    text = "Will signed. WILL SMITH will call, and Will will too."
    redacted, _, count = offload.redact_text(text, [{"label": "person", "start": 0, "end": 4, "score": 0.9}])

    assert redacted == "[PERSON_1] signed. [PERSON_1] SMITH will call, and [PERSON_1] will too."
    assert count == 3


def test_redact_text_does_not_mask_a_detected_value_inside_a_longer_address() -> None:
    text = "Write to a@b.com, not a@b.com.au or ops@b.com"
    redacted, _, count = offload.redact_text(
        text,
        [
            {"label": "email", "start": 9, "end": 16, "score": 0.9},
            {"label": "domain", "start": text.rindex("b.com"), "end": len(text), "score": 0.9},
        ],
    )

    assert redacted == "Write to [EMAIL_1], not a@b.com.au or ops@[DOMAIN_1]"
    assert count == 2


@pytest.mark.parametrize(
    ("text", "label", "value", "expected"),
    [
        ("a@b.com, ops+a@b.com", "email", "a@b.com", "[EMAIL_1], ops+a@b.com"),
        ("example.com and my-example.com", "domain", "example.com", "[DOMAIN_1] and my-example.com"),
        (
            "Mail a@b.com. Or (a@b.com); a@b.com!",
            "email",
            "a@b.com",
            "Mail [EMAIL_1]. Or ([EMAIL_1]); [EMAIL_1]!",
        ),
    ],
)
def test_redact_text_copy_boundaries_for_addresses(text: str, label: str, value: str, expected: str) -> None:
    at = text.index(value)
    redacted, _, _ = offload.redact_text(text, [{"label": label, "start": at, "end": at + len(value), "score": 0.9}])

    assert redacted == expected


def test_redact_text_masks_many_copies_of_a_value() -> None:
    copies = 50_000
    text = "a@b.co " * copies
    redacted, placeholder_map, count = offload.redact_text(
        text, [{"label": "email", "start": 0, "end": 6, "score": 0.9}]
    )

    assert redacted == "[EMAIL_1] " * copies
    assert placeholder_map == {"[EMAIL_1]": "a@b.co"}
    assert count == copies


def test_redact_text_masks_a_copy_after_copies_that_overlap_the_detection() -> None:
    text = "John John John John John"
    redacted, placeholder_map, count = offload.redact_text(
        text, [{"label": "person", "start": 5, "end": 14, "score": 0.9}]
    )

    assert redacted == "John [PERSON_1] [PERSON_1]"
    assert placeholder_map == {"[PERSON_1]": "John John"}
    assert count == 2


def test_redact_text_keeps_word_edges_for_a_value_with_surrounding_whitespace() -> None:
    text = "Al \nAlso Al."
    redacted, _, count = offload.redact_text(text, [{"label": "person", "start": 0, "end": 4, "score": 0.9}])

    assert redacted == "[PERSON_1]Also [PERSON_1]."
    assert count == 2


def test_redact_text_orders_copies_by_the_value_without_padding() -> None:
    text = "Al    \nAl Li\nAl Li"
    entities = [
        {"label": "person", "start": 0, "end": 7, "score": 0.9},
        {"label": "person", "start": 7, "end": 12, "score": 0.9},
    ]
    redacted, _, count = offload.redact_text(text, entities)

    assert redacted == "[PERSON_1][PERSON_2]\n[PERSON_2]"
    assert count == 3


def test_redact_text_keeps_the_case_rule_for_a_value_with_surrounding_whitespace() -> None:
    text = "Will \nwill call. WILL did."
    redacted, _, count = offload.redact_text(text, [{"label": "person", "start": 0, "end": 6, "score": 0.9}])

    assert redacted == "[PERSON_1]will call. [PERSON_1] did."
    assert count == 2


def test_redact_text_masks_copies_of_many_distinct_values() -> None:
    emails = [f"u{index}@x.io" for index in range(2_000)]
    block = " ".join(emails)
    text = "\n".join([block] * 3)
    entities = []
    at = 0
    for email in emails:
        entities.append({"label": "email", "start": at, "end": at + len(email), "score": 0.9})
        at += len(email) + 1

    redacted, placeholder_map, count = offload.redact_text(text, entities)

    placeholders = " ".join(f"[EMAIL_{index + 1}]" for index in range(len(emails)))
    assert redacted == "\n".join([placeholders] * 3)
    assert len(placeholder_map) == len(emails)
    assert count == 3 * len(emails)


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("aa aa", "aa aa aa aa aa"),
        ("Kelvin Brown", "Kelvin Brown, \u212aelvin brown and kelvin-Brown"),
        ("José Núñez", "José Núñez and JOSÉ NÚÑEZ"),
        ("(555) 010-6621", "(555) 010-6621 or (555) 010-6621x"),
        ("a@b.com", "a@b.com, ops+a@b.com, A@B.COM."),
        ("Al \n", "Al, Also al"),
    ],
)
def test_copies_match_a_full_scan(value: str, text: str) -> None:
    run_starts = offload._word_run_starts(text, [value])
    pattern = offload._whole_value_pattern(value)

    found = [match.span() for match in offload._copies(text, value, run_starts)]

    compiled = re.compile(pattern, flags=re.IGNORECASE)
    every_start = [match.span() for start in range(len(text) + 1) if (match := compiled.match(text, start))]
    assert found == every_start
    assert found


async def test_redact_pii_masks_off_the_event_loop_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    threads: list[threading.Thread] = []

    def _recording_redact_text(text: str, entities: Any) -> tuple[str, dict[str, str], int]:
        threads.append(threading.current_thread())
        return text, {}, 0

    monkeypatch.setattr(offload, "redact_text", _recording_redact_text)

    await offload.redact_pii(_FakeOffloadClient(), content="Alice Example can be reached at alice@example.com.")

    assert threads
    assert threads[0] is not threading.current_thread()
