"""MCP-backed document offload jobs."""

from __future__ import annotations

import asyncio
import re
import string
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from operator import itemgetter
from typing import Any

from sie_mcp.config import DEFAULT_EXTRACT_MODEL, DEFAULT_PII_MODEL
from sie_mcp.ocr_routing import _item_error

SUMMARY_CHUNK_CHARS = 12_000
SUMMARY_MAP_MAX_TOKENS = 400
SUMMARY_REDUCE_MAX_TOKENS = 700
SUMMARY_REDUCE_BATCH_SIZE = 12

# Defaults for direct offload callers; the MCP tools pass the env-overridable
# config values (SIE_MCP_EXTRACT_MODEL / SIE_MCP_PII_MODEL) instead.
EXTRACT_MODEL = DEFAULT_EXTRACT_MODEL
PII_MODEL = DEFAULT_PII_MODEL

DEFAULT_PII_LABELS = [
    "person",
    "email",
    "phone number",
    "address",
    "social security number",
    "credit card number",
    "passport number",
    "date of birth",
    "ip address",
]

REQUEST_TIMEOUT_S = 600.0
# Lowest score redact_pii keeps. It is sent as the request threshold; otherwise
# the server applies the model's default (0.5) and drops lower spans first.
MIN_PII_SCORE = 0.3

# Bounded windowing for the GLiNER extract/redact path. A GLiNER model reads
# ``max_len`` words of a text at once (384 for the default models), where a word
# is a match of ``_GLINER_WORD``, so every punctuation mark counts as one. The
# label prompt does not count toward that limit. Older servers silently ignored
# the rest of a longer text; current servers read it in windows of their own but
# fail an item that needs too many. A document is therefore split here into
# overlapping windows of EXTRACT_WINDOW_WORDS words, under the smallest ``max_len`` of the GLiNER models
# in the catalog (296) so that any configured model reads each window whole, and
# the entities are merged with offsets shifted back to the original text. The overlap is longer than the
# longest span the default models predict (12 words), so an entity that
# straddles a window edge is whole in at least one window; a detection that
# touches an interior window edge (likely truncated) is dropped in favor of the
# neighbor window's full span, except in redact_pii, which masks both. A run of
# word characters longer than EXTRACT_MAX_WORD_CHARS counts as several words, so text without breaks still
# gives bounded windows. Windows are sent EXTRACT_BATCH_WINDOWS per request, and
# EXTRACT_MAX_CHARS bounds the fan-out so one call cannot spawn an unbounded
# number of GLiNER requests.
_GLINER_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")
EXTRACT_WINDOW_WORDS = 256
EXTRACT_OVERLAP_WORDS = 32
EXTRACT_MAX_WORD_CHARS = 32
EXTRACT_BATCH_WINDOWS = 8
EXTRACT_MAX_CHARS = 1_000_000

_MAP_PROMPT = (
    "Summarize the following document section into at most 10 dense bullet "
    "points. Keep concrete facts, names, numbers, and decisions; drop "
    "boilerplate.\n\nSECTION:\n{chunk}\n\nBULLET SUMMARY:"
)

_REDUCE_PROMPT = (
    "The following are bullet summaries of consecutive sections of one "
    "document. Merge them into a single coherent markdown summary with a "
    "short opening paragraph and a bullet list of the key points. Do not "
    "invent facts.\n\nSECTION SUMMARIES:\n{parts}\n\nFINAL SUMMARY:"
)

_SINGLE_PROMPT = (
    "Summarize the following document as markdown: a short opening paragraph "
    "followed by a bullet list of the key points. Keep concrete facts, "
    "names, numbers, and decisions. Do not invent facts.\n\nDOCUMENT:\n{text}\n\nSUMMARY:"
)


class OffloadError(ValueError):
    """Raised when an MCP offload request is malformed or returns unusable output."""


def chunk_text(text: str, chunk_chars: int = SUMMARY_CHUNK_CHARS) -> list[str]:
    """Split text on paragraph boundaries into chunks of at most ``chunk_chars``.

    A longer paragraph is cut after the last line break in the second half of the
    window, else after the last space there, else at ``chunk_chars``. So a short first
    line stays with the text below it.
    """
    if chunk_chars <= 0:
        raise OffloadError("chunk_chars must be positive")
    if len(text) <= chunk_chars:
        return [text]

    half = chunk_chars // 2
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for paragraph in text.split("\n\n"):
        while len(paragraph) > chunk_chars:
            if current:
                chunks.append("\n\n".join(current))
                current, current_len = [], 0
            cut = (
                paragraph.rfind("\n", half, chunk_chars) + 1
                or paragraph.rfind(" ", half, chunk_chars) + 1
                or chunk_chars
            )
            chunks.append(paragraph[:cut])
            paragraph = paragraph[cut:]
        if current_len + len(paragraph) + 2 > chunk_chars and current:
            chunks.append("\n\n".join(current))
            current, current_len = [], 0
        current.append(paragraph)
        current_len += len(paragraph) + 2
    if current:
        chunks.append("\n\n".join(current))
    return [chunk for chunk in chunks if chunk.strip()]


def estimate_tokens_saved(input_chars: int, artifact_chars: int) -> int:
    """Estimate context tokens avoided when the agent reads the smaller artifact."""
    return max(input_chars // 4 - artifact_chars // 4, 0)


async def summarize_document(
    client: Any,
    *,
    content: str,
    model: str,
    gpu: str | None = None,
    max_output_tokens: int = SUMMARY_REDUCE_MAX_TOKENS,
) -> dict[str, Any]:
    """Summarize content on the SIE cluster using a bounded map-reduce flow.

    A summary cut off at ``max_output_tokens`` is returned with ``truncated`` in the
    metadata. ``truncated_sections`` counts the notes on parts of a long document that
    were cut off at their own limit.
    """
    if not content.strip():
        raise OffloadError("content contains no text to summarize")

    chunks = chunk_text(content, SUMMARY_CHUNK_CHARS)
    reduce_tokens = max(1, max_output_tokens)
    map_tokens = min(SUMMARY_MAP_MAX_TOKENS, reduce_tokens)
    reduce_calls = 0
    reduction_rounds = 0
    truncated_sections = 0

    if len(chunks) == 1:
        summary, truncated = await _complete(
            client, model, _SINGLE_PROMPT.format(text=chunks[0]), max_tokens=reduce_tokens, gpu=gpu
        )
    else:
        summaries: list[str] = []
        for chunk in chunks:
            notes, cut = await _complete(client, model, _MAP_PROMPT.format(chunk=chunk), max_tokens=map_tokens, gpu=gpu)
            summaries.append(notes)
            truncated_sections += cut
        summary, reduction_rounds, cuts = await _reduce_summaries(
            client,
            summaries,
            model=model,
            gpu=gpu,
            max_new_tokens=reduce_tokens,
        )
        reduce_calls = len(cuts)
        truncated_sections += sum(cuts[:-1])
        truncated = cuts[-1]

    summary = summary.strip()
    if not summary:
        raise OffloadError("model returned an empty summary")

    return {
        "summary": summary,
        "metadata": {
            "input_chars": len(content),
            "summary_chars": len(summary),
            "chunks": len(chunks),
            "truncated": truncated,
            "truncated_sections": truncated_sections,
            "reduce_calls": reduce_calls,
            "reduction_rounds": reduction_rounds,
            "token_savings_estimate": estimate_tokens_saved(len(content), len(summary)),
        },
    }


async def _reduce_summaries(
    client: Any,
    summaries: list[str],
    *,
    model: str,
    gpu: str | None,
    max_new_tokens: int,
) -> tuple[str, int, list[bool]]:
    """Reduce map summaries recursively so no prompt contains every section.

    Returns the summary, the number of rounds, and for each call whether its answer was
    cut off. The last call gives the summary.
    """
    if not summaries:
        raise OffloadError("no summaries to reduce")

    batch_size = max(2, SUMMARY_REDUCE_BATCH_SIZE)
    current = summaries
    cuts: list[bool] = []
    reduction_rounds = 0
    while len(current) > 1:
        reduction_rounds += 1
        next_round: list[str] = []
        for batch in _batches(current, batch_size):
            if len(batch) == 1:
                next_round.append(batch[0])
                continue
            parts = "\n\n".join(f"## Section {i}\n{part}" for i, part in enumerate(batch, start=1))
            merged, cut = await _complete(
                client, model, _REDUCE_PROMPT.format(parts=parts), max_tokens=max_new_tokens, gpu=gpu
            )
            next_round.append(merged)
            cuts.append(cut)
        if len(next_round) >= len(current):
            raise OffloadError("summary reduction did not make progress")
        current = next_round
    return current[0], reduction_rounds, cuts


def _batches(items: Sequence[str], batch_size: int) -> list[list[str]]:
    return [list(items[index : index + batch_size]) for index in range(0, len(items), batch_size)]


def answer_was_cut(choice: Any) -> bool:
    """Whether the answer was cut off at its token limit.

    Raises:
        OffloadError: The model stopped for another reason than the end of its answer.
    """
    reason = choice.get("finish_reason") if isinstance(choice, Mapping) else None
    if reason not in (None, "stop", "length"):
        raise OffloadError(f"the model did not finish its answer (finish_reason {reason!r})")
    return reason == "length"


async def _complete(client: Any, model: str, prompt: str, *, max_tokens: int, gpu: str | None) -> tuple[str, bool]:
    """Run one summary prompt as a chat completion; return the answer text and whether it was cut off.

    The chat route renders the model's chat template, so the instruction is a
    user turn and the profile's template settings apply (Qwen3.5's
    ``enable_thinking: false``). A native ``/v1/generate`` text prompt skips the
    template: an instruction-tuned model may continue the text instead of
    answering it, or spend tokens on reasoning that is never returned.
    """
    response = await client.chat_completions(
        model,
        [{"role": "user", "content": prompt}],
        max_completion_tokens=max_tokens,
        gpu=gpu,
        wait_for_capacity=True,
        provision_timeout_s=REQUEST_TIMEOUT_S,
    )
    choices = response.get("choices") if isinstance(response, Mapping) else None
    first = choices[0] if isinstance(choices, Sequence) and choices else None
    message = first.get("message") if isinstance(first, Mapping) else None
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, str):
        raise OffloadError("generation result did not include text")
    return content, answer_was_cut(first)


def _extract_windows(content: str, window_words: int, overlap_words: int) -> list[tuple[int, str]]:
    """Overlapping ``(base_offset, window)`` tuples of at most ``window_words`` GLiNER words each."""
    words = [
        (start, min(start + EXTRACT_MAX_WORD_CHARS, match.end()))
        for match in _GLINER_WORD.finditer(content)
        for start in range(match.start(), match.end(), EXTRACT_MAX_WORD_CHARS)
    ]
    if len(words) <= window_words:
        return [(0, content)]
    step = max(1, window_words - overlap_words)
    windows: list[tuple[int, str]] = []
    for first in range(0, len(words), step):
        last = min(first + window_words, len(words)) - 1
        start, end = words[first][0], words[last][1]
        windows.append((start, content[start:end]))
        if last == len(words) - 1:
            break
    return windows


async def _gliner_entities(
    client: Any,
    *,
    content: str,
    labels: Sequence[str],
    model: str,
    gpu: str | None,
    threshold: float | None = None,
    keep_clipped: bool = False,
) -> list[dict[str, Any]]:
    """Run GLiNER over ``content`` in word windows and merge offset-adjusted spans.

    GLiNER reads only the first ``max_len`` words of each text, so ``content`` is
    split into overlapping windows of at most ``EXTRACT_WINDOW_WORDS`` words, sent
    ``EXTRACT_BATCH_WINDOWS`` per request; each window's entities are shifted back
    to the original offsets and de-duplicated. A detection clipped at an interior
    window edge is dropped (its overlapping neighbor holds the full span), or with
    ``keep_clipped`` returned with ``clipped`` set, because the neighbor can miss it. Inputs
    over ``EXTRACT_MAX_CHARS`` are rejected rather than fanned into an unbounded
    number of GLiNER calls. ``threshold`` replaces the model's default minimum score.
    """
    if len(content) > EXTRACT_MAX_CHARS:
        raise OffloadError(
            f"content is {len(content)} characters, over the {EXTRACT_MAX_CHARS}-character "
            "extraction limit; summarize or section the document first, or send a smaller piece"
        )
    options = None if threshold is None else {"threshold": threshold}

    async def _run(texts: list[str]) -> list[list[Mapping[str, Any]]]:
        results = await client.extract(
            model,
            [{"text": text} for text in texts],
            labels=list(labels),
            options=options,
            gpu=gpu,
            wait_for_capacity=True,
            provision_timeout_s=REQUEST_TIMEOUT_S,
        )
        # A window that failed has no entities, which must not pass for text that holds none.
        for result in results:
            if error := _item_error(result):
                raise OffloadError(f"a part of the text could not be processed: {error}")
        return [list(result.get("entities", [])) for result in results]

    windows = _extract_windows(content, EXTRACT_WINDOW_WORDS, EXTRACT_OVERLAP_WORDS)
    window_entities: list[list[Mapping[str, Any]]] = []
    for index in range(0, len(windows), EXTRACT_BATCH_WINDOWS):
        window_entities += await _run([window for _, window in windows[index : index + EXTRACT_BATCH_WINDOWS]])
    if len(windows) == 1:
        return [dict(entity) for entity in window_entities[0]]

    merged: dict[tuple[Any, ...], dict[str, Any]] = {}
    last = len(windows) - 1
    for position, ((base, window), entities) in enumerate(zip(windows, window_entities, strict=True)):
        window_len = len(window)
        for entity in entities:
            start = entity.get("start")
            end = entity.get("end")
            # Drop detections clipped at an interior window edge; the overlapping
            # neighbor window holds the full, untruncated span.
            clipped = (position != 0 and start == 0) or (position != last and end == window_len)
            if clipped and not keep_clipped:
                continue
            shifted = dict(entity)
            if clipped:
                shifted["clipped"] = True
            if start is not None:
                shifted["start"] = int(start) + base
            if end is not None:
                shifted["end"] = int(end) + base
            key = (shifted.get("start"), shifted.get("end"), shifted.get("label"), shifted.get("text"), clipped)
            existing = merged.get(key)
            if existing is None or float(shifted.get("score", 0.0)) > float(existing.get("score", 0.0)):
                merged[key] = shifted
    return sorted(
        merged.values(),
        key=lambda entity: (entity["start"] if entity.get("start") is not None else 0, str(entity.get("label", ""))),
    )


async def extract_entities(
    client: Any,
    *,
    content: str,
    labels: list[str],
    model: str = EXTRACT_MODEL,
    gpu: str | None = None,
    page_spans: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract zero-shot entities and return a compact table.

    ``page_spans`` is the ``page_spans`` metadata of the ``docs_to_markdown`` result
    that ``content`` is the markdown of. With it, each entity with a ``start`` also
    gets the 1-based ``page`` that offset falls on, where that page is known.
    """
    if not content.strip():
        raise OffloadError("content contains no text to extract from")
    labels = [label.strip() for label in labels if label.strip()]
    if not labels:
        raise OffloadError("at least one entity label is required")

    entities = await _gliner_entities(client, content=content, labels=labels, model=model, gpu=gpu)
    if page_spans:
        assign_pages(entities, page_spans)
    table = entities_table(entities, labels)
    return {
        "entities": entities,
        "markdown_table": table,
        "metadata": {
            "input_chars": len(content),
            "entity_count": len(entities),
            "label_counts": dict(Counter(entity.get("label", "") for entity in entities)),
            "token_savings_estimate": estimate_tokens_saved(len(content), len(table)),
        },
    }


def assign_pages(entities: Iterable[dict[str, Any]], page_spans: Sequence[Mapping[str, Any]]) -> None:
    """Set each entity's ``page`` to the span its ``start`` offset falls in.

    ``page_spans`` are ``{page, start, end}`` in text order. An offset in the separator
    between two pages counts toward the page before it. In a span whose ``page`` is
    ``None`` an entity gets no page.
    """
    starts = [int(span["start"]) for span in page_spans]
    for entity in entities:
        start = entity.get("start")
        if start is None:
            continue
        page = page_spans[max(bisect_right(starts, int(start)) - 1, 0)]["page"]
        if page is not None:
            entity["page"] = int(page)


def _table_cell(value: Any) -> str:
    """Keep ``value`` in one markdown cell: a line break or a bare ``|`` would end it."""
    # Backslashes right before a ``|`` are doubled, or they would escape the escape.
    return re.sub(r"(?<!\\)(\\*)\|", r"\1\1\\|", " ".join(str(value).split()))


def entities_table(entities: Sequence[Mapping[str, Any]], labels: list[str]) -> str:
    """Render extracted entities as a markdown table."""
    lines = ["| Entity | Label | Score |", "| --- | --- | --- |"]
    for entity in entities:
        text = _table_cell(entity.get("text", ""))
        label = _table_cell(entity.get("label", ""))
        score = float(entity.get("score", 0.0))
        lines.append(f"| {text} | {label} | {score:.2f} |")
    header = f"# Extracted entities ({', '.join(labels)})\n"
    return header + "\n" + "\n".join(lines) + "\n"


async def redact_pii(
    client: Any,
    *,
    content: str,
    labels: list[str] | None = None,
    model: str = PII_MODEL,
    gpu: str | None = None,
) -> dict[str, Any]:
    """Redact PII spans and return only the redacted text plus counts."""
    if not content.strip():
        raise OffloadError("content contains no text to redact")
    resolved_labels = labels or DEFAULT_PII_LABELS

    entities = await _gliner_entities(
        client,
        content=content,
        labels=resolved_labels,
        model=model,
        gpu=gpu,
        threshold=MIN_PII_SCORE,
        keep_clipped=True,
    )
    if any(entity.get("start") is None or entity.get("end") is None for entity in entities):
        raise OffloadError(f"model {model!r} gave no position for a detection, so the text cannot be redacted")
    redacted, placeholder_map, span_count = await asyncio.to_thread(redact_text, content, entities)
    return {
        "redacted_text": redacted,
        "metadata": {
            "span_count": span_count,
            "label_counts": _label_counts_from_placeholders(placeholder_map),
            "token_savings_estimate": estimate_tokens_saved(len(content), len(redacted)),
            "pii_map_returned": False,
        },
    }


def _placeholder_base(label: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", label.upper()).strip("_")


def redact_text(text: str, entities: Sequence[Mapping[str, Any]]) -> tuple[str, dict[str, str], int]:
    """Replace each detected span, and every other copy of a detected value, with a placeholder.

    Original values stay server-side only. Returns ``(redacted_text, placeholder_map,
    replaced_count)``: ``placeholder_map`` has one entry per distinct value, and
    ``replaced_count`` counts every masked occurrence, so it can exceed the number of
    values when a value appears more than once.
    """
    spans = [
        entity
        for entity in entities
        if entity.get("start") is not None
        and entity.get("end") is not None
        and float(entity.get("score", 1.0)) >= MIN_PII_SCORE
    ]
    # A clipped detection may be a fragment, such as the house number of an address. It goes
    # last, so that a whole detection over it gives the label and the value to find copies of.
    spans.sort(
        key=lambda entity: (
            bool(entity.get("clipped")),
            -float(entity.get("score", 0.0)),
            int(entity["start"]),
        )
    )

    chosen: list[Mapping[str, Any]] = []
    masked = bytearray(len(text))
    for span in spans:
        if _claim(masked, int(span["start"]), int(span["end"])):
            chosen.append(span)

    # Overlapping detections are masked as one range, so that no detected character stays
    # in the text. ``rank`` is the place in ``spans`` of the first one there, which gives
    # the range its label.
    ranges: list[tuple[int, int, int]] = []
    for rank, span in sorted(enumerate(spans), key=lambda item: int(item[1]["start"])):
        start, end = int(span["start"]), int(span["end"])
        if ranges and start < ranges[-1][1]:
            range_start, range_end, range_rank = ranges[-1]
            ranges[-1] = (range_start, max(range_end, end), min(range_rank, rank))
        else:
            ranges.append((start, end, rank))
    ranges.sort(key=itemgetter(2))

    placeholder_map: dict[str, str] = {}
    label_counters: dict[str, int] = {}
    assignments: dict[tuple[str, str], str] = {}
    replacements: list[tuple[int, int, str]] = []

    def _placeholder(value: str, label: str) -> str:
        key = (value, label)
        if key not in assignments:
            base = _placeholder_base(label)
            label_counters[base] = label_counters.get(base, 0) + 1
            assignments[key] = f"[{base}_{label_counters[base]}]"
            placeholder_map[assignments[key]] = value
        return assignments[key]

    # Label of the highest-scoring detection of each value (``ranges`` and ``chosen`` are
    # score-ordered). A detection inside a longer range gets a placeholder of its own only
    # when a copy of it is found.
    value_labels: dict[str, str] = {}
    for start, end, rank in ranges:
        value, label = text[start:end], str(spans[rank]["label"])
        replacements.append((start, end, _placeholder(value, label)))
        value_labels.setdefault(value, label)
        masked[start:end] = b"\x01" * len(value)
    for span in chosen:
        value_labels.setdefault(text[int(span["start"]) : int(span["end"])], str(span["label"]))

    # The model can find a value in one place and miss it in another (a name in a
    # signature line, a fax number in a page header). Mask every other copy of each
    # detected value with the same placeholder: ignoring case, and with any run of
    # whitespace between its words, so "LUCAS BRENNAN" and a name broken across a line
    # are caught too. Other spellings of a value (a phone number in another format, a
    # surname on its own) are not. Longer values go first so a shorter one cannot
    # claim part of a longer one; a copy that overlaps an already-masked span is left
    # to that span. Word edges hold so "Al" never masks "Also". A one-word value of
    # letters matches only its own spelling or capitals, so "Will" never masks "will".
    run_starts = _word_run_starts(text, value_labels)
    for value, label in sorted(value_labels.items(), key=lambda item: -len(" ".join(item[0].split()))):
        word = value.strip()
        if not word:
            continue
        for match in _copies(text, value, run_starts):
            start, end = match.start(), match.end()
            if word.isalpha() and match.group() not in (word, word.upper()):
                continue
            if _claim(masked, start, end):
                replacements.append((start, end, _placeholder(value, label)))

    pieces: list[str] = []
    position = 0
    for start, end, placeholder in sorted(replacements):
        pieces.append(text[position:start])
        pieces.append(placeholder)
        position = end
    pieces.append(text[position:])

    return "".join(pieces), placeholder_map, len(replacements)


def _claim(masked: bytearray, start: int, end: int) -> bool:
    """Mark ``text[start:end]`` as masked, unless any character of it already is."""
    if masked.find(1, start, end) != -1:
        return False
    masked[start:end] = b"\x01" * len(masked[start:end])
    return True


def _first_ascii_run(value: str) -> str | None:
    """The lower-cased leading word run of an ASCII value that starts with one, else ``None``."""
    run = re.match(r"\w+", value.strip())
    return run.group().lower() if run and value.isascii() else None


def _word_run_starts(text: str, values: Iterable[str]) -> dict[str, list[int]]:
    """Start offsets of the word runs of ``text`` that can begin a copy of an ASCII value, by run.

    A copy of an ASCII value that starts with a word character begins at a word run
    of ``text`` that matches the value's leading run under ``re.IGNORECASE``. Besides
    ASCII case, that flag matches a few non-ASCII letters to ASCII ones (``ſ`` to
    ``s``, the Kelvin sign to ``k``), so those are folded before comparing.
    """
    wanted = {run for run in map(_first_ascii_run, values) if run}
    starts: dict[str, list[int]] = defaultdict(list)
    if not wanted:
        return starts
    folds: dict[int, str] = {}
    for char in set(text):
        if not char.isascii() and re.fullmatch(r"[a-z]", char, flags=re.IGNORECASE):
            folds[ord(char)] = next(
                letter for letter in string.ascii_lowercase if re.fullmatch(letter, char, flags=re.IGNORECASE)
            )
    for run in re.finditer(r"\w+", text):
        key = run.group().translate(folds).lower()
        if key in wanted:
            starts[key].append(run.start())
    return starts


def _copies(text: str, value: str, run_starts: Mapping[str, list[int]]) -> Iterator[re.Match[str]]:
    """Every match of ``value``'s whole-value pattern, one per start offset, overlapping ones included.

    An ASCII value that starts with a word run is matched only at the offsets in
    ``run_starts``, so the text is not rescanned for every value.
    """
    pattern = re.compile(_whole_value_pattern(value), flags=re.IGNORECASE)
    run = _first_ascii_run(value)
    if run is not None:
        for start in run_starts.get(run, []):
            match = pattern.match(text, start)
            if match:
                yield match
        return
    position = 0
    while match := pattern.search(text, position):
        yield match
        position = match.start() + 1


def _whole_value_pattern(value: str) -> str:
    """Match ``value`` with any whitespace between its words, never inside a longer token.

    Besides word characters, a ".", "+", "-" or "@" joined to a word on either side
    counts as part of the token, so a detected ``a@b.com`` does not match inside
    ``a@b.com.au`` or ``ops+a@b.com``, and a detected ``example.com`` does not match
    inside ``user@example.com`` or ``my-example.com``. Sentence punctuation that is not
    followed by a word, such as a final "." or ",", still ends a match.
    """
    value = value.strip()
    body = r"\s+".join(re.escape(word) for word in value.split())
    prefix = r"(?<!\w)(?<!\w[.+\-@])" if re.match(r"\w", value) else ""
    suffix = r"(?!\w)(?![.+\-@]\w)" if re.search(r"\w\Z", value) else ""
    return prefix + body + suffix


def _label_counts_from_placeholders(placeholder_map: Mapping[str, str]) -> dict[str, int]:
    label_counts: dict[str, int] = {}
    for placeholder in placeholder_map:
        base = placeholder.strip("[]").rsplit("_", 1)[0].lower().replace("_", " ")
        label_counts[base] = label_counts.get(base, 0) + 1
    return label_counts
