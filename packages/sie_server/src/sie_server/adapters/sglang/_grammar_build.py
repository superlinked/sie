"""Recognise SGLang giving up on an Outlines grammar build, and say what the caller can change.

The engine's own text holds the whole schema and does not name a cause, so the
caller only ever sees the fixed texts built here. A build that passed SGLang's
time limit goes on and is kept (see ``_compat/sie_outlines_masks``): the same
request can succeed a little later, so it is a retryable capacity refusal. A
build past the hook's own limit is a request error, because a retry fails again.
"""

from __future__ import annotations

from typing import Any

from sie_server.adapters._generation_base import (
    GenerationCapacityError,
    GenerationError,
    GenerationInvalidRequestError,
)
from sie_server.adapters.sglang._compat.sie_outlines_masks import BUILD_TIMED_OUT, BUILD_TOO_LONG
from sie_server.types.grammar import GrammarSpec

_TOO_LONG = {f"Failed to compile {kind} grammar: {BUILD_TOO_LONG}" for kind in ("json", "regex")}
# The retry waits for the running build, so it can come soon.
_RETRY_AFTER_S = 5
_MAX_VISITED_NODES = 10_000
_MAX_NAMED_FIELD_CHARS = 200


def _limit(node: dict[str, Any], keyword: str) -> int | None:
    value = node.get(keyword)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def longest_text_field(schema: object) -> tuple[str, bool] | None:
    """Return the field whose limits allow the most characters, and whether a ``maxItems`` repeats it.

    The name is a path such as ``items[].name``. ``None`` means no text field has a ``maxLength``.
    """
    longest: tuple[str, bool] | None = None
    most = 0
    stack: list[tuple[Any, str, int, frozenset[str]]] = [(schema, "", 1, frozenset())]
    for _ in range(_MAX_VISITED_NODES):
        if not stack:
            break
        node, path, copies, followed = stack.pop()
        if not isinstance(node, dict):
            continue
        length = _limit(node, "maxLength")
        if length is not None and length * copies > most:
            most = length * copies
            longest = path, copies > 1
        properties = node.get("properties")
        if isinstance(properties, dict):
            stack.extend(
                (child, f"{path}.{name}" if path else str(name), copies, followed) for name, child in properties.items()
            )
        stack.append((node.get("items"), f"{path}[]", copies * (_limit(node, "maxItems") or 1), followed))
        for keyword in ("anyOf", "oneOf", "allOf", "prefixItems"):
            branches = node.get(keyword)
            if isinstance(branches, list):
                stack.extend((branch, path, copies, followed) for branch in branches)
        reference = node.get("$ref")
        if isinstance(reference, str) and reference.startswith("#/") and reference not in followed:
            target: Any = schema
            for part in reference[2:].split("/"):
                target = target.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(target, dict) else None
            stack.append((target, path, copies, followed | {reference}))
    return longest


def _advice(grammar: GrammarSpec) -> str:
    if grammar.kind != "json_schema":
        return "use a simpler pattern"
    longest = longest_text_field(grammar.value)
    if longest is None:
        return "use fewer fields"
    field, repeated = longest
    if not field or len(field) > _MAX_NAMED_FIELD_CHARS:
        return "lower or remove 'maxLength' of the longest text field"
    if repeated:
        return f"lower 'maxLength' of '{field}' or 'maxItems' of its list"
    return f"lower or remove 'maxLength' of '{field}'"


def grammar_build_error(
    message: object, *, grammar: GrammarSpec | None, grammar_backend: str | None
) -> GenerationError | None:
    """The refusal to raise when ``message`` reports a slow grammar build, else ``None``."""
    if grammar is None or grammar_backend != "outlines" or not isinstance(message, str):
        return None
    subject = "JSON schema" if grammar.kind == "json_schema" else f"{grammar.kind} grammar"
    if message in _TOO_LONG:
        return GenerationInvalidRequestError("grammar", f"The {subject} takes too long to compile: {_advice(grammar)}.")
    if message.startswith(BUILD_TIMED_OUT):
        return GenerationCapacityError(
            f"The {subject} is still compiling. Send the same request again. To compile it faster, {_advice(grammar)}.",
            retry_after_s=_RETRY_AFTER_S,
        )
    return None
