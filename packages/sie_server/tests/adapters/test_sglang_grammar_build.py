"""A grammar build SGLang gave up on reaches the caller with its cause and the field to shorten."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from sie_server.adapters._generation_base import (
    GenerationCapacityError,
    GenerationError,
    GenerationInvalidRequestError,
)
from sie_server.adapters.sglang._grammar_build import grammar_build_error, longest_text_field
from sie_server.adapters.sglang.generation import _raise_for_sglang_event_error, _raise_for_sglang_http_error
from sie_server.types.grammar import GrammarSpec


def _text(length: int) -> dict[str, Any]:
    return {"type": "string", "maxLength": length}


def _object(**properties: Any) -> dict[str, Any]:
    return {"type": "object", "properties": properties}


_SCHEMA = _object(title=_text(60), summary=_text(200))
_GRAMMAR = GrammarSpec(kind="json_schema", value=_SCHEMA)
_TIMED_OUT = f"Grammar preprocessing timed out: req.grammar_key=('json', '{json.dumps(_SCHEMA)}')"
_TOO_LONG = "Failed to compile json grammar: the grammar build takes too long"


@pytest.mark.parametrize(
    ("schema", "field"),
    [
        (_SCHEMA, ("summary", False)),
        (
            _object(id=_text(100), items={"type": "array", "maxItems": 4, "items": _object(name=_text(80))}),
            ("items[].name", True),
        ),
        (_object(rows={"type": "array", "items": _object(name=_text(80))}), ("rows[].name", False)),
        (_object(a={"anyOf": [_text(5), {"type": "null"}]}, b=_text(4)), ("a", False)),
        ({"$defs": {"Note": _object(text=_text(9))}, **_object(note={"$ref": "#/$defs/Note"})}, ("note.text", False)),
        (
            {"$defs": {"Node": _object(name=_text(9), next={"$ref": "#/$defs/Node"})}, "$ref": "#/$defs/Node"},
            ("name", False),
        ),
        (_object(a={"type": "string"}, b={"type": "string", "maxLength": True}), None),
        (_object(a={"$ref": "#/$defs/Missing"}), None),
        (True, None),
    ],
    ids=[
        "longest",
        "repeated",
        "unbounded list",
        "union",
        "reference",
        "recursion",
        "no limit",
        "dangling",
        "not an object",
    ],
)
def test_the_field_that_allows_the_most_text_is_named(schema: Any, field: tuple[str, bool] | None) -> None:
    assert longest_text_field(schema) == field


def test_a_running_build_is_retryable_and_a_too_long_one_is_not() -> None:
    running = grammar_build_error(_TIMED_OUT, grammar=_GRAMMAR, grammar_backend="outlines")
    assert isinstance(running, GenerationCapacityError)
    assert running.code == "RESOURCE_EXHAUSTED"
    assert running.retry_after_s == 5
    assert str(running) == (
        "The JSON schema is still compiling. Send the same request again. "
        "To compile it faster, lower or remove 'maxLength' of 'summary'."
    )

    too_long = grammar_build_error(_TOO_LONG, grammar=_GRAMMAR, grammar_backend="outlines")
    assert isinstance(too_long, GenerationInvalidRequestError)
    assert too_long.param == "grammar"
    assert str(too_long) == "The JSON schema takes too long to compile: lower or remove 'maxLength' of 'summary'."


@pytest.mark.parametrize(
    ("grammar", "advice"),
    [
        (GrammarSpec(kind="json_schema", value=_object(a={"type": "string"})), "use fewer fields."),
        (GrammarSpec(kind="json_schema", value=_text(500)), "lower or remove 'maxLength' of the longest text field."),
        (
            GrammarSpec(kind="json_schema", value={"type": "array", "maxItems": 9, "items": _object(name=_text(80))}),
            "lower 'maxLength' of '[].name' or 'maxItems' of its list.",
        ),
        (GrammarSpec(kind="regex", value="a{1,900}"), "use a simpler pattern."),
    ],
)
def test_the_advice_fits_the_grammar(grammar: GrammarSpec, advice: str) -> None:
    kind = "json" if grammar.kind == "json_schema" else grammar.kind
    error = grammar_build_error(
        f"Failed to compile {kind} grammar: the grammar build takes too long",
        grammar=grammar,
        grammar_backend="outlines",
    )
    assert str(error).endswith(advice)


@pytest.mark.parametrize(
    ("message", "grammar", "backend"),
    [
        (_TIMED_OUT, None, "outlines"),
        (_TIMED_OUT, _GRAMMAR, "xgrammar"),
        (f"{_TOO_LONG} secret", _GRAMMAR, "outlines"),
        ([_TIMED_OUT], _GRAMMAR, "outlines"),
        ("Failed to compile json grammar: secret", _GRAMMAR, "outlines"),
    ],
)
def test_other_engine_messages_are_not_recognised(message: object, grammar: GrammarSpec | None, backend: str) -> None:
    assert grammar_build_error(message, grammar=grammar, grammar_backend=backend) is None


@pytest.mark.parametrize(("message", "retryable"), [(_TIMED_OUT, True), (_TOO_LONG, False)])
@pytest.mark.parametrize("form", ["abort", "in-band"])
def test_a_generate_event_carries_the_refusal(message: str, retryable: bool, form: str) -> None:
    finish = {"type": "abort", "status_code": 400, "message": message}
    event = {"meta_info": {"finish_reason": finish}} if form == "abort" else {"error": {"message": message}}
    with pytest.raises(GenerationError) as error:
        _raise_for_sglang_event_error(event, grammar=_GRAMMAR, grammar_backend="outlines")
    assert isinstance(error.value, GenerationCapacityError) is retryable
    assert "'summary'" in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message", [_TIMED_OUT, f"{_TIMED_OUT}{'x' * 20_000}"], ids=["short", "schema longer than the body limit"]
)
async def test_a_generate_error_body_carries_the_refusal(message: str) -> None:
    body = json.dumps({"error": {"message": message}}, separators=(",", ":")).encode()
    response = httpx.Response(400, content=body, request=httpx.Request("POST", "http://localhost/generate"))
    with pytest.raises(GenerationCapacityError, match="'summary'"):
        await _raise_for_sglang_http_error(response, grammar=_GRAMMAR, grammar_backend="outlines")
