"""Bounded typed decision inputs and canonical probability outputs."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sie_server.adapters.errors import InputTooLongError
from sie_server.types.inputs import InvalidInputError

MAX_OPTIONS = 255
MAX_QUESTIONS = 32
MAX_TOTAL_OPTIONS = 1024
MAX_QUESTION_CHARS = 65_536


def describe(value: Any, limit: int, *, indent: int | None = None) -> str:
    """Render the reference's JSON representation, rejecting oversized/invalid input."""
    if isinstance(value, str):
        if len(value) > limit:
            raise InputTooLongError(
                f"A text of {len(value)} characters is over the limit of {limit} characters. No input was truncated"
            )
        return value
    if not isinstance(value, (dict, list)):
        raise InvalidInputError("Decision content must be text, a JSON object or a JSON list")
    pieces: list[str] = []
    length = 0
    try:
        for piece in json.JSONEncoder(ensure_ascii=False, allow_nan=False, indent=indent).iterencode(value):
            length += len(piece)
            if length > limit:
                raise InputTooLongError(f"A JSON value is over the limit of {limit} characters. No input was truncated")
            pieces.append(piece)
    except InputTooLongError:
        raise
    except (TypeError, ValueError, RecursionError) as exc:
        raise InvalidInputError("Decision content must be finite, acyclic JSON") from exc
    return "".join(pieces)


def neutralize(text: str, escapes: Sequence[str]) -> str:
    """Render literal special tokens without creating marker or template token IDs."""
    for token in escapes:
        text = text.replace(token, token.replace("<", "\uff1c").replace(">", "\uff1e"))
    return text


def spelled_across(pieces: Sequence[str], tokens: Sequence[str]) -> str | None:
    """A special token that a prompt could spell across the edge of a value filled in between two of ``pieces``.

    ``neutralize`` reads each value on its own, so it cannot see a token that a value and the template, or two values
    around a short piece, spell together.
    """
    for token in tokens:
        starts = tuple(token[:n] for n in range(1, len(token)))
        ends = tuple(token[n:] for n in range(1, len(token)))
        if (
            any(piece.endswith(starts) for piece in pieces[:-1])
            or any(piece.startswith(ends) for piece in pieces[1:])
            or any(piece in token[1:-1] for piece in pieces[1:-1])
        ):
            return token
    return None


def content_text(tokenizer: Any, text: str) -> str:
    escapes: list[str] = [str(token) for token in tokenizer.all_special_tokens]
    escapes.sort(key=len, reverse=True)
    return neutralize(text, escapes)


@dataclass(frozen=True)
class Question:
    """One validated decision and its ordered answer vocabulary."""

    id: str
    kind: str
    instructions: str
    keys: tuple[str, ...]
    descriptions: tuple[str, ...]
    legend: tuple[Any, ...]
    source: dict[str, Any]


def _question(qid: str, definition: Any) -> Question:
    if not isinstance(qid, str) or not qid or not isinstance(definition, Mapping):
        raise InvalidInputError("Decision questions need nonempty string IDs and object definitions")
    if set(definition) - {"type", "instructions", "criteria"}:
        raise InvalidInputError("Decision questions accept only type, instructions and criteria")
    supplied_instruction = definition.get("instructions")
    if supplied_instruction is not None and not isinstance(supplied_instruction, (str, dict, list)):
        raise InvalidInputError("Question instructions must be text, a JSON object or a JSON list")
    instructions = describe(supplied_instruction or "Choose the best matching option.", MAX_QUESTION_CHARS)
    kind, criteria = definition.get("type"), definition.get("criteria")
    legend: tuple[Any, ...] = ()
    if kind == "choice":
        if not isinstance(criteria, Mapping) or not 1 <= len(criteria) <= MAX_OPTIONS:
            raise InvalidInputError("Choice questions require 1 to 255 options")
        if any(not isinstance(key, str) or not key for key in criteria):
            raise InvalidInputError("Choice keys must be nonempty strings")
        keys = tuple(criteria)
        descriptions = tuple(
            key if value is None else f"{key}: {describe(value, MAX_QUESTION_CHARS)}" for key, value in criteria.items()
        )
    elif kind == "score":
        if not isinstance(criteria, list) or not 2 <= len(criteria) <= MAX_OPTIONS:
            raise InvalidInputError("Score questions require 2 to 255 ordered levels")
        keys = tuple(str(i) for i in range(len(criteria)))
        descriptions = tuple(describe(value, MAX_QUESTION_CHARS) for value in criteria)
        legend = tuple(criteria)
    elif kind == "noul":
        if criteria is not None and (not isinstance(criteria, Mapping) or set(criteria) - {"false", "true"}):
            raise InvalidInputError("Noul criteria accept only false and true descriptions")
        criteria = criteria or {}
        if any(value is not None and not isinstance(value, (str, dict, list)) for value in criteria.values()):
            raise InvalidInputError("Noul descriptions must be text, a JSON object or a JSON list")
        keys = ("false", "true")
        descriptions = (
            describe(criteria.get("false") or "No / false", MAX_QUESTION_CHARS),
            describe(criteria.get("true") or "Yes / true", MAX_QUESTION_CHARS),
        )
    else:
        raise InvalidInputError("Decision type must be choice, noul or score")
    return Question(qid, kind, instructions, keys, descriptions, legend, dict(definition))


def parse_questions(schema: Mapping[str, Any] | None) -> tuple[Question, ...]:
    """Validate all questions before tokenization, including aggregate budgets."""
    if not isinstance(schema, Mapping) or not 1 <= len(schema) <= MAX_QUESTIONS:
        raise InvalidInputError("Decisions require 1 to 32 typed questions in output_schema")
    questions: list[Question] = []
    total_options = total_chars = 0
    for qid, definition in schema.items():
        question = _question(qid, definition)
        total_options += len(question.keys)
        total_chars += len(qid) + len(question.instructions) + sum(map(len, question.descriptions))
        if total_options > MAX_TOTAL_OPTIONS or total_chars > MAX_QUESTION_CHARS:
            raise InvalidInputError("Decision questions exceed the 1024-option or 65536-character request budget")
        questions.append(question)
    return tuple(questions)


def entropy_confidence(probabilities: Sequence[float]) -> float:
    if len(probabilities) == 1:
        return 1.0
    entropy = -math.fsum(value * math.log(value) for value in probabilities if value > 0)
    return min(1.0, max(0.0, 1.0 - entropy / math.log(len(probabilities))))


def answer(question: Question, probabilities: Sequence[float]) -> dict[str, Any]:
    """Decode a calibrated distribution using the reference's confidence formulas."""
    values = [float(value) for value in probabilities]
    if len(values) != len(question.keys) or any(not math.isfinite(p) or p < 0 for p in values):
        raise ValueError("Decision model returned an invalid probability distribution")
    total = sum(values)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Decision model returned no finite probability mass")
    values = [value / total for value in values]
    if question.kind == "noul":
        probability = values[1]
        return {
            "type": "noul",
            "noul": probability,
            "answer": probability > 0.5,
            "confidence": max(probability, 1 - probability),
        }
    best = max(range(len(values)), key=lambda index: values[index])
    distribution = dict(zip(question.keys, values, strict=True))
    if question.kind == "choice":
        floor = 1 / len(values)
        confidence = 1.0 if len(values) == 1 else (values[best] - floor) / (1 - floor)
        return {
            "type": "choice",
            "probabilities": distribution,
            "choice": question.keys[best],
            "confidence": max(0.0, min(1.0, confidence)),
        }
    spread = sum(probability * abs(i - best) for i, probability in enumerate(values))
    midpoint = (len(values) - 1) / 2
    baseline = sum(abs(i - midpoint) for i in range(len(values))) / len(values)
    return {
        "type": "score",
        "probabilities": distribution,
        "legend": dict(zip(question.keys, question.legend, strict=True)),
        "score": sum(i * probability for i, probability in enumerate(values)),
        "confidence": max(0.0, 1.0 - spread / baseline),
    }
