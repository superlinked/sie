"""OpenAI-compatible text decisions over SIE's typed decision models."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Annotated, Any, Literal, cast

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from sie_server.api import systemone
from sie_server.api.helpers import openai_error_response, read_bounded_request_body
from sie_server.api.routing import check_remote_header, error_code, fallback_refusal, remote_routing
from sie_server.types.inputs import Item, item_size_error
from sie_server.types.lora import LORA_SELECTION_FIELDS, InvalidLoraSelectionError, split_lora_selection
from sie_server.types.responses import ErrorCode

router = APIRouter(prefix="/v1", tags=["openai-compat"], dependencies=[Depends(remote_routing)])

MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_QUESTIONS = 200
MAX_CHOICES = 255
MAX_MESSAGES = 4096
MAX_FIELD_CHARS = 1_048_576
MAX_SAFETY_IDENTIFIER_CHARS = 128
# The default queue size (max_concurrent_requests), which admits one batch whole.
MAX_INPUTS = 512
# Answers one fixed-question request may ask for (inputs times questions); this keeps the
# reply well inside the 16 MiB native reply the gateway reads.
MAX_ANSWERS = 16_384
MAX_SEGMENT_CHARS = 128
# Label-name bytes the answers of one request may repeat (inputs times the JSON-encoded bytes of
# the question names, as the response writes them); a model's labels are not bounded in length.
MAX_ANSWER_NAME_BYTES = 4 * 1024 * 1024
# Item error codes that mean the input itself could not be read; any other is a worker failure.
INPUT_ERROR_CODES = frozenset({ErrorCode.INPUT_TOO_LONG.value, ErrorCode.INVALID_INPUT.value})
# Worker failures a caller should retry, answered 503 as the gateway's worker-error table does.
# Answers from two checkpoint versions in one request: a rollout in progress, retried later.
VERSION_CONFLICT = "MODEL_VERSION_CONFLICT"
# The code a worker error without one is reported under: a server fault, not a refusal.
MALFORMED_ERROR_CODE = "inference_error"
ITEM_FAILED_MESSAGE = "the model failed to answer an input"
# The public text of MODEL_LOAD_FAILED, as the gateway answers it: a worker's own text can name internal paths.
MODEL_LOAD_FAILED_MESSAGE = "The requested model failed to load."
RETRYABLE_ITEM_CODES = systemone.RETRYABLE_WORKER_CODES | {VERSION_CONFLICT}
PROBABILITY_TOLERANCE = 1e-4
# The status of any other worker failure, as the gateway's worker error table maps it; else 500.
TERMINAL_ITEM_STATUS = {
    "invalid_request": 400,
    "unsupported_field": 400,
    "context_exceeded": 400,
    "PAYLOAD_TOO_LARGE": 413,
    "cancelled": 408,
    "rate_limit_exceeded": 429,
    "COLD_START_RATE_LIMITED": 429,
    "MODEL_LOAD_FAILED": 502,
}


# Retry-After seconds for a retryable worker failure, as the gateway's worker error table sets them.
RETRY_AFTER_SECONDS = {"RESOURCE_EXHAUSTED": 5, "MODEL_LOADING": 5, "LORA_LOADING": 5, "QUEUE_FULL": 5}


def failure_headers(code: str) -> dict[str, str] | None:
    """The retry headers of a request failed by a worker failure with ``code``, or ``None`` for a final one."""
    if code not in RETRYABLE_ITEM_CODES and code != "rate_limit_exceeded":
        return None
    seconds = RETRY_AFTER_SECONDS.get(code, 1)
    return {"Retry-After": str(seconds), "retry-after-ms": str(seconds * 1000), "X-SIE-Error-Code": code}


# Labels an unknown-name error lists; a model's labels are not bounded in number or length.
_LISTED_LABELS = 8


def _input_code(code: Any) -> bool:
    """Whether ``code`` names an input the model could not read."""
    return isinstance(code, str) and code in INPUT_ERROR_CODES


def _worker_code(code: Any) -> str:
    """A worker failure's code, or the server-fault code when it sent none a client can read."""
    return code if isinstance(code, str) and code else MALFORMED_ERROR_CODE


def failure_status(code: str) -> int:
    """The HTTP status of a request failed by a worker failure with ``code``."""
    return 503 if code in RETRYABLE_ITEM_CODES else TERMINAL_ITEM_STATUS.get(code, 500)


def _part_schema(kind: str, field: str) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["type", field],
        "properties": {"type": {"const": kind}, field: {"type": "string"}},
    }


def _message_schema(roles: list[str], part: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["role", "content"],
        "properties": {
            "type": {"const": "message"},
            "role": {"enum": roles},
            "phase": {"enum": ["commentary", "final_answer", None]},
            "content": {"anyOf": [{"type": "string"}, {"type": "array", "minItems": 1, "items": part}]},
        },
    }


# A text message of ``input``, as ``_input`` accepts it; the gateway publishes the same shape.
MESSAGE_SCHEMA: dict[str, Any] = {
    "oneOf": [
        _message_schema(["user", "developer", "system"], _part_schema("input_text", "text")),
        _message_schema(
            ["assistant"],
            {"oneOf": [_part_schema("output_text", "text"), _part_schema("refusal", "refusal")]},
        ),
    ]
}


# A segment belongs to a fixed-question model, which reads text only; a message list belongs to
# a model that reads explicit questions. The gateway publishes the same rules.
DECISION_REQUEST_RULES: list[dict[str, Any]] = [
    {"if": {"required": ["segment"]}, "then": {"properties": {"input": {"type": "string"}}}},
    {
        "if": {"required": ["input"], "properties": {"input": {"type": "array"}}},
        "then": {"required": ["questions"]},
    },
    # inputs and segment belong to fixed-question models, which answer named predicates.
    {
        "if": {"anyOf": [{"required": ["inputs"]}, {"required": ["segment"]}]},
        "then": {
            "properties": {
                "questions": {
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["type", "name"],
                        "properties": {
                            "type": {"const": "predicate"},
                            "name": {"type": "string", "maxLength": MAX_FIELD_CHARS},
                            "instructions": {"type": "string", "maxLength": MAX_FIELD_CHARS},
                        },
                    }
                }
            }
        },
    },
]


def _request_schema(schema: dict[str, Any]) -> None:
    """Publish the optional request fields as non-null, with exactly one of ``input`` and ``inputs``."""
    for name in ("input", "inputs", "segment", "questions"):
        field = schema["properties"][name]
        options = [option for option in field.pop("anyOf") if option.get("type") != "null"]
        field.pop("default", None)
        field.update(options[0] if len(options) == 1 else {"anyOf": options})
    for option in schema["properties"]["input"]["anyOf"]:
        if option.get("type") == "array":
            option.update(minItems=1, maxItems=MAX_MESSAGES, items=MESSAGE_SCHEMA)
    schema["allOf"] = DECISION_REQUEST_RULES
    schema["oneOf"] = [
        {"required": ["input"], "not": {"required": ["inputs"]}},
        {"required": ["inputs"], "not": {"anyOf": [{"required": ["input"]}, {"required": ["segment"]}]}},
    ]


def _input_schema(schema: dict[str, Any]) -> None:
    field = schema["properties"]["segment"]
    field.update(next(option for option in field.pop("anyOf") if option.get("type") != "null"))
    field.pop("default", None)


class DecisionInput(BaseModel):
    """One entry of a fixed-question request's ``inputs``."""

    model_config = ConfigDict(extra="forbid", json_schema_extra=_input_schema)

    input: str = Field(description="The text to score.")
    segment: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_SEGMENT_CHARS,
        description="The kind of content of input, one of the model's segments.",
    )


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra=_request_schema)

    model: str = Field(description="SIE decision model id, for example fastino/GLiNER2.5-Decide.")
    input: str | list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            "Text or text-only messages, in conversation order; a fixed-question model reads text only. "
            "Exactly one of input and inputs."
        ),
    )
    inputs: list[DecisionInput] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_INPUTS,
        description=(
            "Fixed-question models only: inputs scored in one request, each "
            '{"input": <text>, "segment"?: <kind of content>}, not with segment; the response has one '
            "entry per input in results. Inputs times questions is at most 16384; omitted questions count "
            "every label of the model, before any segment applies, and inputs times the JSON-encoded bytes of those "
            "question names is at most 4 MiB. On a standalone sie-server the inputs sent to the model count "
            "toward its queue: a queue that holds fewer refuses the batch with 400 naming its limit, and inputs "
            "answered INPUT_TOO_LONG before dispatch do not count. Through the gateway each input is queued as "
            "its own work item."
        ),
    )
    segment: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_SEGMENT_CHARS,
        description=(
            "Fixed-question models only: the kind of content of input, one of the model's segments. Required "
            "by a model that defines segments; a question whose label does not apply is answered not_applicable."
        ),
    )
    questions: list[dict[str, Any]] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_QUESTIONS,
        description=(
            "Predicate, choice, or score questions, in answer order. A model whose questions are fixed by its "
            "weights reads each question's name, which must be one of its labels, and does not read "
            "instructions, which are then optional; for such a model questions may be omitted, meaning every "
            "question that applies (a label outside an input's segment is then left out of its answers rather "
            "than answered not_applicable), and inputs times questions is at most 16384."
        ),
    )
    safety_identifier: str | None = Field(default=None, max_length=128)
    lora_adapter: str | None = Field(
        default=None,
        description="SIE extension: declared LoRA name or source; null selects base, omission keeps the profile default.",
    )
    lora: str | None = Field(
        default=None, description="Compatibility alias for lora_adapter; supplied aliases must agree."
    )
    lora_id: str | None = Field(
        default=None, description="Compatibility alias restricted to a declared source id; supplied aliases must agree."
    )


def _inlined(schema: dict[str, Any]) -> dict[str, Any]:
    """The schema with its local ``$defs`` inlined, as an OpenAPI ``requestBody`` cannot resolve them."""
    definitions = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            reference = node.get("$ref", "")
            if reference.startswith("#/$defs/"):
                return resolve(definitions[reference.removeprefix("#/$defs/")])
            return {key: resolve(value) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(value) for value in node]
        return node

    return resolve(schema)


class DecisionUsage(BaseModel):
    input_tokens: int
    input_tokens_details: dict[str, int]
    output_tokens: int = 0
    output_tokens_details: dict[str, int]
    total_tokens: int


_VERSION_DESCRIPTION = "Models with a versioned scoring config: the weights' version id."


def _optional_version(schema: dict[str, Any]) -> None:
    """Publish ``version`` as an optional string: omitted rather than null when unknown."""
    field = schema["properties"]["version"]
    field.update(next(option for option in field.pop("anyOf") if option.get("type") != "null"))
    field.pop("default", None)


# Closed answer shapes (#1143), as built by ``response_from_systemone`` on the
# general path and by the fixed-question conversion below: the ``type``
# discriminator selects the shape, and no other fields are carried. ``name``
# echoes the question's name and is null for unnamed questions.
class PredicateAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["predicate"]
    name: str | None
    probability: float


class ChoiceProbability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: bool | str
    probability: float


class ChoiceAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"]
    name: str | None
    choice: bool | str
    probabilities: list[ChoiceProbability]
    confidence: float


class ScoreProbability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: int
    label: str
    probability: float


class ScoreAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["score"]
    name: str | None
    score: float
    probabilities: list[ScoreProbability]
    confidence: float


class RefusalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["refusal"]
    name: str | None


class NotApplicableAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["not_applicable"]
    name: str | None


DecisionAnswer = Annotated[
    PredicateAnswer | ChoiceAnswer | ScoreAnswer | RefusalAnswer | NotApplicableAnswer,
    Field(discriminator="type"),
]


class DecisionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra=_optional_version)

    model: str
    version: str | None = Field(default=None, description=_VERSION_DESCRIPTION)
    answers: list[DecisionAnswer] = Field(
        description=(
            "One answer per question, in question order. For a fixed-question model a requested label outside the "
            "input's segment is answered not_applicable; with questions omitted it is left out, so answers can be "
            "empty."
        )
    )
    usage: DecisionUsage


class DecisionInputAnswers(BaseModel):
    """The answers to one of ``inputs``, in question order."""

    model_config = ConfigDict(extra="forbid")

    answers: list[DecisionAnswer]


class DecisionInputError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str
    code: str


class DecisionInputRefusal(BaseModel):
    """One of ``inputs`` that the model could not read."""

    model_config = ConfigDict(extra="forbid")

    error: DecisionInputError


class DecisionErrorDetail(BaseModel):
    # Some refusals add their own fields, such as a machine-profile mismatch's profiles.
    model_config = ConfigDict(extra="allow")

    message: str
    type: str
    param: str | None
    code: str | None


class DecisionError(BaseModel):
    """The OpenAI error envelope of every refused or failed decision request."""

    model_config = ConfigDict(extra="forbid")

    error: DecisionErrorDetail


class DecisionBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra=_optional_version)

    model: str
    version: str | None = Field(default=None, description=_VERSION_DESCRIPTION)
    results: list[DecisionInputAnswers | DecisionInputRefusal] = Field(
        min_length=1,
        max_length=MAX_INPUTS,
        description='One entry per input in request order: {"answers": [...]} or {"error": {"message", "code"}}.',
    )
    usage: DecisionUsage


def invalid(message: str, param: str | None = None, *, code: str = "invalid_request") -> HTTPException:
    return HTTPException(400, {"message": message, "type": "invalid_request_error", "param": param, "code": code})


def _text(value: Any, param: str) -> str:
    if not isinstance(value, str):
        raise invalid("must be a string", param)
    if len(value) > MAX_FIELD_CHARS:
        raise invalid(f"must contain at most {MAX_FIELD_CHARS} characters", param)
    return value


def _fields(value: dict[str, Any], allowed: set[str], param: str) -> None:
    for key in value:
        if key not in allowed:
            # A key that is not valid Unicode is reported escaped, so the error itself encodes.
            name = key.encode("utf-8", "backslashreplace").decode("utf-8") if isinstance(key, str) else str(key)
            raise invalid("unsupported field", f"{param}.{name}" if param else name, code="unsupported_field")


def _common(body: dict[str, Any]) -> str:
    try:
        split_lora_selection(body)
    except InvalidLoraSelectionError as exc:
        raise invalid(str(exc), exc.field) from exc
    model = _text(body.get("model"), "model")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", model) is None or ".." in model:
        raise invalid("invalid model id", "model")
    if body.get("safety_identifier") is not None:
        identifier = _text(body["safety_identifier"], "safety_identifier")
        if len(identifier) > MAX_SAFETY_IDENTIFIER_CHARS:
            raise invalid("must contain at most 128 characters", "safety_identifier")
    return model


def _input(value: Any, param: str = "input") -> str | list[dict[str, Any]]:
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_MESSAGES:
        raise invalid(f"must be text or 1 to {MAX_MESSAGES} text messages", param)
    base = param
    for index, message in enumerate(value):
        param = f"{base}[{index}]"
        if not isinstance(message, dict):
            raise invalid("must be a message object", param)
        message = cast("dict[str, Any]", message)
        _fields(message, {"type", "role", "content", "phase"}, param)
        if message.get("type", "message") != "message":
            raise invalid("SIE decision models support text messages, not tool calls or media", f"{param}.type")
        role = message.get("role")
        if role not in ("user", "developer", "system", "assistant"):
            raise invalid("unsupported message role", f"{param}.role")
        if message.get("phase") not in (None, "commentary", "final_answer"):
            raise invalid("unsupported message phase", f"{param}.phase")
        content = message.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list) or not content:
            raise invalid("must be text or a non-empty list of text parts", f"{param}.content")
        for part_index, part in enumerate(content):
            part_param = f"{param}.content[{part_index}]"
            if not isinstance(part, dict):
                raise invalid("must be a text part", part_param)
            part = cast("dict[str, Any]", part)
            kind = part.get("type")
            allowed = ("output_text", "refusal") if role == "assistant" else ("input_text",)
            if kind not in allowed:
                raise invalid("SIE decision models read text only; unsupported content part", f"{part_param}.type")
            field = "refusal" if kind == "refusal" else "text"
            _fields(part, {"type", field}, part_param)
            if not isinstance(part.get(field), str):
                raise invalid("must be a string", f"{part_param}.{field}")
    return cast("list[dict[str, Any]]", value)


def _description(value: str | bool, description: str | None, *, typed: bool = False) -> str:
    label = json.dumps(value, ensure_ascii=False) if typed else str(value)
    return f"{label}: {description}" if description else label


def normalize_request(body: Any) -> tuple[systemone.SystemOneRequest, list[dict[str, Any]]]:
    """Validate the public contract and preserve ordered, typed option identities.

    Raises:
        HTTPException: An unsupported or invalid request field.
    """
    if not isinstance(body, dict):
        raise invalid("request body must be a JSON object")
    _fields(body, {"model", "input", "questions", "safety_identifier", *LORA_SELECTION_FIELDS}, "")
    model = _common(body)
    state = _input(body.get("input"))
    questions = body.get("questions")
    if not isinstance(questions, list) or not 1 <= len(questions) <= MAX_QUESTIONS:
        raise invalid(f"must contain 1 to {MAX_QUESTIONS} questions", "questions")
    native: dict[str, Any] = {}
    for index, question in enumerate(questions):
        param = f"questions[{index}]"
        if not isinstance(question, dict):
            raise invalid("must be a question object", param)
        question = cast("dict[str, Any]", question)
        kind = question.get("type")
        if kind not in ("predicate", "choice", "score"):
            raise invalid("must be predicate, choice, or score", f"{param}.type")
        extra = {"choices"} if kind == "choice" else ({"levels"} if kind == "score" else set())
        _fields(question, {"type", "name", "instructions"} | extra, param)
        instructions = _text(question.get("instructions"), f"{param}.instructions")
        if "name" in question:
            _text(question["name"], f"{param}.name")
        normalized: dict[str, Any] = {"type": "noul" if kind == "predicate" else kind, "instructions": instructions}
        if kind in ("choice", "score"):
            field = "choices" if kind == "choice" else "levels"
            options = question.get(field)
            minimum, maximum = (2, MAX_CHOICES) if kind == "choice" else (1, systemone.MAX_SCORE_LEVELS)
            if not isinstance(options, list) or not minimum <= len(options) <= maximum:
                raise invalid(f"must contain {minimum} to {maximum} entries", f"{param}.{field}")
            descriptions: list[str] = []
            seen: set[tuple[type, str | bool]] = set()
            for option_index, option in enumerate(options):
                option_param = f"{param}.{field}[{option_index}]"
                if not isinstance(option, dict):
                    raise invalid("must be an object", option_param)
                option = cast("dict[str, Any]", option)
                value_field = "value" if kind == "choice" else "label"
                _fields(option, {value_field, "description"}, option_param)
                value = option.get(value_field)
                if kind == "choice" and type(value) not in (str, bool):
                    raise invalid("must be a string or boolean", f"{option_param}.value")
                if kind == "score" or isinstance(value, str):
                    _text(value, f"{option_param}.{value_field}")
                value = cast("str | bool", value)
                if kind == "choice":
                    identity = (type(value), value)
                    if identity in seen:
                        raise invalid("choice values must be unique", f"{option_param}.value")
                    seen.add(identity)
                description = (
                    _text(option["description"], f"{option_param}.description") if "description" in option else None
                )
                descriptions.append(_description(value, description, typed=kind == "choice"))
            normalized["criteria"] = (
                {f"option_{i}": description for i, description in enumerate(descriptions)}
                if kind == "choice"
                else descriptions
            )
        native[f"question_{index}"] = normalized
    return systemone.SystemOneRequest(
        model=model,
        state=state,
        questions=native,
        **{key: body[key] for key in LORA_SELECTION_FIELDS if key in body},
    ), questions


def _probability(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid decision probability")
    return float(value)


def response_from_systemone(body: dict[str, Any], questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Render answers without losing question order or boolean choice values.

    Raises:
        ValueError: The model returned an invalid answer distribution.
        KeyError: A required answer field is absent.
        TypeError: The model returned an invalid answer shape.
    """
    answers = []
    versions = set()
    for index, question in enumerate(questions):
        answer = body["answers"][f"question_{index}"]
        versions.add(answer.get("version"))
        kind = question["type"]
        output: dict[str, Any] = {"type": kind, "name": question.get("name")}
        if answer.get("type") == "refusal":
            output["type"] = "refusal"
        elif kind == "predicate":
            if answer.get("type") != "noul":
                raise ValueError("unexpected predicate answer type")
            output["probability"] = _probability(answer["noul"])
        else:
            if answer.get("type") != kind:
                raise ValueError("unexpected decision answer type")
            options = question["choices" if kind == "choice" else "levels"]
            keys = [f"option_{i}" if kind == "choice" else str(i) for i in range(len(options))]
            probabilities = answer["probabilities"]
            if not isinstance(probabilities, dict) or set(probabilities) != set(keys):
                raise ValueError("decision probability keys do not match the options")
            values = [_probability(probabilities[key]) for key in keys]
            if abs(sum(values) - 1.0) > PROBABILITY_TOLERANCE:
                raise ValueError("decision probabilities must sum to one")
            if kind == "choice":
                choice = answer["choice"]
                if choice not in keys:
                    raise ValueError("decision choice is not an allowed option")
                output["choice"] = options[keys.index(choice)]["value"]
                output["probabilities"] = [
                    {"value": option["value"], "probability": p} for option, p in zip(options, values, strict=True)
                ]
                output["confidence"] = systemone.choice_confidence(values)
            else:
                output["score"] = sum(i * p for i, p in enumerate(values))
                output["probabilities"] = [
                    {"value": i, "label": option["label"], "probability": p}
                    for i, (option, p) in enumerate(zip(options, values, strict=True))
                ]
                output["confidence"] = systemone.score_confidence(values)
        answers.append(output)
    tokens = body["usage"]["input_tokens"]
    if type(tokens) is not int or tokens < 0:
        raise ValueError("invalid input token count")
    if len(versions) > 1:
        raise ValueError("decision answers disagree on the model version")
    version = versions.pop()
    if version is not None and not isinstance(version, str):
        raise TypeError("decision version must be a string")
    return {
        "model": body["model"],
        **({} if version is None else {"version": version}),
        "answers": answers,
        "usage": {
            "input_tokens": tokens,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": tokens,
        },
    }


@dataclass(frozen=True)
class FixedRequest:
    """A validated request to a model whose questions are fixed by its weights."""

    model: str
    items: list[dict[str, Any]]
    output_schema: dict[str, Any]
    names: list[str]
    omitted: bool
    batch: bool
    lora: dict[str, Any]


def _segment(value: Any, param: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_SEGMENT_CHARS:
        raise invalid(f"must be a string of 1 to {MAX_SEGMENT_CHARS} characters", param)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise invalid("must be valid Unicode text", param) from exc
    return value


def _item(text: str, segment: str | None) -> dict[str, Any]:
    return {"text": text} if segment is None else {"text": text, "metadata": {"segment": segment}}


def normalize_fixed_request(body: Any, labels: tuple[str, ...]) -> FixedRequest:
    """Validate a request to a model whose questions are fixed by its weights.

    Such a model reads one text per input and answers predicate questions selected by
    ``name``, one of its ``labels``; ``instructions`` are optional and not read. ``questions`` may be omitted, meaning every
    question that applies. ``inputs`` scores several texts in one request, each with its own
    ``segment``; ``segment`` goes with ``input`` for one text.

    Raises:
        HTTPException: An unsupported or invalid request field.
    """
    if not isinstance(body, dict):
        raise invalid("request body must be a JSON object")
    allowed = {"model", "input", "inputs", "segment", "questions", "safety_identifier", *LORA_SELECTION_FIELDS}
    _fields(body, allowed, "")
    model = _common(body)
    if ("input" in body) == ("inputs" in body):
        raise invalid("supply either input or inputs", "input")
    items: list[dict[str, Any]] = []
    if "inputs" in body:
        if "segment" in body:
            raise invalid("set segment on each entry of inputs", "segment")
        entries = body["inputs"]
        if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_INPUTS:
            raise invalid(f"must contain 1 to {MAX_INPUTS} inputs", "inputs")
        for index, entry in enumerate(entries):
            param = f"inputs[{index}]"
            if not isinstance(entry, dict):
                raise invalid("must be an object with input and an optional segment", param)
            entry = cast("dict[str, Any]", entry)
            _fields(entry, {"input", "segment"}, param)
            # Its size is the input's own error after this check (the per-item text limit).
            state = entry.get("input")
            if not isinstance(state, str):
                raise invalid("must be a string", f"{param}.input")
            segment = _segment(entry["segment"], f"{param}.segment") if "segment" in entry else None
            items.append(_item(state, segment))
    else:
        # Sized by the per-item byte limit, as a batch entry is.
        state = body.get("input")
        if not isinstance(state, str):
            raise invalid("must be a string", "input")
        items.append(_item(state, _segment(body["segment"], "segment") if "segment" in body else None))
    names: list[str] = []
    if "questions" not in body:
        if not labels:
            raise invalid(f"must contain 1 to {MAX_QUESTIONS} questions", "questions")
        names = list(labels)
    else:
        questions = body["questions"]
        if not isinstance(questions, list) or not 1 <= len(questions) <= MAX_QUESTIONS:
            raise invalid(f"must contain 1 to {MAX_QUESTIONS} questions", "questions")
        for index, question in enumerate(questions):
            param = f"questions[{index}]"
            if not isinstance(question, dict):
                raise invalid("must be a question object", param)
            question = cast("dict[str, Any]", question)
            if question.get("type") != "predicate":
                raise invalid("this model answers predicate questions only", f"{param}.type")
            _fields(question, {"type", "name", "instructions"}, param)
            if "instructions" in question:
                _text(question["instructions"], f"{param}.instructions")
            name = _text(question.get("name"), f"{param}.name")
            if name not in labels:
                listed = json.dumps(list(labels[:_LISTED_LABELS]), ensure_ascii=False)
                if len(labels) > _LISTED_LABELS:
                    listed += f" and {len(labels) - _LISTED_LABELS} more"
                raise invalid(f"unknown question name; this model answers {listed}", f"{param}.name")
            names.append(name)
    if len(items) * len(names) > MAX_ANSWERS:
        raise invalid(
            f"inputs times questions must be at most {MAX_ANSWERS}", "inputs" if "inputs" in body else "questions"
        )
    name_bytes = sum(len(json.dumps(name, ensure_ascii=False).encode("utf-8", "surrogatepass")) for name in names)
    if len(items) * name_bytes > MAX_ANSWER_NAME_BYTES:
        raise invalid(
            f"inputs times the JSON-encoded bytes of the question names must be at most {MAX_ANSWER_NAME_BYTES}",
            "inputs" if "inputs" in body else "questions",
        )
    return FixedRequest(
        model=model,
        items=items,
        output_schema={f"question_{index}": {"type": "noul", "name": name} for index, name in enumerate(names)},
        names=names,
        omitted="questions" not in body,
        batch="inputs" in body,
        lora={key: body[key] for key in LORA_SELECTION_FIELDS if key in body},
    )


class ItemRefusedError(Exception):
    """The model refused the only input of a request; ``param`` names the field it refused."""

    def __init__(self, code: str, message: str, param: str = "input") -> None:
        super().__init__(message)
        self.code, self.message, self.param = code, message, param


class ItemFailedError(Exception):
    """The worker failed an input for a reason other than the input itself."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def response_from_extract(results: list[dict[str, Any]], request: FixedRequest, input_tokens: int) -> dict[str, Any]:
    """Render per-input extract results in request and question order.

    An input the model could not read is answered ``input_error``; it becomes that input's
    error, or the request's when it is the only input. Any other failed input fails the request. A ``not_applicable`` answer is dropped when ``questions`` were omitted. Every answer of a
    versioned model carries the version of the weights, which must agree.

    Raises:
        ItemRefusedError: The model refused the only input of a single-input request.
        ItemFailedError: The worker failed an input for a reason other than the input.
        ValueError: The model returned an invalid answer.
        KeyError: A required answer field is absent.
        TypeError: The model returned an invalid answer shape.
    """
    if len(results) != len(request.items):
        raise ValueError("decision result count does not match the inputs")
    # A worker failure decides the response whatever order the items came back in, before
    # any answers are compared; a terminal failure outranks a retryable one, except LORA_LOADING:
    # one worker can refuse a LoRA that another is still loading.
    worker_failures: list[ItemFailedError] = []
    retryable = RETRYABLE_ITEM_CODES | {"rate_limit_exceeded"}
    lora_loading = any((result.get("error") or {}).get("code") == ErrorCode.LORA_LOADING.value for result in results)
    for result in results:
        item_error = result.get("error")
        answer = systemone.input_error(result)
        # A refusal answer without an input code is malformed model output, whatever code it names and
        # whatever error the item carries; otherwise an item error with another code is a worker failure.
        if answer is not None and not _input_code(answer.get("code")):
            failure, code = answer, MALFORMED_ERROR_CODE
        elif item_error is not None and not _input_code(item_error.get("code")):
            failure, code = item_error, _worker_code(item_error.get("code"))
        else:
            failure = None
        if failure is not None:
            if lora_loading and failure is item_error and code not in retryable:
                continue
            message = str(failure.get("message") or ITEM_FAILED_MESSAGE)
            if code == "MODEL_LOAD_FAILED":
                message = MODEL_LOAD_FAILED_MESSAGE
            worker_failures.append(ItemFailedError(code, message))
    if worker_failures:
        # A rate-limited input is retried later too, so it does not outrank a terminal failure.
        raise next((f for f in worker_failures if f.code not in retryable), worker_failures[0])
    # During a checkpoint rollout the items of one request can be answered by different workers;
    # one response version must cover every answer. Checked over all answers before any renders.
    versions: set[str] = set()
    unversioned = False
    for result in results:
        for answer in (result.get("data") or {}).values():
            if isinstance(answer, dict) and "version" in answer:
                if not isinstance(answer["version"], str):
                    raise TypeError("decision version must be a string")
                versions.add(answer["version"])
            else:
                unversioned = True
    if len(versions) > 1:
        raise ItemFailedError(VERSION_CONFLICT, "decision answers disagree on the model version")
    if versions and unversioned:
        raise ItemFailedError(VERSION_CONFLICT, "decision answers mix versioned and unversioned results")
    rendered: list[dict[str, Any]] = []
    for result in results:
        failure = result.get("error")
        answer_refusal = systemone.input_error(result)
        # The adapter's refusal answer, when it sent one beside the item error, names the segment.
        if failure is None or (answer_refusal is not None and _input_code(failure.get("code"))):
            failure = answer_refusal if answer_refusal is not None else failure
        if failure is not None:
            code = str(failure.get("code") or MALFORMED_ERROR_CODE)
            if code not in INPUT_ERROR_CODES:
                raise ItemFailedError(code, str(failure.get("message") or ITEM_FAILED_MESSAGE))
            message = str(failure.get("message") or "invalid input")
            if not request.batch:
                raise ItemRefusedError(code, message, "segment" if failure.get("param") == "segment" else "input")
            rendered.append({"error": {"message": message, "code": code}})
            continue
        answers: list[dict[str, Any]] = []
        for index, name in enumerate(request.names):
            answer = result["data"][f"question_{index}"]
            kind = answer.get("type")
            if kind == "not_applicable":
                if not request.omitted:
                    answers.append({"type": "not_applicable", "name": name})
            elif kind == "refusal":
                answers.append({"type": "refusal", "name": name})
            elif kind == "noul":
                answers.append({"type": "predicate", "name": name, "probability": _probability(answer["noul"])})
            else:
                raise ValueError("unexpected decision answer type")
        rendered.append({"answers": answers})
    if type(input_tokens) is not int or input_tokens < 0:
        raise ValueError("invalid input token count")
    body: dict[str, Any] = {"model": request.model}
    if versions:
        body["version"] = versions.pop()
    if request.batch:
        body["results"] = rendered
    else:
        body["answers"] = rendered[0]["answers"]
    body["usage"] = {
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": input_tokens,
    }
    return body


async def _fixed_decisions(request: FixedRequest, http_request: Request, x_machine_profile: str | None) -> JSONResponse:
    # The gateway's order: X-SIE-Remote, routing headers, the LoRA selector, then an input's size.
    check_remote_header(http_request)
    items: list[tuple[Item, list[str | int]]] = [
        (
            Item(text=item.get("text"), metadata=item.get("metadata")),
            [f"inputs[{index}].input"] if request.batch else ["state"],
        )
        for index, item in enumerate(request.items)
    ]
    # An input of a batch over the per-item text limit is that input's own error; its
    # neighbors still run. A single input keeps the request-level refusal.
    oversized: dict[int, dict[str, Any]] = {}
    if request.batch:
        for index, (item, _) in enumerate(items):
            if size_error := item_size_error(item, "input"):
                oversized[index] = {
                    "data": {},
                    "error": {"code": ErrorCode.INPUT_TOO_LONG.value, "message": size_error},
                }
    dispatched = [entry for index, entry in enumerate(items) if index not in oversized]
    results: list[dict[str, Any]] = []
    tokens: int | None = 0
    headers: dict[str, str] = {}
    if not dispatched:
        systemone.check_decision_request(http_request, x_machine_profile, request.model, request.lora)
    else:
        results, tokens, headers = await systemone.decision_extract(
            http_request, x_machine_profile, request.model, dispatched, request.output_schema, request.lora
        )
    if len(results) != len(dispatched):
        raise HTTPException(500, {"message": "model returned an invalid decision result", "code": "INTERNAL_ERROR"})
    answered = iter(results)
    results = [oversized[index] if index in oversized else next(answered, {}) for index in range(len(items))]
    try:
        body = response_from_extract(results, request, tokens or 0)
    except ItemRefusedError as exc:
        raise HTTPException(
            400, {"message": exc.message, "type": "invalid_request_error", "param": exc.param, "code": exc.code}
        ) from exc
    except ItemFailedError as exc:
        raise HTTPException(
            failure_status(exc.code),
            {
                "message": exc.message,
                "type": "invalid_request_error" if exc.code == "invalid_request" else "server_error",
                "param": None,
                "code": exc.code,
            },
            headers=failure_headers(exc.code),
        ) from exc
    except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError) as exc:
        raise HTTPException(
            500, {"message": "model returned an invalid decision result", "code": "INTERNAL_ERROR"}
        ) from exc
    return JSONResponse(body, headers=headers)


def _translate_error(error: HTTPException) -> HTTPException:
    detail = error.detail
    if isinstance(detail, list) and detail:
        first = detail[0]
        loc = first.get("loc", [])[1:]
        param = ".".join("input" if part == "state" else str(part) for part in loc) or None
        detail = {
            "message": first.get("msg", "invalid request"),
            "param": param,
            "code": first.get("code", "invalid_request"),
        }
    response_status = (
        status.HTTP_400_BAD_REQUEST if error.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT else error.status_code
    )
    return HTTPException(response_status, detail, headers=systemone._retry_headers(error.headers))


# Retry headers the 429/503 decision responses carry at runtime
# (``_retry_headers`` / ``failure_headers``), declared for clients (#1143).
_RETRY_RESPONSE_HEADERS = {
    "Retry-After": {
        "description": "Suggested retry delay in seconds, when retryable",
        "schema": {"type": "string"},
    },
    "retry-after-ms": {
        "description": "Suggested retry delay in milliseconds, when retryable",
        "schema": {"type": "string"},
    },
    "X-SIE-Error-Code": {
        "description": "Machine-readable error code for the refusal",
        "schema": {"type": "string"},
    },
}


@router.post(
    "/decisions",
    response_model=DecisionResponse | DecisionBatchResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": _inlined(DecisionRequest.model_json_schema())}},
        }
    },
    responses={
        400: {"model": DecisionError, "description": "Invalid or unsupported input"},
        404: {"model": DecisionError, "description": "Model not found"},
        413: {
            "model": DecisionError,
            "description": (
                "Request body too large, or a fixed-question input whose worker result exceeded the transport limit "
                "(PAYLOAD_TOO_LARGE)"
            ),
        },
        408: {
            "model": DecisionError,
            "description": "A fixed-question input's worker request was cancelled (cancelled)",
        },
        429: {
            "model": DecisionError,
            "description": (
                "A fixed-question input's worker was rate limited (rate_limit_exceeded, COLD_START_RATE_LIMITED)"
            ),
            "headers": _RETRY_RESPONSE_HEADERS,
        },
        500: {"model": DecisionError, "description": "Invalid model result or a failed inference"},
        502: {"model": DecisionError, "description": "Model load failed (MODEL_LOAD_FAILED)"},
        503: {
            "model": DecisionError,
            "description": (
                "Model loading, capacity exhausted, or a fixed-question request whose answers came from two "
                "checkpoint versions, or from versioned and unversioned weights, during a rollout "
                "(MODEL_VERSION_CONFLICT)"
            ),
            "headers": _RETRY_RESPONSE_HEADERS,
        },
    },
)
async def decisions(
    http_request: Request,
    x_machine_profile: Annotated[str | None, Header(alias="X-SIE-MACHINE-PROFILE")] = None,
) -> JSONResponse:
    """Answer ordered predicate, choice, and score questions with a text decision model.

    A fixed-question model reads text only and takes named predicate questions; message lists,
    choice and score questions are for the other decision models.
    """
    try:
        raw = await read_bounded_request_body(http_request, MAX_BODY_BYTES)
        try:
            parsed = json.loads(raw)
        except (ValueError, UnicodeDecodeError, RecursionError) as exc:
            raise invalid("request body must be valid JSON") from exc
        labels = (
            systemone.fixed_question_labels(http_request.app.state.registry, parsed.get("model"))
            if isinstance(parsed, dict)
            else None
        )
        if labels is not None:
            try:
                return await _fixed_decisions(normalize_fixed_request(parsed, labels), http_request, x_machine_profile)
            except HTTPException as exc:
                # Every fixed-question 503 carries a retry hint, as the gateway's does.
                if exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE and not any(
                    key.lower() == "retry-after" for key in (exc.headers or {})
                ):
                    exc.headers = {**(exc.headers or {}), "Retry-After": "1"}
                raise
        request, questions = normalize_request(parsed)
        try:
            response = await systemone._system_one(request, http_request, x_machine_profile)
            body = response_from_systemone(json.loads(bytes(response.body)), questions)
        except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError) as exc:
            raise HTTPException(
                500, {"message": "model returned an invalid decision result", "code": "INTERNAL_ERROR"}
            ) from exc
        headers = {
            key: value for key, value in response.headers.items() if key not in ("content-length", "content-type")
        }
        return JSONResponse(body, headers=headers)
    except HTTPException as exc:
        refusal = fallback_refusal(http_request, exc.status_code, error_code(exc))
        return openai_error_response(_translate_error(refusal or exc))
