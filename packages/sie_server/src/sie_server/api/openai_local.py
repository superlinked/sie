"""Direct OpenAI-compatible surfaces: ``/v1/chat/completions`` + ``/v1/rerank``.

These complete the single-node OpenAI surface (alongside the existing
``/v1/embeddings``), so OpenAI/Cohere clients can use the worker HTTP server
directly in either the Apple-Silicon or CUDA image.

- ``/v1/chat/completions`` proxies the managed generation subprocess: MLX on
  Apple Silicon and SGLang on CUDA. Chat templating, streaming, tool parsing,
  and structured output remain owned by that already-loaded child. The proxy
  pins the request to the child's loopback URL and served model identity; a
  client cannot select another upstream. A ``json_schema`` response format is
  also written into the messages the SGLang child renders, as queued
  generation does (:mod:`sie_server.processors.schema_prompt`). Remote generation profiles use their
  adapter's normalized chat methods instead; the operator-configured upstream
  owns chat rendering, and the worker retains validation and output policy.
  The weightless fake answers through the same methods from a script.
- ``/v1/rerank`` wraps the in-process score adapter in the Cohere/OpenAI rerank
  shape (``{query, documents, top_n}`` -> ``{results: [{index, relevance_score}]}``).

These routes are mounted on the worker's own FastAPI app as a direct-container /
single-node convenience, mirroring the existing direct ``/v1/generate`` and
``/v1/embeddings`` routes. The Rust gateway remains the production cluster API
authority.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import math
import os
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from http.cookiejar import CookieJar, DefaultCookiePolicy
from pathlib import Path
from typing import Annotated, Any, cast
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse, Response, StreamingResponse
from jsonschema import Draft202012Validator, SchemaError
from sie_sdk.queue_types import denormalize_model_id

from sie_server.adapters._generation_base import (
    REASONING_CONTROL_TOKENS,
    GenerationAdapter,
    GenerationError,
    GenerationInputTooLongError,
    GenerationInvalidRequestError,
    GenerationUnsupportedFieldError,
    GenerationUpstreamError,
    ReasoningFormat,
    ThinkingBlockStripper,
    aclose_with_error_precedence,
    resolve_reasoning_format,
    thinking_blocks_must_be_hidden,
)
from sie_server.adapters.errors import (
    UPSTREAM_FAILURE_MESSAGES,
    InputTooLongError,
    UpstreamFailureReason,
    UpstreamRefusedError,
    UpstreamUnavailableError,
)
from sie_server.adapters.fake.adapter import FakeAdapter
from sie_server.adapters.mlx.generation import MLXGenerationAdapter, normalize_mlx_seed
from sie_server.adapters.remote._http import RemoteUpstreamError, generation_error
from sie_server.adapters.sglang._grammar_build import grammar_build_error
from sie_server.adapters.sglang._window import chat_window_refusal_message
from sie_server.adapters.sglang.generation import SGLangGenerationAdapter
from sie_server.api.generate import (
    _generation_http_exception,
    _load_native_tokenizer_coalesced,
    _validate_logit_bias,
    _validate_logprobs,
    _validate_schema_shape,
)
from sie_server.api.helpers import (
    SERVED_BY_HEADER,
    UPSTREAM_HEADER,
    ModelStateChecker,
    ensure_finite_scores,
    openai_error_response,
    upstream_unavailable_exception,
)
from sie_server.api.lora import LeasedStreamingResponse, ensure_generation_lora, validate_generation_lora
from sie_server.api.options import resolve_runtime_options
from sie_server.api.routing import error_code, fallback_refusal, remote_routing, route_request
from sie_server.api.score import score_usage_from_output
from sie_server.api.streaming_response import prefetched_sse_response
from sie_server.api.validation import validate_machine_profile_header, validate_signed_i64
from sie_server.config.model import validate_chat_template_kwargs
from sie_server.config.upstreams import RemoteServingDisabledError
from sie_server.core.grammar_routing import resolve_grammar_serving_model
from sie_server.core.inference_output import ScoreOutput
from sie_server.core.loader import serves_remotely
from sie_server.core.reasoning_effort import AppliedReasoningEffort, apply_reasoning_effort, parse_reasoning_effort
from sie_server.core.runtime_options import (
    GenerationTimeoutError,
    grammar_default_sampling,
    resolve_generation_timeouts,
)
from sie_server.core.score_cost import MAX_SCORE_ITEMS, build_score_prepared_items
from sie_server.core.timing import RequestTiming
from sie_server.core.video_frames import (
    MAX_VIDEO_BYTES,
    VideoDecodeError,
    check_generation_video_bounds,
    sniff_video_container,
)
from sie_server.observability.tracing import tracer
from sie_server.processors.remote_chat import _check_tools, refuse_buffered_reasoning_logprobs
from sie_server.processors.remote_chat_prompt import collect_rendered_chat, prepare_rendered_chat
from sie_server.processors.schema_prompt import (
    json_schema_response_format,
    profile_schema_in_prompt,
    renders_system_role,
    response_format_section,
    schema_in_messages,
    starts_with_system_message,
    with_response_format,
)
from sie_server.processors.streaming import _decode_data_uri_image
from sie_server.processors.strict_grammar import (
    MODEL_OUTPUT_PARSE_ERROR,
    first_output_violation,
    unverifiable_schema_keyword,
)
from sie_server.processors.tool_call_grammar import is_strict_tool, tools_require_grammar
from sie_server.types.grammar import GrammarSpec
from sie_server.types.inputs import InvalidInputError, InvalidMediaError, Item, decode_image, item_size_error
from sie_server.types.openapi import OpenAIGenerationErrorResponse
from sie_server.types.responses import ErrorCode

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["openai-compat"], dependencies=[Depends(remote_routing)])

# Inter-chunk read timeout — bounded so a wedged child cannot hang the direct
# ingress forever. Keep the established MLX override name for compatibility;
# it applies to either managed generation child on this route.
_PROXY_READ_TIMEOUT_S = float(os.environ.get("SIE_MLX_READ_TIMEOUT_S", "300"))
_PROXY_TIMEOUT = httpx.Timeout(connect=10.0, read=_PROXY_READ_TIMEOUT_S, write=10.0, pool=10.0)
# One pooled client serves every chat request to a generation child. The pool
# is unbounded so it never queues a request the route has already admitted.
# Idle connections expire before the child's own keep-alive timeout (5 s for
# uvicorn), so the proxy never reuses one the child is about to close.
_PROXY_LIMITS = httpx.Limits(max_connections=None, max_keepalive_connections=None, keepalive_expiry=2.0)
_PROXY_CLIENT_STATE = "generation_proxy_client"
# Same cadence as the gateway's SSE keep-alive, so client idle limits see bytes
# while the child is silent.
_SSE_KEEPALIVE_S = 15.0
_SSE_KEEPALIVE = b": keepalive\n\n"
# Cap the request body so a huge messages/documents array can't be buffered/forwarded
# unbounded (the gateway caps prod ingress; these local routes must cap themselves).
_MAX_BODY_BYTES = int(os.environ.get("SIE_CHAT_MAX_BODY_BYTES", str(8 * 1024 * 1024)))
# Bound even a misbehaving local child independently from its token limit. The
# token cap below remains authoritative for normal output; this is a final byte
# fence for malformed/non-token responses.
_MAX_CHAT_RESPONSE_BYTES = int(os.environ.get("SIE_CHAT_MAX_RESPONSE_BYTES", str(32 * 1024 * 1024)))
_MAX_CHAT_TOOLS = 64
_MAX_ECHO_CHARS = 64
"""The most characters of an unknown field's name that a refusal repeats. The caller chooses its length."""
_TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_MAX_CHAT_MESSAGES = 4096
_MAX_CHAT_CHOICES = 128
_MAX_CHAT_VIDEOS = 1
_MAX_U32 = (1 << 32) - 1
_FAKE_ADAPTER_PATH = f"{FakeAdapter.__module__}:{FakeAdapter.__name__}"
_ALLOWED_CHAT_ROLES = frozenset({"system", "user", "assistant", "tool", "developer"})
_ANSWER_FINISH_REASONS = frozenset({"stop", "tool_calls"})
# Compatibility requests project onto the same native score bound.
_MAX_RERANK_DOCS = MAX_SCORE_ITEMS

# OpenAI request fields that standard SDK clients send and SIE has no use for.
# They are type-checked, then dropped before the request reaches an engine.
_IGNORED_CHAT_FIELDS: dict[str, tuple[type, str]] = {
    "metadata": (dict, "an object"),
    "store": (bool, "a boolean"),
    "service_tier": (str, "a string"),
    "prompt_cache_key": (str, "a string"),
}

# Mirror the gateway's public chat field boundary, minus controls that require
# gateway-owned admission/routing translation (best_of,
# routing_key). Most importantly this excludes SGLang's backend/DP/custom-processor
# extensions, so the public body cannot steer the managed child or execute a
# client-supplied logit processor.
_CUDA_CHAT_FIELDS = frozenset(
    {
        "model",
        "messages",
        "max_completion_tokens",
        "max_tokens",
        "temperature",
        "top_p",
        "stop",
        "frequency_penalty",
        "presence_penalty",
        "top_k",
        "repetition_penalty",
        "min_tokens",
        "chat_template_kwargs",
        "n",
        "user",
        "safety_identifier",
        "seed",
        "logprobs",
        "top_logprobs",
        "logit_bias",
        "response_format",
        "schema_in_prompt",
        "include_reasoning",
        "reasoning_effort",
        "stream",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "stream_options",
        "lora_adapter",
        *_IGNORED_CHAT_FIELDS,
    }
)

# mlx_lm's public chat request fields, excluding child process controls such as
# model adapters and speculative-decoding configuration, plus the tool-choice
# fields this route resolves itself because mlx_lm reads neither. Validate this
# boundary before a potentially expensive MLX model download.
_MLX_CHAT_FIELDS = frozenset(
    {
        "model",
        "messages",
        "max_completion_tokens",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "repetition_context_size",
        "logit_bias",
        "logprobs",
        "top_logprobs",
        "seed",
        "chat_template_kwargs",
        "stop",
        "stream",
        "stream_options",
        "include_reasoning",
        "reasoning_effort",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "role_mapping",
        *_IGNORED_CHAT_FIELDS,
    }
)

_DEFAULT_SAMPLING_TO_CHAT_FIELD = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "min_new_tokens": "min_tokens",
    "frequency_penalty": "frequency_penalty",
    "presence_penalty": "presence_penalty",
    "repetition_penalty": "repetition_penalty",
    "seed": "seed",
    "sampling_seed": "seed",
}

# ``mlx_lm.server`` accepts this subset of model-config sampling defaults on
# its OpenAI chat route. Keep parity with the MLX adapter's native generation
# path and do not forward CUDA-only penalty knobs.
_MLX_DEFAULT_SAMPLING_FIELDS = frozenset(
    {"temperature", "top_p", "top_k", "min_p", "repetition_penalty", "seed", "sampling_seed"}
)


def _bad_request(message: str, *, param: str | None = None, code: str | None = None) -> HTTPException:
    detail: dict[str, Any] = {"code": code or ErrorCode.INVALID_INPUT.value, "message": message}
    if param is not None:
        detail["param"] = param
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


def _validate_chat_seed(value: Any) -> int | None:
    """Validate the public signed-i64 seed without changing its bit pattern."""
    try:
        return validate_signed_i64(value, param="seed")
    except ValueError as exc:
        raise _bad_request(str(exc), param="seed") from exc


def _validate_mlx_seed(value: Any) -> int | None:
    """Validate the public signed-i64 seed and convert it for MLX's uint64 API."""
    validated = _validate_chat_seed(value)
    return None if validated is None else normalize_mlx_seed(validated)


async def _read_json_body(http_request: Request) -> dict[str, Any]:
    """Size-cap + parse the request body as a JSON object.

    These routes are direct local ingress (no gateway in front), so they bound the
    buffered body themselves: reject early on Content-Length, then on the real read.
    """
    clen = http_request.headers.get("content-length")
    if clen is not None and clen.isdigit() and int(clen) > _MAX_BODY_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail={"code": ErrorCode.INPUT_TOO_LONG.value, "message": "request body too large"},
        )
    raw = bytearray()
    async for chunk in http_request.stream():
        if len(raw) + len(chunk) > _MAX_BODY_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail={"code": ErrorCode.INPUT_TOO_LONG.value, "message": "request body too large"},
            )
        raw.extend(chunk)
    try:
        body = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise _bad_request("request body must be a JSON object") from exc
    if not isinstance(body, dict):
        raise _bad_request("request body must be a JSON object")
    return body


def _adapter_answers_chat(config: Any) -> bool:
    """Whether the adapter answers chat through its own chat methods rather than a managed child."""
    return serves_remotely(config) or (
        "default" in config.profiles and config.resolve_profile("default").adapter_path == _FAKE_ADAPTER_PATH
    )


def _unsupported_chat(model: str, device: object) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail={
            "code": "unsupported_operation",
            "message": (
                f"/v1/chat/completions for '{model}' has no supported managed generation "
                f"child on device '{device}'. Use an MLX or SGLang generation profile."
            ),
        },
    )


def _upstream_error_response(
    message: str = "upstream generation request failed",
    *,
    response_status: int = status.HTTP_502_BAD_GATEWAY,
    reason: UpstreamFailureReason | None = None,
) -> JSONResponse:
    error: dict[str, Any] = {"message": message, "type": "upstream_error", "param": None, "code": "upstream_error"}
    if reason is not None:
        error["reason"] = reason
    return JSONResponse(status_code=response_status, content={"error": error})


def _raise_for_child_refusal(
    upstream_status: int,
    body: bytes,
    *,
    requested_model: str,
    grammar: GrammarSpec | None,
    grammar_backend: str | None,
) -> None:
    """Raise the route's own refusal when the child's 400 is a window refusal or a slow grammar build.

    Raises:
        HTTPException: The child's 400 carries one of these refusals.
    """
    if upstream_status != status.HTTP_400_BAD_REQUEST:
        return
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return
    message = payload.get("message") if isinstance(payload, dict) else None
    refusal = chat_window_refusal_message(message, model=requested_model)
    if refusal is not None:
        raise _generation_http_exception(GenerationInputTooLongError(refusal))
    build_error = grammar_build_error(message, grammar=grammar, grammar_backend=grammar_backend)
    if build_error is not None:
        raise _generation_http_exception(build_error)


def _translated_upstream_status(upstream_status: int) -> int:
    """Preserve child request errors; collapse engine failures to 502."""
    if status.HTTP_400_BAD_REQUEST <= upstream_status < status.HTTP_500_INTERNAL_SERVER_ERROR:
        return upstream_status
    return status.HTTP_502_BAD_GATEWAY


def _upstream_error_event(
    message: str = "upstream stream error",
    *,
    code: str = "upstream_error",
    error_type: str = "upstream_error",
    reason: UpstreamFailureReason | None = None,
) -> bytes:
    error: dict[str, Any] = {"message": message, "type": error_type, "param": None, "code": code}
    if reason is not None:
        error["reason"] = reason
    payload = json.dumps({"error": error}, separators=(",", ":"))
    return f"data: {payload}\n\ndata: [DONE]\n\n".encode()


def _response_format_constrains_decoding(response_format: Any) -> bool:
    return isinstance(response_format, dict) and response_format.get("type") not in (None, "text")


def _effective_default_sampling(runtime: dict[str, Any], body: dict[str, Any]) -> Any:
    """Return the profile sampler defaults, or the grammar defaults when ``response_format`` constrains decoding."""
    default_sampling = runtime.get("default_sampling")
    if _response_format_constrains_decoding(body.get("response_format")):
        return grammar_default_sampling(default_sampling)
    return default_sampling


def _strict_response_format_grammar(response_format: Any) -> GrammarSpec | None:
    """Return the JSON Schema grammar a strict ``response_format`` requires."""
    if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
        return None
    json_schema = response_format.get("json_schema")
    if not isinstance(json_schema, dict) or json_schema.get("strict") is not True:
        return None
    schema = json_schema.get("schema")
    if not isinstance(schema, dict):
        return None
    return GrammarSpec(kind="json_schema", value=schema, strict=True)


def _chat_grammar(body: dict[str, Any]) -> GrammarSpec | None:
    """Return the JSON Schema the child compiles for this chat request, if any."""
    response_format = body.get("response_format")
    if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
        json_schema = response_format.get("json_schema")
        schema = json_schema.get("schema") if isinstance(json_schema, dict) else None
        return GrammarSpec(kind="json_schema", value=schema) if isinstance(schema, dict) else None
    tools = body.get("tools")
    if not isinstance(tools, list) or not tools_require_grammar(tools, body.get("tool_choice")):
        return None
    functions = [tool.get("function") for tool in tools if isinstance(tool, dict)]
    parameters = [function.get("parameters") for function in functions if isinstance(function, dict)]
    return GrammarSpec(kind="json_schema", value={"anyOf": parameters})


def _grammar_build_event(payload: Any, *, grammar: GrammarSpec | None, grammar_backend: str | None) -> bytes | None:
    """Return the stream's error event when the child's event reports a slow grammar build."""
    error = payload.get("error") if isinstance(payload, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    build_error = grammar_build_error(message, grammar=grammar, grammar_backend=grammar_backend)
    if build_error is None:
        return None
    refused = isinstance(build_error, GenerationInvalidRequestError)
    return _upstream_error_event(
        str(build_error), code=build_error.code, error_type="invalid_request_error" if refused else "server_error"
    )


async def _strict_output_violation(grammar: GrammarSpec, outputs: list[str]) -> str | None:
    if not outputs:
        return None
    return await asyncio.to_thread(first_output_violation, grammar, outputs)


def _completed_choice_contents(payload: dict[str, Any]) -> list[str]:
    """Return the visible content of each naturally completed, non-tool choice."""
    outputs: list[str] = []
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return outputs
    for choice in choices:
        if not isinstance(choice, dict) or choice.get("finish_reason") != "stop":
            continue
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("tool_calls"):
            continue
        content = message.get("content")
        outputs.append(content if isinstance(content, str) else "")
    return outputs


def _strict_output_error_response(message: str) -> JSONResponse:
    return openai_error_response(
        HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": MODEL_OUTPUT_PARSE_ERROR, "message": message},
        )
    )


def _mlx_tool_call_limit(body: dict[str, Any], proxied: dict[str, Any]) -> int | None:
    """Most tool calls one choice may carry, or ``None`` for no limit.

    ``mlx_lm`` parses tool calls out of the model's output whether or not the
    request offered tools, and never limits how many it returns.
    """
    if not proxied.get("tools"):
        return 0
    if body.get("parallel_tool_calls") is False:
        return 1
    return None


def _excess_tool_call(payload: dict[str, Any], limit: int, calls: dict[int, set[object]]) -> str | None:
    """Record each choice's distinct tool calls and describe the first over ``limit``."""
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return None
    for position, choice in enumerate(choices):
        if not isinstance(choice, dict):
            continue
        choice_obj = cast("dict[str, Any]", choice)
        raw_index = choice_obj.get("index", position)
        index = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else position
        delta = choice_obj.get("delta")
        message = choice_obj.get("message")
        container = message if isinstance(message, dict) else delta if isinstance(delta, dict) else None
        tool_calls = container.get("tool_calls") if container is not None else None
        if not isinstance(tool_calls, list) or not tool_calls:
            continue
        seen = calls.setdefault(index, set())
        for call in tool_calls:
            key = call.get("index") if container is delta and isinstance(call, dict) else None
            seen.add(key if isinstance(key, int) and not isinstance(key, bool) else object())
        if len(seen) > limit:
            if limit == 0:
                return "generation child returned a tool call the request did not offer"
            return "generation child returned more than one tool call with parallel_tool_calls=false"
    return None


def _validate_optional_positive_int(body: dict[str, Any], field: str) -> int | None:
    value = body.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= _MAX_U32):
        raise _bad_request(f"'{field}' must be a positive integer", param=field)
    return value


def _validate_chat_messages(messages: list[Any]) -> None:
    """Reject malformed message structure before loading a model child."""
    for index, message in enumerate(messages):
        path = f"messages[{index}]"
        if not isinstance(message, dict):
            raise _bad_request(f"'{path}' must be an object", param=path)

        role = message.get("role")
        if not isinstance(role, str) or role not in _ALLOWED_CHAT_ROLES:
            raise _bad_request(
                f"'{path}.role' must be one of {sorted(_ALLOWED_CHAT_ROLES)!r}",
                param=f"{path}.role",
            )

        tool_calls = message.get("tool_calls")
        if tool_calls is not None:
            if not isinstance(tool_calls, list):
                raise _bad_request(f"'{path}.tool_calls' must be an array", param=f"{path}.tool_calls")
            for call_index, tool_call in enumerate(tool_calls):
                if not isinstance(tool_call, dict):
                    call_path = f"{path}.tool_calls[{call_index}]"
                    raise _bad_request(f"'{call_path}' must be an object", param=call_path)

        tool_call_id = message.get("tool_call_id")
        if role == "tool":
            if not isinstance(tool_call_id, str) or not tool_call_id:
                raise _bad_request(
                    f"'{path}.tool_call_id' is required and must be a non-empty string",
                    param=f"{path}.tool_call_id",
                )
        elif tool_call_id is not None:
            raise _bad_request(
                f"'{path}.tool_call_id' is only valid on role 'tool' messages",
                param=f"{path}.tool_call_id",
            )

        content = message.get("content")
        if content is None and role == "assistant" and tool_calls is not None:
            continue
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise _bad_request(
                f"'{path}.content' must be a string or content-part array",
                param=f"{path}.content",
            )
        for part_index, part in enumerate(content):
            part_path = f"{path}.content[{part_index}]"
            if not isinstance(part, dict):
                raise _bad_request(f"'{part_path}' must be an object", param=part_path)
            part_obj = cast("dict[str, Any]", part)
            part_type = part_obj.get("type")
            if part_type in {"text", "input_text"}:
                if not isinstance(part_obj.get("text"), str):
                    raise _bad_request(
                        f"'{part_path}.text' is required and must be a string",
                        param=f"{part_path}.text",
                    )
            elif part_type in {"image_url", "input_image"}:
                if "image_url" not in part_obj:
                    raise _bad_request(
                        f"'{part_path}.image_url' is required for image content parts",
                        param=f"{part_path}.image_url",
                    )
            elif part_type == "video_url":
                if "video_url" not in part_obj:
                    raise _bad_request(
                        f"'{part_path}.video_url' is required for video content parts",
                        param=f"{part_path}.video_url",
                    )
            else:
                raise _bad_request(
                    f"unsupported content part type {part_type!r}",
                    param=f"{part_path}.type",
                    code="unsupported_field",
                )


def _has_image_parts(messages: list[Any]) -> bool:
    return any(
        part["type"] in ("image_url", "input_image")
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )


def _validate_cuda_chat_body(body: dict[str, Any]) -> None:
    unknown_fields = body.keys() - _CUDA_CHAT_FIELDS
    if unknown_fields:
        unknown = sorted(unknown_fields)[0][:_MAX_ECHO_CHARS]
        raise _bad_request(f"field '{unknown}' is not supported", param=unknown, code="unsupported_field")

    _validate_common_chat_body(body)


def _validate_common_chat_body(body: dict[str, Any]) -> None:
    for field, (expected, description) in _IGNORED_CHAT_FIELDS.items():
        if body.get(field) is not None and not isinstance(body[field], expected):
            raise _bad_request(f"'{field}' must be {description}", param=field)
    response_format = body.get("response_format")
    if response_format is not None and not isinstance(response_format, dict):
        raise _bad_request("'response_format' must be an object", param="response_format")
    n = body.get("n")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or not (1 <= n <= _MAX_CHAT_CHOICES)):
        raise _bad_request(f"'n' must be an integer in [1, {_MAX_CHAT_CHOICES}]", param="n")

    min_tokens = body.get("min_tokens")
    if min_tokens is not None and (
        isinstance(min_tokens, bool) or not isinstance(min_tokens, int) or not (0 <= min_tokens <= _MAX_U32)
    ):
        raise _bad_request("'min_tokens' must be an integer >= 0", param="min_tokens")

    for field, lower, upper, lower_inclusive in (
        ("temperature", 0.0, math.inf, True),
        ("top_p", 0.0, 1.0, False),
        ("frequency_penalty", -2.0, 2.0, True),
        ("presence_penalty", -2.0, 2.0, True),
        ("repetition_penalty", 0.0, 2.0, False),
    ):
        value = body.get(field)
        if value is None:
            continue
        numeric = isinstance(value, int | float) and not isinstance(value, bool)
        try:
            float_value = float(value) if numeric else math.nan
        except (OverflowError, ValueError):
            float_value = math.nan
        in_range = math.isfinite(float_value) and float_value <= upper
        in_range = in_range and (float_value >= lower if lower_inclusive else float_value > lower)
        if not in_range:
            left = "[" if lower_inclusive else "("
            raise _bad_request(f"'{field}' must be a finite number in {left}{lower}, {upper}]", param=field)

    top_k = body.get("top_k")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
        raise _bad_request("'top_k' must be an integer >= 1", param="top_k")

    _validate_logprobs(body.get("logprobs"), body.get("top_logprobs"))
    try:
        _validate_logit_bias(body.get("logit_bias"))
    except OverflowError:
        raise _bad_request("'logit_bias' values must be finite numbers", param="logit_bias") from None
    stop = body.get("stop")
    if stop is not None and not (
        isinstance(stop, str) or (isinstance(stop, list) and all(isinstance(value, str) for value in stop))
    ):
        raise _bad_request("'stop' must be a string or array of strings", param="stop")
    for field in ("parallel_tool_calls", "schema_in_prompt", "include_reasoning"):
        if body.get(field) is not None and not isinstance(body[field], bool):
            raise _bad_request(f"'{field}' must be a boolean", param=field)
    for field in ("user", "safety_identifier"):
        if body.get(field) is not None and not isinstance(body[field], str):
            raise _bad_request(f"'{field}' must be a string", param=field)
    _validate_chat_tools(body)


def _validate_chat_tools(body: dict[str, Any]) -> None:
    tools = body.get("tools")
    names: set[str] = set()
    if tools is not None:
        if not isinstance(tools, list) or len(tools) > _MAX_CHAT_TOOLS:
            raise _bad_request("'tools' must be an array of at most 64 functions", param="tools")
        for index, tool in enumerate(cast("list[Any]", tools)):
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict) or tool.get("type") != "function":
                raise _bad_request("'tools' entries must declare a function object", param="tools")
            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise _bad_request("tool function names must be non-empty strings", param="tools")
            if not _TOOL_NAME.fullmatch(name):
                raise _bad_request(
                    f"'tools[{index}].function.name' must match ^[a-zA-Z0-9_-]{{1,64}}$",
                    param=f"tools[{index}].function.name",
                )
            names.add(name)
            if function.get("description") is not None and not isinstance(function["description"], str):
                raise _bad_request("tool descriptions must be strings", param="tools")
            if function.get("strict") is not None and not isinstance(function["strict"], bool):
                raise _bad_request("tool strict must be a boolean", param="tools")
            parameters = function.get("parameters")
            if parameters is not None:
                if not isinstance(parameters, dict):
                    raise _bad_request("tool parameters must be a JSON Schema object", param="tools")
                try:
                    _validate_schema_shape(parameters)
                    Draft202012Validator.check_schema(parameters)
                except (HTTPException, SchemaError):
                    raise _bad_request("tool parameters must be a supported JSON Schema", param="tools") from None
    choice = body.get("tool_choice")
    if choice is None or choice in ("auto", "none"):
        return
    if choice == "required":
        if not names:
            raise _bad_request("required tool_choice needs tools", param="tool_choice")
        return
    function = choice.get("function") if isinstance(choice, dict) else None
    if (
        not isinstance(function, dict)
        or choice.get("type") != "function"
        or not isinstance(function.get("name"), str)
        or function["name"] not in names
    ):
        raise _bad_request("'tool_choice' must name a declared function", param="tool_choice")


def _reject_strict_tools(body: dict[str, Any]) -> None:
    """Refuse ``strict`` tools on a route whose engine would not enforce them.

    The engine's own chat endpoint parses tool calls without constraining
    their arguments for these models, so accepting ``strict`` would promise a
    schema guarantee nothing checks. The queued route enforces it.
    """
    if body.get("tool_choice") == "none":
        return
    for index, tool in enumerate(body.get("tools") or []):
        if is_strict_tool(tool):
            raise _bad_request(
                "strict function tools are not enforced on this route for this model",
                param=f"tools[{index}].function.strict",
                code="unsupported_field",
            )


def _validate_mlx_chat_body(body: dict[str, Any]) -> None:
    unknown_fields = body.keys() - _MLX_CHAT_FIELDS
    if unknown_fields:
        unknown = sorted(unknown_fields)[0][:_MAX_ECHO_CHARS]
        raise _bad_request(f"field '{unknown}' is not supported", param=unknown, code="unsupported_field")

    _validate_common_chat_body(body)
    _reject_strict_tools(body)
    choice = body.get("tool_choice")
    if choice is not None and choice not in ("auto", "none"):
        raise _bad_request(
            "'tool_choice' must be 'auto' or 'none' on this device, which cannot force a tool call",
            param="tool_choice",
            code="unsupported_field",
        )

    min_p = body.get("min_p")
    if min_p is not None and (isinstance(min_p, bool) or not isinstance(min_p, int | float) or not 0 <= min_p <= 1):
        raise _bad_request("'min_p' must be a number in [0, 1]", param="min_p")
    context_size = body.get("repetition_context_size")
    if context_size is not None and (isinstance(context_size, bool) or not isinstance(context_size, int)):
        raise _bad_request("'repetition_context_size' must be an integer", param="repetition_context_size")
    mapping = body.get("role_mapping")
    if mapping is not None and (
        not isinstance(mapping, dict) or any(not isinstance(value, str) for value in mapping.values())
    ):
        raise _bad_request("'role_mapping' must be an object of strings", param="role_mapping")


def _decode_data_uri_video(url: str) -> tuple[bytes, str]:
    """Decode an inline video data URI into ``(bytes, decoder suffix)``.

    The container is identified from its magic bytes, never the declared media
    type: FFmpeg picks its demuxer by content, so a playlist or concat script
    labelled ``video/mp4`` must not reach it.
    """
    if not url.startswith("data:"):
        raise ValueError("video content must be an inline base64 'data:' URI; remote URL fetching is not supported")
    header, sep, payload = url[len("data:") :].partition(",")
    if not sep:
        raise ValueError("malformed video data URI (missing ',')")
    params = header.split(";")
    if "base64" not in params[1:]:
        raise ValueError("video data URI must be base64-encoded")
    media_type, _, subtype = params[0].partition("/")
    if media_type != "video" or not subtype:
        raise ValueError("video data URI must have a video/<subtype> media type")
    if (len(payload) * 3) // 4 > MAX_VIDEO_BYTES:
        raise ValueError(f"video too large: exceeds the {MAX_VIDEO_BYTES}-byte limit")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64 video data: {exc}") from exc
    if not data:
        raise ValueError("video data URI decoded to empty bytes")
    container = sniff_video_container(data)
    if container is None:
        raise ValueError("video data must be an MP4/MOV, WebM/Matroska, or AVI container")
    return data, f".{container}"


def _validate_chat_message_media(messages: Any) -> list[tuple[str, bytes, str]]:
    """Reject child-side remote media fetches before proxying to a child.

    Returns every inline video as ``(param path, bytes, decoder suffix)``.
    """
    videos: list[tuple[str, bytes, str]] = []

    def _walk(value: Any, path: str) -> None:
        if isinstance(value, list):
            for index, item in enumerate(value):
                _walk(item, f"{path}[{index}]")
            return
        if not isinstance(value, dict):
            return
        for key, item in value.items():
            item_path = f"{path}.{key}"
            if key == "image_url":
                url = item.get("url") if isinstance(item, dict) else item
                if not isinstance(url, str) or not url:
                    raise _bad_request(
                        f"'{item_path}' must be a non-empty string or an object with a non-empty 'url'",
                        param=item_path,
                    )
                try:
                    _decode_data_uri_image(url)
                except ValueError as exc:
                    raise _bad_request(str(exc), param=item_path) from exc
                continue
            if key == "video_url":
                url = item.get("url") if isinstance(item, dict) else None
                if not isinstance(item, dict) or item.keys() != {"url"} or not isinstance(url, str) or not url:
                    raise _bad_request(
                        f"'{item_path}' must be an object with only a non-empty 'url'",
                        param=item_path,
                    )
                if len(videos) >= _MAX_CHAT_VIDEOS:
                    raise _bad_request(
                        f"'messages' exceeds the maximum of {_MAX_CHAT_VIDEOS} video part(s) per request",
                        param=item_path,
                    )
                try:
                    data, suffix = _decode_data_uri_video(url)
                except ValueError as exc:
                    raise _bad_request(str(exc), param=item_path) from exc
                videos.append((item_path, data, suffix))
                continue
            if key == "audio_url":
                raise _bad_request(
                    f"'{item_path}' is not supported; remote media fetching is disabled",
                    param=item_path,
                    code="unsupported_field",
                )
            _walk(item, item_path)

    _walk(messages, "messages")
    return videos


def _probe_chat_videos(videos: list[tuple[str, bytes, str]]) -> None:
    for path, data, suffix in videos:
        try:
            check_generation_video_bounds(data, suffix=suffix)
        except VideoDecodeError as exc:
            raise _bad_request(str(exc), param=path) from exc


def _validated_child_chat_url(server_url: object) -> str:
    """Build the only allowed upstream URL from an adapter-owned loopback URL."""
    if not isinstance(server_url, str):
        raise ValueError("generation child did not publish a server URL")
    parsed = urlsplit(server_url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("generation child published an invalid server port") from exc
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or port is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("generation child URL must be an explicit loopback HTTP origin")
    return f"{server_url.rstrip('/')}/v1/chat/completions"


def _merge_stops(request_stop: Any, configured: Any) -> Any:
    defaults = [item for item in configured or [] if isinstance(item, str) and item]
    if not defaults:
        return request_stop
    if request_stop is None:
        return defaults
    if isinstance(request_stop, str):
        merged = [request_stop]
    elif isinstance(request_stop, list):
        merged = list(request_stop)
    else:
        # Let the child produce the contract error for a malformed client stop.
        return request_stop
    merged.extend(item for item in defaults if item not in merged)
    return merged


def _apply_effort_template_kwargs(proxied: dict[str, Any], effort: AppliedReasoningEffort | None) -> None:
    """Layer the declared template kwargs of the request's ``reasoning_effort`` over the merged kwargs."""
    if effort is None or not effort.chat_template_kwargs:
        return
    proxied["chat_template_kwargs"] = {**(proxied.get("chat_template_kwargs") or {}), **effort.chat_template_kwargs}


def _prepare_chat_body(
    body: dict[str, Any],
    *,
    config: Any,
    max_completion_tokens: int | None,
    max_tokens: int | None,
    seed: int | None,
) -> dict[str, Any]:
    proxied = dict(body)
    messages = body.get("messages")
    if isinstance(messages, list):
        proxied["messages"] = [
            {**message, "role": "system"}
            if isinstance(message, dict) and message.get("role") == "developer"
            else message
            for message in messages
        ]
    # SIE owns these edge-only identifiers; do not send unknown metadata into
    # the engine process.
    proxied.pop("safety_identifier", None)
    for field in _IGNORED_CHAT_FIELDS:
        proxied.pop(field, None)
    proxied.pop("schema_in_prompt", None)
    proxied.pop("include_reasoning", None)
    proxied.pop("reasoning_effort", None)
    proxied.pop("lora_adapter", None)
    if proxied.get("parallel_tool_calls") is None:
        proxied.pop("parallel_tool_calls", None)

    cap = config.tasks.generate.max_output_tokens
    requested_cap = max_completion_tokens if max_completion_tokens is not None else max_tokens
    if requested_cap is not None and requested_cap > cap:
        field = "max_completion_tokens" if max_completion_tokens is not None else "max_tokens"
        raise _bad_request(
            f"{field} ({requested_cap}) exceeds model cap ({cap})",
            param=field,
        )
    if max_completion_tokens is not None:
        proxied["max_completion_tokens"] = max_completion_tokens
        # Preferred field wins. Do not forward an ignored legacy value that
        # could exceed the cap or trigger version-specific child validation.
        proxied.pop("max_tokens", None)
        effective_cap = max_completion_tokens
    else:
        proxied.pop("max_completion_tokens", None)
        proxied["max_tokens"] = max_tokens if max_tokens is not None else cap
        effective_cap = proxied["max_tokens"]
    if seed is not None:
        proxied["seed"] = seed

    profile = config.resolve_profile("default")
    runtime = dict(profile.runtime)
    default_sampling = _effective_default_sampling(runtime, body)
    if isinstance(default_sampling, dict):
        for config_field, chat_field in _DEFAULT_SAMPLING_TO_CHAT_FIELD.items():
            if config_field in default_sampling and proxied.get(chat_field) is None:
                proxied[chat_field] = default_sampling[config_field]

    min_tokens = proxied.get("min_tokens")
    if isinstance(min_tokens, int) and not isinstance(min_tokens, bool) and min_tokens > effective_cap:
        if body.get("min_tokens") is not None:
            raise _bad_request(
                f"min_tokens ({min_tokens}) must not exceed the output cap ({effective_cap})",
                param="min_tokens",
            )
        # Profile minimums are soft defaults, matching GenerationAdapter.
        proxied["min_tokens"] = effective_cap

    configured_stops = runtime.get("stop_tokens")
    merged_stop = _merge_stops(body.get("stop"), configured_stops)
    if merged_stop is not None:
        proxied["stop"] = merged_stop

    request_template_kwargs = body.get("chat_template_kwargs")
    merged_template_kwargs = dict(request_template_kwargs or {})
    operator_template_kwargs = config.tasks.generate.chat_template_kwargs
    if isinstance(operator_template_kwargs, dict):
        # Match queued generation: operator YAML is authoritative on conflict.
        merged_template_kwargs.update(operator_template_kwargs)
    if merged_template_kwargs:
        proxied["chat_template_kwargs"] = merged_template_kwargs

    return proxied


_SYSTEM_ROLE_RENDERING: dict[tuple[str, str | None], bool] = {}


async def _template_renders_system_role(config: Any) -> bool:
    """Whether the model's chat template keeps a system message (cached per tokenizer)."""
    hf_id = getattr(config, "hf_id", None)
    source = hf_id or getattr(config, "weights_path", None)
    if not isinstance(source, str | Path):
        return True
    revision = getattr(config, "hf_revision", None) if hf_id else None
    key = (str(source), revision if isinstance(revision, str) else None)
    cached = _SYSTEM_ROLE_RENDERING.get(key)
    if cached is not None:
        return cached
    try:
        tokenizer = await asyncio.to_thread(_load_native_tokenizer_coalesced, key[0], key[1])
    except Exception:  # noqa: BLE001 - without a local template the child decides
        logger.info("no local tokenizer to probe the system role of %s; using a system message", key[0])
        return True
    supported = await asyncio.to_thread(renders_system_role, tokenizer.apply_chat_template)
    _SYSTEM_ROLE_RENDERING[key] = supported
    return supported


async def _messages_showing_response_format(body: dict[str, Any], config: Any, messages: list[Any]) -> list[Any]:
    """Write a ``json_schema`` response format into the messages the child renders.

    The child's grammar backend still constrains decoding; this lets the model
    read the schema too. ``schema_in_prompt: false`` (request) or
    ``adapter_options.runtime.schema_in_prompt: false`` (profile) turns it off.
    """
    grammar = json_schema_response_format(body.get("response_format"))
    section = response_format_section(grammar)
    if section is None or grammar is None or not isinstance(grammar.value, dict):
        return messages
    requested = body.get("schema_in_prompt")
    if requested is False or (requested is None and not profile_schema_in_prompt(config)):
        return messages
    if await asyncio.to_thread(schema_in_messages, messages, grammar.value):
        return messages
    system_role = starts_with_system_message(messages) or await _template_renders_system_role(config)
    return with_response_format(messages, section, system_role=system_role)


def _prepare_sglang_body(
    body: dict[str, Any],
    *,
    config: Any,
    adapter: SGLangGenerationAdapter,
    max_completion_tokens: int | None,
    max_tokens: int | None,
    seed: int | None,
) -> dict[str, Any]:
    # SGLang's chat endpoint parses Muse Glimmer's tool calls without constraining
    # them and ignores a regex sent alongside ``tool_choice``, so it would return a
    # plain answer to a request that requires a call. The queued route can force one.
    if adapter.reasoning_parser == "muse" and body.get("tool_choice") not in (None, "auto", "none"):
        raise _bad_request(
            "'tool_choice' must be 'auto' or 'none' on this route for this model, which cannot force a tool call",
            param="tool_choice",
            code="unsupported_field",
        )
    _reject_strict_tools(body)
    proxied = _prepare_chat_body(
        body,
        config=config,
        max_completion_tokens=max_completion_tokens,
        max_tokens=max_tokens,
        seed=seed,
    )
    proxied["model"] = adapter.served_model_name
    # The public contract is final-answer-only. Ask the child parser to split
    # reasoning from visible content, then strip that private field again on
    # both response paths below. Raw-tag fallback covers models with no parser.
    proxied["separate_reasoning"] = True
    proxied["stream_reasoning"] = True
    return proxied


def _prepare_mlx_body(
    body: dict[str, Any],
    *,
    config: Any,
    adapter: MLXGenerationAdapter,
    cap: int,
    max_completion_tokens: int | None,
    max_tokens: int | None,
    seed: int | None,
) -> dict[str, Any]:
    proxied = dict(body)
    proxied.pop("include_reasoning", None)
    proxied.pop("reasoning_effort", None)
    for field in _IGNORED_CHAT_FIELDS:
        proxied.pop(field, None)
    proxied["model"] = adapter.mlx_repo
    requested_cap = max_completion_tokens if max_completion_tokens is not None else max_tokens
    if requested_cap is not None and requested_cap > cap:
        field = "max_completion_tokens" if max_completion_tokens is not None else "max_tokens"
        raise _bad_request(
            f"{field} ({requested_cap}) exceeds model cap ({cap})",
            param=field,
        )
    proxied["max_tokens"] = requested_cap if requested_cap is not None else cap
    # mlx_lm versions used by the Mac bundle consume the legacy field.
    proxied.pop("max_completion_tokens", None)
    proxied.pop("parallel_tool_calls", None)
    if proxied.pop("tool_choice", None) == "none":
        proxied.pop("tools", None)
    if seed is not None:
        proxied["seed"] = seed

    profile = config.resolve_profile("default")
    runtime = dict(profile.runtime)
    default_sampling = runtime.get("default_sampling")
    if isinstance(default_sampling, dict):
        for config_field, chat_field in _DEFAULT_SAMPLING_TO_CHAT_FIELD.items():
            if (
                config_field in _MLX_DEFAULT_SAMPLING_FIELDS
                and config_field in default_sampling
                and proxied.get(chat_field) is None
            ):
                proxied[chat_field] = default_sampling[config_field]
    if isinstance(proxied.get("seed"), int) and not isinstance(proxied["seed"], bool):
        proxied["seed"] = normalize_mlx_seed(proxied["seed"])

    configured_stops = runtime.get("stop_tokens")
    merged_stop = _merge_stops(body.get("stop"), configured_stops)
    if merged_stop is not None:
        proxied["stop"] = merged_stop

    request_template_kwargs = body.get("chat_template_kwargs")
    merged_template_kwargs = dict(request_template_kwargs or {})
    operator_template_kwargs = config.tasks.generate.chat_template_kwargs
    if isinstance(operator_template_kwargs, dict):
        # Match queued generation: operator YAML is authoritative on conflict.
        merged_template_kwargs.update(operator_template_kwargs)
    if merged_template_kwargs:
        proxied["chat_template_kwargs"] = merged_template_kwargs
    return proxied


def _sanitize_chat_payload(
    payload: Any,
    *,
    requested_model: str,
    hide_thinking_blocks: bool,
    initial_inside_thinking: bool,
    reasoning_format: ReasoningFormat,
    states: dict[int, ThinkingBlockStripper] | None = None,
    held_contents: dict[int, list[str]] | None = None,
    terminal: bool,
    include_reasoning: bool = False,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("child chat response must be a JSON object")
    payload["model"] = requested_model
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return payload

    public_reasoning = include_reasoning and hide_thinking_blocks
    state_map = states if states is not None else {}
    held_map = held_contents if held_contents is not None else {}
    for position, choice in enumerate(choices):
        if not isinstance(choice, dict):
            continue
        choice_obj = cast("dict[str, Any]", choice)
        raw_index = choice_obj.get("index", position)
        index = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else position
        message = choice_obj.get("message")
        delta = choice_obj.get("delta")
        container = message if isinstance(message, dict) else delta if isinstance(delta, dict) else None
        if container is None:
            continue
        reasoning_content = container.pop("reasoning_content", None)
        reasoning = container.pop("reasoning", None)
        reasoning_was_present = (reasoning_content is not None and reasoning_content != "") or (
            reasoning is not None and reasoning != ""
        )
        if reasoning_was_present and "logprobs" in choice_obj:
            choice_obj["logprobs"] = None

        if not hide_thinking_blocks:
            continue
        raw_content = container.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        stripper = state_map.get(index)
        if stripper is None:
            if not content and not reasoning_was_present:
                continue
            stripper = state_map[index] = ThinkingBlockStripper(
                inside=initial_inside_thinking,
                reasoning_format=reasoning_format,
                keep_reasoning=public_reasoning,
            )
            if initial_inside_thinking and reasoning_was_present:
                held_map[index] = []
        is_terminal_choice = terminal or choice_obj.get("finish_reason") is not None
        text = content
        held = held_map.get(index)
        if held is not None:
            close = REASONING_CONTROL_TOKENS[reasoning_format][1]
            closes = close in "".join(held[1 - len(close) :]) + content
            if content:
                held.append(content)
            if closes or is_terminal_choice:
                del held_map[index]
                text = "".join(held)
                if not closes and choice_obj.get("finish_reason") in _ANSWER_FINISH_REASONS:
                    stripper = state_map[index] = ThinkingBlockStripper(
                        reasoning_format=reasoning_format, keep_reasoning=public_reasoning
                    )
            else:
                text = ""
        visible = stripper.feed(text) if text else ""
        if is_terminal_choice:
            visible += stripper.finish()
        if isinstance(raw_content, str) or visible:
            container["content"] = visible
        if visible != content and "logprobs" in choice_obj:
            choice_obj["logprobs"] = None
        if public_reasoning:
            captured = stripper.take_reasoning()
            parsed = next((value for value in (reasoning_content, reasoning) if isinstance(value, str) and value), "")
            exposed = parsed if captured == parsed else parsed + captured
            if exposed:
                container["reasoning_content"] = exposed
    return payload


async def _read_upstream_body(response: httpx.Response) -> bytes:
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(body) + len(chunk) > _MAX_CHAT_RESPONSE_BYTES:
            raise ValueError("upstream response exceeded the byte limit")
        body.extend(chunk)
    return bytes(body)


def _child_budget(config: Any, proxied: dict[str, Any], *, stream: bool) -> float | None:
    """Return the overall budget for one request to the generation child, if it has one.

    The child writes nothing while it generates a non-streaming answer, or
    while its own tool parser holds a streamed call's argument until that
    argument closes. Those requests are bounded by the generation's overall
    budget, as the other generation routes are; ``None`` keeps any other
    stream on the byte-gap bound that catches a wedged child.
    """
    holds_output = not stream or (bool(proxied.get("tools")) and proxied.get("tool_choice") != "none")
    overall = resolve_generation_timeouts(config, None).overall_s if holds_output else None
    return overall if overall is not None and overall > _PROXY_READ_TIMEOUT_S else None


def _child_timeout(budget: float | None) -> httpx.Timeout:
    if budget is None:
        return _PROXY_TIMEOUT
    return httpx.Timeout(connect=10.0, read=budget, write=10.0, pool=10.0)


def _generation_timeout_exception() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        detail={"code": "generation_timeout", "message": "generation timed out"},
    )


def _new_proxy_client() -> httpx.AsyncClient:
    # Ignore HTTP(S)_PROXY: even a loopback URL must connect directly to the
    # adapter-managed child rather than an operator-shell proxy. The client is
    # shared, so it must not carry cookies from one request to the next.
    return httpx.AsyncClient(
        timeout=_PROXY_TIMEOUT,
        trust_env=False,
        limits=_PROXY_LIMITS,
        cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=[])),
    )


def _proxy_client(app: Any) -> httpx.AsyncClient:
    """Return the app's pooled client for generation children, creating it on first use.

    Building a client per request costs milliseconds of event-loop time and a new
    connection to the child. Connections belong to the event loop that opened
    them, so a different running loop gets its own client.
    """
    loop = asyncio.get_running_loop()
    held: tuple[asyncio.AbstractEventLoop, httpx.AsyncClient] | None = getattr(app.state, _PROXY_CLIENT_STATE, None)
    if held is None or held[0] is not loop or held[1].is_closed:
        held = (loop, _new_proxy_client())
        setattr(app.state, _PROXY_CLIENT_STATE, held)
    return held[1]


async def close_proxy_client(app: Any) -> None:
    """Close the app's pooled generation-child client, if this loop opened one."""
    held: tuple[asyncio.AbstractEventLoop, httpx.AsyncClient] | None = getattr(app.state, _PROXY_CLIENT_STATE, None)
    if held is None:
        return
    setattr(app.state, _PROXY_CLIENT_STATE, None)
    if held[0] is asyncio.get_running_loop():
        await held[1].aclose()


async def _sanitize_sse_stream(
    response: httpx.Response,
    client: httpx.AsyncClient,
    *,
    requested_model: str,
    hide_thinking_blocks: bool,
    initial_inside_thinking: bool,
    reasoning_format: ReasoningFormat,
    slot: asyncio.Semaphore | None = None,
    owns_resources: bool = True,
    tool_call_limit: int | None = None,
    strict_grammar: GrammarSpec | None = None,
    include_reasoning: bool = False,
    deadline: float | None = None,
    grammar: GrammarSpec | None = None,
    grammar_backend: str | None = None,
) -> AsyncIterator[bytes]:
    states: dict[int, ThinkingBlockStripper] = {}
    held_contents: dict[int, list[str]] = {}
    strict_contents: dict[int, list[str]] = {}
    strict_tool_choices: set[int] = set()
    tool_calls: dict[int, set[object]] = {}
    buffered = bytearray()
    received = 0
    saw_done = False
    terminal_outcome_selected = False
    chunks = response.aiter_bytes()
    next_chunk: asyncio.Future[bytes | None] | None = None
    loop = asyncio.get_running_loop()
    try:
        while True:
            if deadline is not None and loop.time() >= deadline:
                logger.warning("generation child chat stream exceeded its generation budget")
                terminal_outcome_selected = True
                yield _upstream_error_event("generation timed out", code="generation_timeout")
                return
            next_chunk = next_chunk or asyncio.ensure_future(anext(chunks, None))
            wait_s = _SSE_KEEPALIVE_S if deadline is None else min(_SSE_KEEPALIVE_S, deadline - loop.time())
            done, _ = await asyncio.wait({next_chunk}, timeout=wait_s)
            if not done:
                if not saw_done:
                    yield _SSE_KEEPALIVE
                continue
            chunk = next_chunk.result()
            next_chunk = None
            if chunk is None:
                break
            received += len(chunk)
            if received > _MAX_CHAT_RESPONSE_BYTES:
                logger.error("generation child SSE exceeded %d bytes", _MAX_CHAT_RESPONSE_BYTES)
                terminal_outcome_selected = True
                yield _upstream_error_event("upstream response exceeded the byte limit")
                return
            buffered.extend(chunk)
            while True:
                newline_at = buffered.find(b"\n")
                if newline_at < 0:
                    break
                line = bytes(buffered[:newline_at]).removesuffix(b"\r")
                del buffered[: newline_at + 1]
                if not line.startswith(b"data:"):
                    yield line + b"\n"
                    continue
                data = line[len(b"data:") :].lstrip()
                if data == b"[DONE]":
                    saw_done = True
                    terminal_outcome_selected = True
                    yield b"data: [DONE]\n"
                    continue
                if not data:
                    yield line + b"\n"
                    continue
                parsed = json.loads(data)
                build_event = _grammar_build_event(parsed, grammar=grammar, grammar_backend=grammar_backend)
                if build_event is not None:
                    terminal_outcome_selected = True
                    yield build_event
                    return
                sanitized = _sanitize_chat_payload(
                    parsed,
                    requested_model=requested_model,
                    hide_thinking_blocks=hide_thinking_blocks,
                    initial_inside_thinking=initial_inside_thinking,
                    reasoning_format=reasoning_format,
                    states=states,
                    held_contents=held_contents,
                    terminal=False,
                    include_reasoning=include_reasoning,
                )
                if strict_grammar is not None:
                    violation = await _stream_strict_violation(
                        sanitized,
                        strict_grammar,
                        contents=strict_contents,
                        tool_choices=strict_tool_choices,
                    )
                    if violation is not None:
                        terminal_outcome_selected = True
                        yield _upstream_error_event(
                            violation,
                            code=MODEL_OUTPUT_PARSE_ERROR,
                            error_type="server_error",
                        )
                        return
                if tool_call_limit is not None:
                    excess = _excess_tool_call(sanitized, tool_call_limit, tool_calls)
                    if excess is not None:
                        terminal_outcome_selected = True
                        yield _upstream_error_event(excess)
                        return
                encoded = json.dumps(sanitized, separators=(",", ":"), ensure_ascii=False).encode()
                yield b"data: " + encoded + b"\n"

        if buffered:
            line = bytes(buffered).removesuffix(b"\r")
            if line.startswith(b"data:") and line[len(b"data:") :].lstrip() == b"[DONE]":
                saw_done = True
                terminal_outcome_selected = True
                yield b"data: [DONE]\n"
            elif line:
                raise ValueError("upstream SSE ended with an incomplete event")
        if not saw_done:
            logger.warning("generation child SSE ended without [DONE]")
            terminal_outcome_selected = True
            yield _upstream_error_event("upstream stream ended unexpectedly")
    except (httpx.HTTPError, UnicodeError, ValueError, json.JSONDecodeError):
        logger.warning("generation child chat proxy stream failed", exc_info=True)
        if not saw_done:
            terminal_outcome_selected = True
            yield _upstream_error_event()
    finally:
        if next_chunk is not None:
            next_chunk.cancel()
            await asyncio.wait({next_chunk})
            if not next_chunk.cancelled():
                next_chunk.exception()
        if owns_resources:
            try:
                await aclose_with_error_precedence(
                    response,
                    outcome_selected=terminal_outcome_selected,
                    context="generation child SSE response",
                )
            finally:
                try:
                    await aclose_with_error_precedence(
                        client,
                        outcome_selected=terminal_outcome_selected,
                        context="generation child SSE client",
                    )
                finally:
                    if slot is not None:
                        slot.release()


async def _stream_strict_violation(
    payload: dict[str, Any],
    grammar: GrammarSpec,
    *,
    contents: dict[int, list[str]],
    tool_choices: set[int],
) -> str | None:
    """Accumulate streamed choice content and verify each choice that stops."""
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return None
    completed: list[str] = []
    for position, choice in enumerate(choices):
        if not isinstance(choice, dict):
            continue
        choice_obj = cast("dict[str, Any]", choice)
        raw_index = choice_obj.get("index", position)
        index = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else position
        delta = choice_obj.get("delta")
        if isinstance(delta, dict):
            content = delta.get("content")
            if isinstance(content, str) and content:
                contents.setdefault(index, []).append(content)
            if delta.get("tool_calls"):
                tool_choices.add(index)
        if choice_obj.get("finish_reason") == "stop" and index not in tool_choices:
            completed.append("".join(contents.get(index, ())))
    return await _strict_output_violation(grammar, completed)


def _check_remote_chat_usage(payload: dict[str, Any], body: dict[str, Any], config: Any) -> None:
    usage = payload.get("usage")
    if usage is None:
        return  # The adapter requires exact usage before clean exhaustion.
    cap = body.get("max_completion_tokens", body.get("max_tokens"))
    choices = body.get("n") or 1
    prompt = usage["prompt_tokens"]
    completion = usage["completion_tokens"]
    context = config.tasks.generate.context_length
    if prompt > context or completion > min(cap, context - prompt) * choices:
        raise RemoteUpstreamError("upstream chat usage exceeded the configured token bounds")


def _check_remote_chat_tools(payload: dict[str, Any], body: dict[str, Any], calls: dict[int, dict[int, str]]) -> None:
    for choice in payload["choices"]:
        message = choice["delta"] if "delta" in choice else choice["message"]
        names = calls.setdefault(choice["index"], {})
        for position, tool in enumerate(message.get("tool_calls") or []):
            index = tool.get("index", position)
            names[index] = names.get(index, "") + tool.get("function", {}).get("name", "")
        _check_tools(names, body, finished=choice["finish_reason"] is not None)


async def _remote_chat_events(
    iterator: AsyncIterator[dict[str, Any]],
    *,
    body: dict[str, Any],
    requested_model: str,
    config: Any,
    adapter: GenerationAdapter,
    strict_grammar: GrammarSpec | None,
    include_reasoning: bool = False,
) -> AsyncIterator[bytes]:
    states: dict[int, ThinkingBlockStripper] = {}
    strict_contents: dict[int, list[str]] = {}
    strict_tool_choices: set[int] = set()
    calls: dict[int, dict[int, str]] = {}
    delivered = False
    received = 0
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    loop = asyncio.get_running_loop()
    quiet_until = 0.0
    pending: asyncio.Future[dict[str, Any] | None] | None = None
    try:
        while True:
            pending = pending or asyncio.ensure_future(anext(iterator, None))
            # Before the first event the response is not committed, so a
            # pre-output refusal can still become an HTTP error.
            wait_s = max(quiet_until - loop.time(), 0.0) if delivered else None
            done, _ = await asyncio.wait({pending}, timeout=wait_s)
            if not done:
                yield _SSE_KEEPALIVE
                quiet_until = loop.time() + _SSE_KEEPALIVE_S
                continue
            arrived, pending = pending, None
            payload = arrived.result()
            if payload is None:
                break
            _check_remote_chat_usage(payload, body, config)
            _check_remote_chat_tools(payload, body, calls)
            sanitized = _sanitize_chat_payload(
                payload,
                requested_model=requested_model,
                hide_thinking_blocks=thinking_blocks_must_be_hidden(config),
                initial_inside_thinking=False,
                reasoning_format=resolve_reasoning_format(config, adapter),
                states=states,
                terminal=False,
                include_reasoning=include_reasoning,
            )
            if strict_grammar is not None:
                violation = await _stream_strict_violation(
                    sanitized, strict_grammar, contents=strict_contents, tool_choices=strict_tool_choices
                )
                if violation is not None:
                    if not delivered:
                        raise HTTPException(
                            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail={"code": MODEL_OUTPUT_PARSE_ERROR, "message": violation},
                        )
                    yield _upstream_error_event(violation, code=MODEL_OUTPUT_PARSE_ERROR, error_type="server_error")
                    return
            if not include_usage:
                sanitized.pop("usage", None)
                if not sanitized["choices"]:
                    continue
            encoded = json.dumps(sanitized, separators=(",", ":"), ensure_ascii=False).encode()
            received += len(encoded)
            if received > _MAX_CHAT_RESPONSE_BYTES:
                raise RemoteUpstreamError("upstream chat response exceeded the byte limit")
            delivered = True
            yield b"data: " + encoded + b"\n\n"
            quiet_until = loop.time() + _SSE_KEEPALIVE_S
        yield b"data: [DONE]\n\n"
    except (RemoteUpstreamError, UpstreamUnavailableError, GenerationError, GenerationTimeoutError) as exc:
        if not delivered:
            raise
        logger.warning("remote chat for %s failed after output: %s", requested_model, exc)
        reason = "upstream_unavailable" if isinstance(exc, GenerationTimeoutError) else exc.upstream_reason
        yield (
            _upstream_error_event()
            if reason is None
            else _upstream_error_event(UPSTREAM_FAILURE_MESSAGES[reason], reason=reason)
        )
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.wait({pending})
            if not pending.cancelled():
                pending.exception()
        await aclose_with_error_precedence(iterator, outcome_selected=True, context="remote chat adapter")


def _remote_chat_accepts_images(config: Any) -> bool:
    """Whether remote chat forwards message images: a remote-backed model that declares image input."""
    return bool(config.remote_backed and config.inputs.image)


def _validate_remote_chat_media(messages: list[dict[str, Any]], *, images: bool) -> None:
    accepted = {"text", "input_text", "image_url", "input_image"} if images else {"text", "input_text"}
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(part.get("type") not in accepted for part in content):
            raise _bad_request(
                "remote chat does not support media messages", param="messages", code="unsupported_field"
            )


async def _check_remote_chat_images(messages: list[Any]) -> None:
    """Refuse an image part whose data URI does not decode as an image."""
    for index, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for position, part in enumerate(cast("list[dict[str, Any]]", content)):
            if part["type"] not in {"image_url", "input_image"}:
                continue
            image = part["image_url"]
            data, _ = _decode_data_uri_image(image.get("url") if isinstance(image, dict) else image)
            try:
                await asyncio.to_thread(decode_image, {"data": data})
            except InvalidMediaError:
                param = f"messages[{index}].content[{position}].image_url"
                raise _bad_request(f"'{param}' is not a decodable image", param=param) from None


def _remote_chat_messages(messages: list[Any]) -> list[Any]:
    """``messages`` with each validated image part in the OpenAI ``image_url`` shape."""
    normalized: list[Any] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] in {"image_url", "input_image"}:
                    image = part["image_url"]
                    url = image.get("url") if isinstance(image, dict) else image
                    part = {"type": "image_url", "image_url": {"url": url}}
                parts.append(part)
            message = {**message, "content": parts}
        normalized.append(message)
    return normalized


async def _remote_chat_response(
    adapter: GenerationAdapter,
    body: dict[str, Any],
    *,
    requested_model: str,
    config: Any,
    stream: bool,
    headers: dict[str, str],
    strict_grammar: GrammarSpec | None,
    include_reasoning: bool = False,
) -> Response:
    try:
        rendered = await prepare_rendered_chat(
            adapter,
            body,
            config=config,
            requested_model=requested_model,
            max_response_bytes=_MAX_CHAT_RESPONSE_BYTES,
            include_reasoning=include_reasoning,
        )
        if stream:
            iterator = _remote_chat_events(
                rendered
                if rendered is not None
                else adapter.chat_completion_stream(
                    body,
                    requested_model=requested_model,
                    max_response_bytes=_MAX_CHAT_RESPONSE_BYTES,
                    keep_reasoning=include_reasoning,
                ),
                body=body,
                requested_model=requested_model,
                config=config,
                adapter=adapter,
                strict_grammar=strict_grammar,
                include_reasoning=include_reasoning,
            )
            # Decide a pre-output refusal before committing the HTTP 200.
            return await prefetched_sse_response(
                iterator, headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **headers}
            )
        payload = (
            await collect_rendered_chat(rendered)
            if rendered is not None
            else await adapter.chat_completion(
                body,
                requested_model=requested_model,
                max_response_bytes=_MAX_CHAT_RESPONSE_BYTES,
                keep_reasoning=include_reasoning,
            )
        )
        _check_remote_chat_usage(payload, body, config)
        _check_remote_chat_tools(payload, body, {})
        payload = _sanitize_chat_payload(
            payload,
            requested_model=requested_model,
            hide_thinking_blocks=thinking_blocks_must_be_hidden(config),
            initial_inside_thinking=False,
            reasoning_format=resolve_reasoning_format(config, adapter),
            terminal=True,
            include_reasoning=include_reasoning,
        )
        if len(json.dumps(payload, ensure_ascii=False).encode()) > _MAX_CHAT_RESPONSE_BYTES:
            raise RemoteUpstreamError("upstream chat response exceeded the byte limit")
        if strict_grammar is not None:
            violation = await _strict_output_violation(strict_grammar, _completed_choice_contents(payload))
            if violation is not None:
                return _strict_output_error_response(violation)
        return JSONResponse(content=payload, headers=headers)
    except GenerationUpstreamError as exc:
        return _upstream_error_response(UPSTREAM_FAILURE_MESSAGES[exc.upstream_reason], reason=exc.upstream_reason)
    except GenerationError as exc:
        raise _generation_http_exception(exc) from exc
    except GenerationTimeoutError:
        raise HTTPException(
            status_code=504,
            detail={
                "code": "generation_timeout",
                "message": "remote generation timed out",
                "reason": "upstream_unavailable",
            },
        ) from None
    except UpstreamUnavailableError as exc:
        logger.warning("remote chat for %s failed: %s", requested_model, exc)
        if isinstance(exc, UpstreamRefusedError) and exc.rate_limited:
            limited = _generation_http_exception(generation_error(exc))
            limited.headers = {**(limited.headers or {}), SERVED_BY_HEADER: "remote", UPSTREAM_HEADER: exc.upstream}
            raise limited from exc
        unavailable = upstream_unavailable_exception(exc, requested_model)
        cast("dict[str, Any]", unavailable.detail)["reason"] = exc.upstream_reason
        raise unavailable from exc
    except (InputTooLongError, InvalidInputError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": ErrorCode.INPUT_TOO_LONG.value if isinstance(exc, InputTooLongError) else "invalid_request",
                "message": "the upstream refused the chat input",
            },
        ) from exc
    except RemoteServingDisabledError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": ErrorCode.QUEUE_FULL.value, "message": "remote serving is unavailable"},
            headers={"Retry-After": "1"},
        ) from exc
    except RemoteUpstreamError as exc:
        logger.warning("remote chat for %s failed: %s", requested_model, exc)
        return _upstream_error_response(UPSTREAM_FAILURE_MESSAGES[exc.upstream_reason], reason=exc.upstream_reason)


# -- /v1/chat/completions (managed child or remote generation adapter) -------


@router.post(
    "/chat/completions",
    response_model=None,
    responses={
        429: {
            "description": "A remote upstream's request rate or concurrency cap is reached; retry after Retry-After",
            "model": OpenAIGenerationErrorResponse,
        },
        500: {"description": "Generation failed", "model": OpenAIGenerationErrorResponse},
        502: {"description": "A remote upstream failed the request", "model": OpenAIGenerationErrorResponse},
        503: {"description": "Model loading or temporarily unavailable", "model": OpenAIGenerationErrorResponse},
        504: {"description": "Remote generation timed out", "model": OpenAIGenerationErrorResponse},
    },
)
async def chat_completions(
    http_request: Request,
    x_machine_profile: Annotated[str | None, Header(alias="X-SIE-MACHINE-PROFILE")] = None,
) -> Response | StreamingResponse:
    """OpenAI-compatible chat completions through the loaded generation child.

    MLX remains the non-CUDA backend. CUDA profiles proxy to the exact SGLang
    subprocess the registry loaded for the requested model/profile. The child
    URL and served model name always come from that adapter, never the body.

    Errors are emitted as top-level OpenAI ``{"error": {...}}`` envelopes
    (never FastAPI's ``{"detail": ...}`` wrapper), matching ``/v1/completions``.
    """
    return await serve_chat_completions(http_request, x_machine_profile)


async def serve_chat_completions(
    http_request: Request,
    x_machine_profile: str | None,
    body: dict[str, Any] | None = None,
) -> Response | StreamingResponse:
    """Answer a chat completions request exactly as ``/v1/chat/completions`` does.

    ``body`` is the chat request to serve in place of the request's own body,
    for a route that translates its request onto this one in process.
    """
    async with AsyncExitStack() as lifetime:
        try:
            response = await _chat_completions(http_request, x_machine_profile, lifetime, body)
            if isinstance(response, JSONResponse) and response.status_code >= status.HTTP_400_BAD_REQUEST:
                payload = json.loads(bytes(response.body))
                code = payload.get("error", {}).get("code")
                refusal = fallback_refusal(http_request, response.status_code, code)
                if refusal is not None:
                    return openai_error_response(refusal)
            if isinstance(response, StreamingResponse):
                return LeasedStreamingResponse(response, lifetime.pop_all())
            return response
        except HTTPException as exc:
            return openai_error_response(fallback_refusal(http_request, exc.status_code, error_code(exc)) or exc)


async def _chat_completions(
    http_request: Request,
    x_machine_profile: str | None,
    lifetime: AsyncExitStack,
    chat_body: dict[str, Any] | None = None,
) -> Response | StreamingResponse:
    validate_machine_profile_header(x_machine_profile)

    body = await _read_json_body(http_request) if chat_body is None else chat_body

    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise _bad_request("'model' must be a non-empty string", param="model")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise _bad_request("'messages' must be a non-empty array", param="messages")
    if len(messages) > _MAX_CHAT_MESSAGES:
        raise _bad_request(
            f"'messages' exceeds the maximum of {_MAX_CHAT_MESSAGES} per request",
            param="messages",
        )
    _validate_chat_messages(messages)
    videos = _validate_chat_message_media(messages)
    chat_template_kwargs = body.get("chat_template_kwargs")
    if chat_template_kwargs is not None and not isinstance(chat_template_kwargs, dict):
        raise _bad_request("'chat_template_kwargs' must be an object", param="chat_template_kwargs")
    if isinstance(chat_template_kwargs, dict):
        try:
            validate_chat_template_kwargs(chat_template_kwargs)
        except ValueError as exc:
            code = "unsupported_field" if str(exc).startswith("unsupported ") else "invalid_request"
            raise _bad_request(str(exc), param="chat_template_kwargs", code=code) from exc
    stream_opt = body.get("stream")
    if stream_opt is not None and not isinstance(stream_opt, bool):
        raise _bad_request("'stream' must be a boolean", param="stream")
    max_completion_tokens = _validate_optional_positive_int(body, "max_completion_tokens")
    max_tokens = _validate_optional_positive_int(body, "max_tokens")
    seed = _validate_chat_seed(body.get("seed"))

    registry = http_request.app.state.registry
    device = registry.device
    requested_key = denormalize_model_id(model)
    registry_key = requested_key
    constrained = _response_format_constrains_decoding(body.get("response_format"))
    # A forced tool_choice or a strict tool compiles a grammar too.
    constrained_decoding = constrained or tools_require_grammar(body.get("tools"), body.get("tool_choice"))
    if constrained_decoding:
        try:
            registry_key = resolve_grammar_serving_model(registry, registry_key)
        except GenerationUnsupportedFieldError as exc:
            param = "response_format" if constrained else "tools"
            raise _bad_request(str(exc), param=param, code="unsupported_field") from exc
    strict_grammar = _strict_response_format_grammar(body.get("response_format"))
    if strict_grammar is not None and (keyword := unverifiable_schema_keyword(strict_grammar.value)) is not None:
        raise _bad_request(
            f"'{keyword}' is not supported in a strict response_format schema",
            param="response_format",
            code="unsupported_field",
        )

    with tracer.start_as_current_span("chat_completions") as span:
        span.set_attribute("model", model)
        ModelStateChecker(registry, registry_key, span).check_exists()

        # Validate capability and all CUDA edge fields before a model download.
        config = registry.get_config(registry_key)
        lora = validate_generation_lora(config, body.get("lora_adapter"))
        gen_task = getattr(config.tasks, "generate", None)
        if gen_task is None:
            raise _bad_request(
                f"Model '{model}' does not support generation (no generate task). Use a generation model."
            )
        streaming_supported = getattr(getattr(gen_task, "capabilities", None), "streaming", True)
        if bool(stream_opt) and not streaming_supported:
            raise _bad_request(
                f"Model '{model}' does not support streaming generation",
                param="stream",
                code="unsupported_field",
            )
        if body.get("tools") is not None and not gen_task.capabilities.tools:
            raise _bad_request(
                f"Model '{model}' does not support tool calling", param="tools", code="unsupported_field"
            )
        try:
            reasoning_effort = parse_reasoning_effort(body.get("reasoning_effort"))
            apply_reasoning_effort(config, reasoning_effort, model=model, grammar=constrained_decoding)
        except (GenerationInvalidRequestError, GenerationUnsupportedFieldError) as exc:
            code = "unsupported_field" if isinstance(exc, GenerationUnsupportedFieldError) else None
            raise _bad_request(str(exc), param=exc.param, code=code) from exc
        adapter_chat = _adapter_answers_chat(config)
        if _has_image_parts(messages) and not (
            (config.inputs.image and str(device).startswith("cuda") and not adapter_chat)
            or (adapter_chat and _remote_chat_accepts_images(config))
        ):
            raise _bad_request(
                f"Model '{model}' does not support image input", param="messages", code="unsupported_field"
            )
        if videos:
            if not (config.inputs.video and str(device).startswith("cuda")):
                raise _bad_request(
                    f"Model '{model}' does not accept video input on this device",
                    param="messages",
                    code="unsupported_field",
                )
            # The child decodes video on its event loop; bound that work here.
            await asyncio.to_thread(_probe_chat_videos, videos)
        if str(device).startswith("cuda") or adapter_chat:
            _validate_cuda_chat_body(body)
        else:
            _validate_mlx_chat_body(body)
        options = body.get("stream_options")
        if options is not None and (
            not isinstance(options, dict)
            or bool(options.keys() - {"include_usage"})
            or ("include_usage" in options and not isinstance(options["include_usage"], bool))
        ):
            raise _bad_request("'stream_options' must contain only boolean 'include_usage'", param="stream_options")
        if adapter_chat:
            _validate_remote_chat_media(messages, images=_remote_chat_accepts_images(config))
            if _remote_chat_accepts_images(config):
                await _check_remote_chat_images(messages)

        # Normalize and reject client errors before the bridge owns a local
        # refusal; otherwise a caller error could be rewritten as that refusal.
        prepared_chat = _prepare_chat_body(
            body, config=config, max_completion_tokens=max_completion_tokens, max_tokens=max_tokens, seed=seed
        )
        include_reasoning = body.get("include_reasoning") is True

        route = await route_request(http_request, requested_key, span, serving_key=registry_key)

        adapter = registry.get(route.key)
        registry.touch_lru(route.key)
        await ensure_generation_lora(registry, route.key, lora, n=body.get("n"))
        route_config = registry.get_config(route.key)
        try:
            effort = apply_reasoning_effort(route_config, reasoning_effort, model=model, grammar=constrained_decoding)
        except GenerationUnsupportedFieldError as exc:
            raise _bad_request(str(exc), param=exc.param, code="unsupported_field") from exc
        if _adapter_answers_chat(route_config) and isinstance(adapter, GenerationAdapter):
            _validate_remote_chat_media(messages, images=_remote_chat_accepts_images(route_config))
            try:
                refuse_buffered_reasoning_logprobs(
                    adapter, route_config, logprobs=body.get("logprobs") is True, stream=bool(stream_opt)
                )
            except GenerationUnsupportedFieldError as exc:
                raise _bad_request(str(exc), param=exc.param, code="unsupported_field") from exc
            upstream_effort = (
                {"reasoning_effort": effort.upstream} if effort is not None and effort.upstream is not None else {}
            )
            return await _remote_chat_response(
                adapter,
                {**prepared_chat, "messages": _remote_chat_messages(prepared_chat["messages"]), **upstream_effort},
                requested_model=model,
                config=config,
                stream=bool(stream_opt),
                headers=route.headers(),
                strict_grammar=strict_grammar,
                include_reasoning=include_reasoning,
            )
        slot: asyncio.Semaphore | None = None
        reasoning_parser: str | None = None
        tool_call_limit: int | None = None
        grammar = _chat_grammar(body)
        grammar_backend: str | None = None
        if isinstance(adapter, MLXGenerationAdapter) and not str(device).startswith("cuda"):
            if adapter.mlx_repo is None:
                raise _unsupported_chat(model, device)
            server_url = adapter.server_url
            proxied = _prepare_mlx_body(
                body,
                config=config,
                adapter=adapter,
                cap=gen_task.max_output_tokens,
                max_completion_tokens=max_completion_tokens,
                max_tokens=max_tokens,
                seed=seed,
            )
            _apply_effort_template_kwargs(proxied, effort)
            try:
                await adapter.check_chat_window(proxied, requested_model=model)
            except GenerationInputTooLongError as exc:
                raise _generation_http_exception(exc, registry) from exc
            tool_call_limit = _mlx_tool_call_limit(body, proxied)
            slot = adapter.generation_slot()
        elif isinstance(adapter, SGLangGenerationAdapter) and str(device).startswith("cuda"):
            server_url = adapter.server_url
            reasoning_parser = adapter.reasoning_parser
            grammar_backend = adapter.grammar_backend
            proxied = _prepare_sglang_body(
                body,
                config=config,
                adapter=adapter,
                max_completion_tokens=max_completion_tokens,
                max_tokens=max_tokens,
                seed=seed,
            )
            _apply_effort_template_kwargs(proxied, effort)
            proxied["messages"] = await _messages_showing_response_format(body, config, proxied["messages"])
        else:
            raise _unsupported_chat(model, device)

        try:
            url = _validated_child_chat_url(server_url)
        except ValueError:
            logger.exception("generation adapter exposed an unsafe or missing child URL")
            return _upstream_error_response("generation child is unavailable")

        stream = bool(stream_opt)  # validated above (bool or None)
        hide_thinking_blocks = thinking_blocks_must_be_hidden(config)
        reasoning_format = resolve_reasoning_format(config, adapter)
        configured_template_kwargs = gen_task.chat_template_kwargs
        thinking_enabled = (
            isinstance(configured_template_kwargs, dict) and configured_template_kwargs.get("enable_thinking") is True
        )
        # A parser returns final content separately from reasoning_content. A
        # parser-less Qwen template may seed <think> in the prompt, so its first
        # generated byte is already private reasoning and only </think> appears
        # in output.
        initial_inside_thinking = hide_thinking_blocks and thinking_enabled and reasoning_parser is None

        if lora is not None:
            if not isinstance(adapter, SGLangGenerationAdapter):
                raise _bad_request("This chat backend does not support LoRA selection", param="lora_adapter")
            try:
                engine_name = lifetime.enter_context(adapter.lora_request(lora, n=body.get("n")))
            except GenerationError as exc:
                raise _generation_http_exception(exc, registry) from exc
            # The child accepts a backend LoRA name, never a client-supplied path.
            proxied["lora_path"] = engine_name

        if stream:
            if slot is not None:
                await slot.acquire()
                lifetime.callback(slot.release)
            client = _proxy_client(http_request.app)
            budget = _child_budget(config, proxied, stream=True)
            deadline = None if budget is None else asyncio.get_running_loop().time() + budget
            try:
                upstream_request = client.build_request("POST", url, json=proxied, timeout=_child_timeout(budget))
                upstream = await client.send(upstream_request, stream=True)
            except httpx.HTTPError:
                logger.warning("generation child chat stream connection failed", exc_info=True)
                return _upstream_error_response("generation child is unavailable")
            lifetime.push_async_callback(
                aclose_with_error_precedence,
                upstream,
                outcome_selected=True,
                context="generation child SSE response",
            )
            if upstream.status_code != status.HTTP_200_OK:
                error_body = b""
                try:
                    error_body = await _read_upstream_body(upstream)
                except (httpx.HTTPError, ValueError):
                    # Never log child validation details because they can
                    # include user input.
                    pass
                _raise_for_child_refusal(
                    upstream.status_code,
                    error_body,
                    requested_model=model,
                    grammar=grammar,
                    grammar_backend=grammar_backend,
                )
                logger.error("generation child chat error status=%d", upstream.status_code)
                return _upstream_error_response(
                    response_status=_translated_upstream_status(upstream.status_code),
                )
            content_type = upstream.headers.get("content-type", "").partition(";")[0].strip().lower()
            if content_type != "text/event-stream":
                try:
                    await _read_upstream_body(upstream)
                except (httpx.HTTPError, ValueError):
                    # Drain only for connection reuse and bounded cleanup; the
                    # unexpected response body is intentionally discarded.
                    pass
                logger.error("generation child returned non-SSE content for a streaming request")
                return _upstream_error_response("generation child returned an invalid streaming response")
            return StreamingResponse(
                _sanitize_sse_stream(
                    upstream,
                    client,
                    requested_model=model,
                    hide_thinking_blocks=hide_thinking_blocks,
                    initial_inside_thinking=initial_inside_thinking,
                    reasoning_format=reasoning_format,
                    owns_resources=False,
                    tool_call_limit=tool_call_limit,
                    strict_grammar=strict_grammar,
                    include_reasoning=include_reasoning,
                    deadline=deadline,
                    grammar=grammar,
                    grammar_backend=grammar_backend,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **route.headers()},
            )

        if slot is not None:
            await slot.acquire()
        budget = _child_budget(config, proxied, stream=False)
        client = _proxy_client(http_request.app)
        try:
            async with (
                asyncio.timeout(budget),
                client.stream("POST", url, json=proxied, timeout=_child_timeout(budget)) as upstream,
            ):
                raw = await _read_upstream_body(upstream)
                upstream_status = upstream.status_code
        except httpx.HTTPError:
            logger.warning("generation child chat request failed", exc_info=True)
            return _upstream_error_response("generation child is unavailable")
        except TimeoutError:
            logger.warning("generation child chat request exceeded its generation budget")
            raise _generation_timeout_exception() from None
        except ValueError:
            logger.error("generation child chat response exceeded its byte limit")
            return _upstream_error_response("upstream response exceeded the byte limit")
        finally:
            if slot is not None:
                slot.release()

        if upstream_status != status.HTTP_200_OK:
            _raise_for_child_refusal(
                upstream_status, raw, requested_model=model, grammar=grammar, grammar_backend=grammar_backend
            )
            logger.error("generation child chat error status=%d", upstream_status)
            return _upstream_error_response(
                response_status=_translated_upstream_status(upstream_status),
            )
        try:
            payload = _sanitize_chat_payload(
                json.loads(raw),
                requested_model=model,
                hide_thinking_blocks=hide_thinking_blocks,
                initial_inside_thinking=initial_inside_thinking,
                reasoning_format=reasoning_format,
                terminal=True,
                include_reasoning=include_reasoning,
            )
        except (ValueError, TypeError, json.JSONDecodeError):
            logger.warning("generation child returned an invalid chat response", exc_info=True)
            return _upstream_error_response("generation child returned an invalid response")
        if strict_grammar is not None:
            violation = await _strict_output_violation(strict_grammar, _completed_choice_contents(payload))
            if violation is not None:
                return _strict_output_error_response(violation)
        if tool_call_limit is not None and (excess := _excess_tool_call(payload, tool_call_limit, {})) is not None:
            return _upstream_error_response(excess)
        return JSONResponse(content=payload, headers=route.headers())


# -- /v1/rerank (Cohere/OpenAI shape over the score adapter) -----------------


@router.post("/rerank", response_model=None)
async def rerank(
    http_request: Request,
    x_machine_profile: Annotated[str | None, Header(alias="X-SIE-MACHINE-PROFILE")] = None,
) -> JSONResponse:
    """Cohere/OpenAI-style reranking backed by the in-process score adapter.

    Request: ``{model, query, documents: [str], top_n?, return_documents?}``.
    Response: ``{model, results: [{index, relevance_score, document?}], usage?}``
    sorted by descending relevance. ``usage`` is omitted when the score output
    carries no counts, as on ``/v1/score``.

    Errors are emitted as top-level OpenAI ``{"error": {...}}`` envelopes
    (never FastAPI's ``{"detail": ...}`` wrapper), matching ``/v1/completions``.
    """
    try:
        return await _rerank(http_request, x_machine_profile)
    except HTTPException as exc:
        return openai_error_response(fallback_refusal(http_request, exc.status_code, error_code(exc)) or exc)


async def _rerank(
    http_request: Request,
    x_machine_profile: str | None,
) -> JSONResponse:
    validate_machine_profile_header(x_machine_profile)

    body = await _read_json_body(http_request)
    allowed_fields = {"model", "query", "documents", "top_n", "return_documents", "options"}
    unknown_fields = body.keys() - allowed_fields
    if unknown_fields:
        unknown = sorted(unknown_fields)[0][:_MAX_ECHO_CHARS]
        raise _bad_request(f"field '{unknown}' is not supported", param=unknown)

    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise _bad_request("'model' must be a non-empty string", param="model")
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        raise _bad_request("'query' must be a non-empty string", param="query")
    documents = body.get("documents")
    if not isinstance(documents, list) or not documents or not all(isinstance(d, str) and d.strip() for d in documents):
        raise _bad_request("'documents' must be a non-empty array of strings", param="documents")
    if len(documents) > _MAX_RERANK_DOCS:
        raise _bad_request(f"'documents' exceeds the maximum of {_MAX_RERANK_DOCS} per request", param="documents")
    top_n = body.get("top_n")
    if top_n is not None and (isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0):
        raise _bad_request("'top_n' must be a positive integer", param="top_n")
    return_documents = body.get("return_documents", False)
    if not isinstance(return_documents, bool):
        raise _bad_request("'return_documents' must be a boolean", param="return_documents")
    query_item = Item(text=query)
    doc_items = [Item(id=str(i), text=str(doc)) for i, doc in enumerate(documents)]
    if error := item_size_error(query_item, "query"):
        raise _bad_request(error, param="query")
    for index, doc_item in enumerate(doc_items):
        if error := item_size_error(doc_item, f"documents[{index}]"):
            raise _bad_request(error, param="documents")

    registry = http_request.app.state.registry
    registry_key = denormalize_model_id(model)

    with tracer.start_as_current_span("rerank") as span:
        span.set_attribute("model", model)
        span.set_attribute("batch_size", len(documents))
        ModelStateChecker(registry, registry_key, span).check_exists()

        config = registry.get_config(registry_key)
        if config.tasks.score is None:
            raise _bad_request(
                f"Model '{model}' does not support reranking (no score task). Use a reranker model.",
            )

        options_raw = body.get("options")
        if options_raw is not None and not isinstance(options_raw, dict):
            raise _bad_request("'options' must be an object", param="options")
        options = resolve_runtime_options(config, options_raw, span)
        instruction = options.get("instruction")
        route = await route_request(
            http_request,
            registry_key,
            span,
            profile=options_raw.get("profile") if options_raw else None,
            queued_items=len(doc_items),
            request_options=options_raw,
        )

        timing = RequestTiming()
        timing.start_tokenization()
        prepared_items = build_score_prepared_items(query_item, doc_items)
        timing.end_tokenization()
        worker = await registry.start_worker(route.key)
        future = await worker.submit_score(
            prepared_items=prepared_items,
            query=query_item,
            items=doc_items,
            instruction=instruction,
            options=options,
            timing=timing,
        )
        try:
            worker_result = await future
        except UpstreamUnavailableError as exc:
            logger.warning("rerank for %s was not served by its upstream: %s", model, exc)
            span.set_attribute("error", f"upstream_{exc.kind}")
            raise upstream_unavailable_exception(exc, model) from exc
        except (InputTooLongError, InvalidInputError) as exc:
            too_long = isinstance(exc, InputTooLongError)
            span.set_attribute("error", "input_too_long" if too_long else "invalid_input")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": ErrorCode.INPUT_TOO_LONG.value if too_long else "invalid_request",
                    "message": str(exc),
                },
            ) from exc
        except Exception as exc:
            logger.warning("rerank failed for %s", model, exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "inference_error", "message": "internal error during reranking"},
            ) from exc

        score_output: ScoreOutput = worker_result.output
        scores = [float(score_output.scores[i]) for i in range(score_output.batch_size)]
        # Fail closed on non-finite (NaN/inf) model output before serialization;
        # the HTTPException is re-emitted as the OpenAI error envelope by rerank().
        ensure_finite_scores(scores, model)
        usage = score_usage_from_output(score_output)

    ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
    if top_n is not None:
        ranked = ranked[:top_n]
    results: list[dict[str, Any]] = []
    for index, score in ranked:
        entry: dict[str, Any] = {"index": index, "relevance_score": score}
        if return_documents:
            entry["document"] = {"text": documents[index]}
        results.append(entry)

    content: dict[str, Any] = {"model": getattr(config, "name", None) or registry_key, "results": results}
    if usage is not None:
        content["usage"] = usage
    return JSONResponse(content=content, headers=route.headers())
