"""SGLang adapter for autoregressive text generation.

Sibling of :class:`SGLangEmbeddingAdapter` — same subprocess machinery
(via :mod:`sie_server.adapters.sglang._server`), but launches
``sglang.launch_server`` *without* ``--is-embedding`` and exposes
:meth:`generate` against SGLang's ``/generate`` HTTP endpoint.

Streaming async-iterator contract. The adapter opens an HTTP
streaming connection (``stream: true``) to SGLang's ``/generate`` endpoint,
parses SSE chunks, and yields :class:`GenerationChunk` objects. The terminal
chunk carries ``finish_reason`` plus prompt/completion token counts.

Cancellation: dropping the async iterator (``aclose()``) closes the upstream
HTTP connection, which SGLang treats as a cancel signal. A best-effort
``/abort_request`` POST is also issued when the request carries an
``rid`` so SGLang can free GPU work promptly.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import json
import logging
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

import httpx
import meteorjson

from sie_server.adapters._generation_base import (
    REASONING_CONTROL_TOKENS,
    FinishReason,
    GenerationAdapter,
    GenerationChunk,
    GenerationError,
    GenerationInputTooLongError,
    GenerationInvalidRequestError,
    GenerationPreflightResult,
    GenerationResult,
    GenerationUnsupportedFieldError,
    ReasoningFormat,
    reasoning_expected_after_prompt,
    reasoning_starts_in_prompt,
    resolve_reasoning_format,
)
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ERR_NOT_LOADED, ComputePrecision
from sie_server.adapters.sglang import _server
from sie_server.adapters.sglang._compat.sie_thinking_budget import PARAM as THINKING_BUDGET_PARAM
from sie_server.adapters.sglang._compat.sie_thinking_budget import PROCESSOR_REFERENCE as THINKING_BUDGET_PROCESSOR
from sie_server.adapters.sglang._lora import SGLangLoraManager, SGLangLoraMixin, leased_generation
from sie_server.adapters.sglang._memory import SGLangMemoryBudget
from sie_server.adapters.sglang._window import window_refusal_message
from sie_server.observability.generation_diagnostics import GenerationStreamTimer
from sie_server.types.grammar import (
    OUTLINES_JSON_SCHEMA_TYPE_DIAGNOSTIC,
    OUTLINES_JSON_SCHEMA_TYPE_MESSAGE,
    GrammarSpec,
)
from sie_server.types.inputs import ImageInput, VideoInput, image_data_uri, media_bytes

logger = logging.getLogger(__name__)

# Pixels per visual token for the Qwen3.x vision encoders SGLang serves here: a
# 16-pixel patch merged 2x2, so one token covers 32x32 pixels.
_MERGED_PATCH_PIXELS = 32 * 32

# HTTP timeout knobs for /generate. The worker-side admission/cancel layer is
# the source of truth for total request lifetime, so the streaming read timeout
# is disabled by default (``read=None`` — keep reading as long as bytes arrive).
# Connect/write/pool stay bounded so we fail fast on a wedged subprocess. Set
# ``SIE_SGLANG_GENERATE_READ_TIMEOUT_S`` (float) to re-enable a wall-clock cap.
_GENERATE_CONNECT_TIMEOUT_S = float(os.environ.get("SIE_SGLANG_GENERATE_CONNECT_TIMEOUT_S", "10"))
_GENERATE_WRITE_TIMEOUT_S = float(os.environ.get("SIE_SGLANG_GENERATE_WRITE_TIMEOUT_S", "10"))
_GENERATE_POOL_TIMEOUT_S = float(os.environ.get("SIE_SGLANG_GENERATE_POOL_TIMEOUT_S", "10"))

# Wall-clock cap for the best-effort ``/abort_request`` POST issued when a
# generation is cancelled. Deliberately shorter than the streaming
# processor's 2s ``aclose()`` teardown cap (see ``_abort_tasks`` docstring
# in :class:`SGLangGenerationAdapter`) so the abort runs to completion as
# an independent background task instead of being cut off by the teardown
# wait_for. Override via ``SIE_SGLANG_ABORT_REQUEST_TIMEOUT_S``.
_ABORT_REQUEST_TIMEOUT_S = float(os.environ.get("SIE_SGLANG_ABORT_REQUEST_TIMEOUT_S", "1.5"))

# How many leading token POSITIONS to scan for the guard's Yes/No verdict
# distribution. A guard's verdict usually sits at position 0, but a leading
# whitespace/punctuation/preamble token can push it back a slot — so we scan
# the first few positions for the first one that carries a Yes/No top_logprobs
# distribution. The first-three-position scan keeps serving aligned with the
# evaluation convention for locating the verdict.
_GUARD_VERDICT_SCAN_POSITIONS = 3

_GUARD_NEEDS_CHAT_MESSAGE = (
    "this guard model judges a conversation, not plain text: send 'messages' to /v1/chat/completions, "
    "or a prompt already rendered with the model's chat template"
)

# FlashInfer builds its sampling kernels on the first request that samples, and
# the engine serves nothing until the build ends. SGLang's startup warmup is
# greedy, so only a sampled request moves that build ahead of readiness.
_SAMPLING_WARMUP_BODY: dict[str, Any] = {
    "text": "Hello",
    "sampling_params": {"max_new_tokens": 1, "temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "stream": False,
}


def _resolve_read_timeout() -> float | None:
    raw = os.environ.get("SIE_SGLANG_GENERATE_READ_TIMEOUT_S")
    if raw is None or raw.strip() == "":
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


_GENERATE_READ_TIMEOUT_S: float | None = _resolve_read_timeout()


def _resolve_profile_read_timeout(declared: float | None, *, tensor_parallel_size: int) -> float | None:
    """Return the streaming read cap for one adapter instance.

    Args:
        declared: The profile's own value, or None to inherit the module
            default.
        tensor_parallel_size: Declared width. Above one a finite cap is
            required rather than optional.

    Raises:
        ValueError: If the declared value is not a positive finite number, or
            if a width above one is left without a cap. A stalled collective
            emits no bytes and raises nothing, so an unbounded read on a
            multi-accelerator load is a request that never ends and a group of
            accelerators that is never freed.
    """
    if declared is not None:
        if isinstance(declared, bool) or not isinstance(declared, (int, float)):
            msg = f"request_read_timeout_s must be a number, got {declared!r}"
            raise ValueError(msg)
        if not math.isfinite(declared) or declared <= 0:
            msg = f"request_read_timeout_s must be a finite number greater than zero, got {declared!r}"
            raise ValueError(msg)
        return float(declared)
    effective = _GENERATE_READ_TIMEOUT_S
    if tensor_parallel_size > 1 and effective is None:
        msg = (
            f"a profile declaring tensor_parallel_size={tensor_parallel_size} must also declare a finite "
            "request_read_timeout_s. A stalled collective produces no bytes and no error, so an "
            "unbounded read would hold the request and its accelerators open indefinitely."
        )
        raise ValueError(msg)
    return effective


def _resolve_profile_startup_timeout(declared: float | None, *, tensor_parallel_size: int) -> float:
    """Return the engine startup budget for one adapter instance.

    Args:
        declared: The profile's own value, or None to inherit the environment
            or module default.
        tensor_parallel_size: Declared width. Above one the profile must
            declare its own budget rather than inherit one.

    Raises:
        ValueError: If the declared value is not a positive finite number, or
            if a width above one declares none. A group's startup is dominated
            by per-rank graph compilation and capture rather than by weights,
            so a process-wide default says nothing about how long this profile
            needs, and a capture that stalls never fails on its own.
    """
    if declared is None and tensor_parallel_size > 1:
        msg = (
            f"a profile declaring tensor_parallel_size={tensor_parallel_size} must also declare "
            "startup_timeout_s. Startup at a width above one is dominated by per-rank graph compilation "
            "and capture rather than by weights, so no environment or default budget fits it, and a "
            "capture that stalls never fails on its own."
        )
        raise ValueError(msg)
    return _server.resolve_startup_timeout(declared)


_JSON_NUMBER_MAX_DIGITS_ENV = "SIE_SGLANG_JSON_NUMBER_MAX_DIGITS"
# SGLang reads its admin API key from this variable when no flag sets one.
_ADMIN_API_KEY_ENV = "SGLANG_ADMIN_API_KEY"


def _validate_json_number_max_digits(value: Any, grammar_backend: str | None) -> int | None:
    """Return a usable JSON number digit bound, or None when the profile sets none."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        msg = f"json_number_max_digits must be a positive integer, got {value!r}"
        raise ValueError(msg)
    if grammar_backend != "xgrammar":
        msg = f"json_number_max_digits bounds XGrammar's JSON grammars and needs grammar_backend 'xgrammar', got {grammar_backend!r}"
        raise ValueError(msg)
    return value


def _validate_thinking_budget(value: Any, reasoning_parser: str | None) -> int | None:
    """Return a usable reasoning-token budget, or None when the profile sets none."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        msg = f"thinking_budget must be a positive integer, got {value!r}"
        raise ValueError(msg)
    if reasoning_parser not in REASONING_CONTROL_TOKENS:
        msg = (
            f"thinking_budget needs a reasoning_parser with known control tokens "
            f"({', '.join(sorted(REASONING_CONTROL_TOKENS))}), got {reasoning_parser!r}"
        )
        raise ValueError(msg)
    return value


def _reasoning_control_token_ids(
    model_name_or_path: str,
    *,
    revision: str | None,
    trust_remote_code: bool,
    reasoning_format: ReasoningFormat,
) -> dict[str, int | None]:
    """Resolve the reasoning block's open and close token ids, and a newline id, from the tokenizer.

    Raises:
        ValueError: When a control token does not encode to exactly one id.
    """
    from transformers import AutoTokenizer

    install_transformers_security_fixes()
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, revision=revision, trust_remote_code=trust_remote_code
    )
    ids: dict[str, int | None] = {}
    for key, text in zip(("open", "close"), REASONING_CONTROL_TOKENS[reasoning_format], strict=True):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) != 1:
            msg = f"thinking_budget needs {text!r} to be one token for {model_name_or_path}, got {encoded!r}"
            raise ValueError(msg)
        ids[key] = int(encoded[0])
    newline = tokenizer.encode("\n", add_special_tokens=False)
    ids["newline"] = int(newline[0]) if len(newline) == 1 else None
    return ids


def _chat_control_tokens(
    model_name_or_path: str,
    *,
    revision: str | None,
    trust_remote_code: bool,
) -> tuple[str, ...]:
    """The tokens the tokenizer adds to its vocabulary, which every rendered chat prompt contains.

    Empty when the tokenizer cannot be read. The engine reads the same files, so
    it reports a broken model itself.
    """
    from transformers import AutoTokenizer

    install_transformers_security_fixes()
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, revision=revision, trust_remote_code=trust_remote_code
        )
        return tuple(token for token in tokenizer.get_added_vocab() if token.strip())
    except Exception:  # noqa: BLE001 - a missing check must not stop the model from loading
        logger.warning("Raw prompts to %s are not checked: its tokenizer is unavailable", model_name_or_path)
        return ()


def _mamba_strategy_value(extra_launch_args: list[str], flag: str) -> str | None:
    """Return the value passed to the mamba strategy ``flag``, or ``None``.

    Parses both the two-token form (``[flag, "extra_buffer"]``) and the
    ``flag=value`` form; the last occurrence wins (argparse semantics). Returns
    ``None`` when the flag is absent. The speculative guard uses this to require
    the value be *exactly* ``extra_buffer`` — substring-matching the joined args
    would let a wrong value (e.g. ``no_buffer``) slip past if the token
    ``extra_buffer`` happened to appear elsewhere in the args.
    """
    prefix = f"{flag}="
    value: str | None = None
    for i, arg in enumerate(extra_launch_args):
        if arg == flag:
            value = extra_launch_args[i + 1] if i + 1 < len(extra_launch_args) else None
        elif arg.startswith(prefix):
            value = arg[len(prefix) :]
    return value


def _encode_image_data(images: list[ImageInput] | None) -> list[str] | None:
    """Translate wire ``ImageInput`` entries into SGLang ``image_data`` URIs.

    SGLang's ``/generate`` accepts a top-level ``image_data`` field — a list of
    images, each as a base64 string, an ``http(s)`` URL, or a local file path.
    We emit ``data:image/<fmt>;base64,<...>`` data URIs (see
    :func:`image_data_uri`) so the format hint travels with the bytes and
    SGLang's image loader can decode without sniffing. A non-bytes ``data``
    raises :class:`InvalidMediaError`.

    Returns ``None`` when there are no images so the request body stays
    byte-identical to the text-only path — vision plumbing is inert for the
    text-only models that share this adapter.
    """
    if not images:
        return None
    return [image_data_uri(image) for image in images]


_ALLOWED_VIDEO_FORMATS = frozenset({"mp4", "mkv", "avi"})


def _encode_video_data(videos: list[VideoInput] | None) -> list[str] | None:
    """Translate wire ``VideoInput`` entries into SGLang ``video_data`` data URIs.

    Only inline data URIs are emitted: SGLang would fetch an ``http(s)`` value
    itself. ``None`` without videos keeps the request body unchanged.
    """
    if not videos:
        return None
    encoded: list[str] = []
    for video in videos:
        raw = media_bytes(video, kind="video")
        fmt = (video.get("format") or "mp4").strip().lower()
        if fmt not in _ALLOWED_VIDEO_FORMATS:
            fmt = "mp4"
        encoded.append(f"data:video/{fmt};base64,{base64.b64encode(raw).decode('ascii')}")
    return encoded


_JSON_SCHEMA_TYPE_DIAGNOSTIC = f"Failed to compile json grammar: {OUTLINES_JSON_SCHEMA_TYPE_DIAGNOSTIC}"
_MAX_ERROR_BODY_BYTES = 4096
# Exact message the SGLang compat hook raises for an undecodable image or video.
_MEDIA_LOAD_ERROR = re.compile(r"Error while loading (IMAGE|VIDEO) data \([A-Za-z_][A-Za-z0-9_]*\)")
_MEDIA_LOAD_PARAMS = {"IMAGE": "images", "VIDEO": "videos"}


def _raise_for_media_load_error(message: object) -> None:
    match = _MEDIA_LOAD_ERROR.fullmatch(message) if isinstance(message, str) else None
    if match is not None:
        modality = match.group(1)
        raise GenerationInvalidRequestError(
            _MEDIA_LOAD_PARAMS[modality], f"The generation backend could not decode the {modality.lower()} input"
        )


def _raise_for_window_refusal(message: object) -> None:
    refusal = window_refusal_message(message)
    if refusal is not None:
        raise GenerationInputTooLongError(refusal)


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise GenerationError("SGLang /generate returned duplicate JSON keys")
        result[key] = value
    return result


async def _raise_for_sglang_http_error(
    response: httpx.Response, *, grammar: GrammarSpec | None, grammar_backend: str | None
) -> None:
    if response.status_code == 400 and response.headers.get("content-encoding", "identity") == "identity":

        async def read_error() -> bytes:
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > _MAX_ERROR_BODY_BYTES:
                    return b""
                body.extend(chunk)
            return bytes(body)

        try:
            body = await asyncio.wait_for(read_error(), timeout=1.0)
            payload = json.loads(body, object_pairs_hook=_unique_json_object)
        except (ValueError, RecursionError, GenerationError, httpx.HTTPError, TimeoutError):
            pass
        else:
            error = payload.get("error") if isinstance(payload, dict) and payload.keys() == {"error"} else None
            message = error.get("message") if isinstance(error, dict) and error.keys() == {"message"} else None
            if (
                message == _JSON_SCHEMA_TYPE_DIAGNOSTIC
                and grammar_backend == "outlines"
                and grammar is not None
                and grammar.kind == "json_schema"
            ):
                raise GenerationInvalidRequestError("grammar", OUTLINES_JSON_SCHEMA_TYPE_MESSAGE)
            _raise_for_media_load_error(message)
            _raise_for_window_refusal(message)
            if (
                grammar is not None
                and grammar.kind == "structural_tag"
                and isinstance(message, str)
                and "structural_tag" in message
            ):
                raise _strict_tool_unsupported()
    response.raise_for_status()


def _strict_tool_unsupported() -> GenerationUnsupportedFieldError:
    """A strict tool schema the backend cannot compile is unsupported, as OpenAI reports it."""
    return GenerationUnsupportedFieldError(
        "tools", "The generation backend cannot enforce a strict tool's parameters schema"
    )


def _raise_for_sglang_event_error(
    event: Any, *, grammar: GrammarSpec | None = None, grammar_backend: str | None = None, terminal: bool = False
) -> None:
    """Reject upstream failures before consuming their text or usage."""
    if not isinstance(event, dict):
        raise GenerationError("SGLang /generate returned an invalid event")
    if "error" in event:
        error = event["error"]
        message = error.get("message") if isinstance(error, dict) else None
        _raise_for_media_load_error(message)
        _raise_for_window_refusal(message)
        raise GenerationError("SGLang /generate returned an in-band error")
    meta = event.get("meta_info")
    finish = meta.get("finish_reason") if isinstance(meta, dict) else None
    kind = finish.get("type") if isinstance(finish, dict) else finish
    if finish is not None and kind is None:
        raise GenerationError("SGLang /generate returned a malformed finish reason")
    if kind == "abort":
        if isinstance(finish, dict) and type(finish.get("status_code")) is int and finish["status_code"] == 400:
            _raise_for_window_refusal(finish.get("message"))
            if grammar is not None:
                if (
                    grammar_backend == "outlines"
                    and grammar.kind == "json_schema"
                    and finish.get("message") == _JSON_SCHEMA_TYPE_DIAGNOSTIC
                ):
                    raise GenerationInvalidRequestError("grammar", OUTLINES_JSON_SCHEMA_TYPE_MESSAGE)
                if grammar.kind == "structural_tag":
                    # Built from strict tool schemas; the only 400 abort for a
                    # grammar request that is not a window refusal is its compile.
                    raise _strict_tool_unsupported()
                raise GenerationInvalidRequestError(
                    "grammar", f"The generation backend rejected the requested {grammar.kind} grammar"
                )
            raise GenerationInvalidRequestError("prompt", "The generation backend rejected the request")
        raise GenerationError("SGLang /generate aborted the request")
    if kind is not None and kind not in ("stop", "length"):
        raise GenerationError("SGLang /generate returned an unsupported finish reason")
    if (terminal or event.get("finished")) and kind is None:
        raise GenerationError("SGLang /generate completed without a finish reason")


def _tail_file(path: str, *, max_lines: int = 200) -> str:
    """Return the final lines from a startup log for diagnostics."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError as exc:
        return f"<failed to read {path}: {exc}>"
    return "".join(lines[-max_lines:])


# Kwargs the MLX adapter understands. The non-CUDA swap (``create_for_device``)
# projects the SGLang constructor kwargs onto this set and DROPS everything else
# — the CUDA/SGLang-only flags (mem_fraction_static, speculative, attention_backend,
# grammar_backend, reasoning_parser, tool_call_parser, lora_paths, disable_cuda_graph,
# extra_launch_args, extra_env, guard, compute_precision, …) that the MLX backend
# has no concept of.
_MLX_PASSTHROUGH_KWARGS = frozenset(
    {
        "model_name_or_path",
        "mlx_repo",
        "max_seq_length",
        "default_sampling",
        "stop_tokens",
        "served_model_name",
        "trust_remote_code",
        "startup_timeout_s",
    }
)


def _translate_to_mlx_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Project SGLang adapter kwargs onto the MLX adapter's constructor.

    Keeps only the engine-agnostic knobs the MLX backend uses; drops the
    CUDA/SGLang-only flags (which the MLX adapter would otherwise silently
    swallow via ``**kwargs``). ``mlx_repo`` comes from the model YAML's
    ``adapter_options.loadtime`` and selects the MLX-quantized repo to serve.
    """
    return {k: v for k, v in kwargs.items() if k in _MLX_PASSTHROUGH_KWARGS}


class SGLangGenerationAdapter(SGLangLoraMixin, GenerationAdapter):
    """Streaming SGLang generation adapter.

    Lifecycle is identical to :class:`SGLangEmbeddingAdapter`: one subprocess
    per model, started in :meth:`load`, terminated in :meth:`unload`.

    Inference path: HTTP POST to ``{server_url}/generate`` with
    ``stream: true``. The response is consumed as a line stream; each
    non-empty ``data:`` line carries the cumulative decoded ``text`` plus
    ``meta_info`` (token counts, finish reason on terminal chunk).
    """

    spec = AdapterSpec(
        inputs=("text",),
        outputs=("tokens",),
        unload_fields=("_process", "_server_url"),
    )

    # The SGLang child process owns signal handling; parent load must not block
    # the uvicorn event loop while polling child readiness.
    requires_main_thread: bool = False
    manages_own_load_timeout: bool = True

    # Spellings and defaults of the engine pinned by the ``sglang`` bundle.
    # Adapters routed to a bundle that pins a newer engine override them.
    _CUDA_GRAPH_OFF_FLAGS: tuple[str, ...] = ("--disable-cuda-graph",)
    _LORA_ROUTES_NEED_ADMIN_KEY = False
    # Child environment defaults for the engine this adapter's bundle pins; a
    # profile's ``extra_env`` overrides them.
    _ENGINE_ENV: ClassVar[Mapping[str, str]] = {}
    _PREFILL_GRAPH_OFF_FLAG = "--disable-piecewise-cuda-graph"
    _MAMBA_STRATEGY_FLAG = "--mamba-scheduler-strategy"
    _PREFILL_GRAPH_OFF_AT_EVERY_WIDTH = False

    def __init__(
        self,
        model_name_or_path: str,
        *,
        max_seq_length: int = 32768,
        mem_fraction_static: float | None = None,
        kv_budget_tokens: int | None = None,
        compute_precision: ComputePrecision = "bfloat16",
        trust_remote_code: bool = True,
        # Pinned HuggingFace revision (commit SHA / branch / tag). Forwarded to
        # ``sglang.launch_server`` as ``--revision`` so the served weights match
        # the YAML-pinned SHA; None serves the repo default.
        revision: str | None = None,
        served_model_name: str | None = None,
        default_sampling: dict[str, Any] | None = None,
        stop_tokens: list[str] | None = None,
        disable_cuda_graph: bool = False,
        attention_backend: str | None = None,
        grammar_backend: str | None = "outlines",
        reasoning_parser: str | None = None,
        tool_call_parser: str | None = None,
        # Generative guard models (CHECK POLICY) emit a one-token Yes/No verdict.
        # When set (``{"threshold": 0.8, "positive": "Yes"}``) the adapter reads
        # the verdict-token logprobs, computes P(unsafe) over the Yes/No tokens,
        # and returns "Yes" iff P(unsafe) >= threshold — a precision/recall dial
        # that lifts the argmax 0.16 precision (measured: F1 0.27->0.38, prec
        # 0.16->0.29 at 0.8; see the guard baseline). Only guard model YAMLs set
        # this, so it is inert for every other model.
        guard: dict[str, Any] | None = None,
        speculative: dict[str, Any] | None = None,
        # When ``speculative.enabled``, the adapter normally REQUIRES the mamba
        # strategy flag set to ``extra_buffer`` in ``extra_launch_args``
        # — the Qwen3.x Gated-DeltaNet NEXTN + radix-cache pairing. Models whose
        # speculative path doesn't need it (e.g. Gemma 4 MTP — a standard
        # hybrid-attention model using an external ``-it-assistant`` NEXTN draft)
        # set this ``False`` so the guard doesn't reject an otherwise-valid
        # launch. Default ``True`` keeps the Qwen3.x contract unchanged.
        speculative_needs_extra_buffer: bool = True,
        extra_launch_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        startup_timeout_s: float | None = None,
        # Multi-LoRA: served-name → HF-id/path map. When non-empty the server
        # launches with ``--enable-lora`` and per-request ``lora_path``
        # selection is available. ``max_loras_per_batch`` caps concurrent
        # adapters in one batch (SGLang ``--max-loras-per-batch``).
        lora_paths: dict[str, str] | None = None,
        max_loras_per_batch: int = 4,
        max_loaded_loras: int | None = None,
        preload_loras: list[str] | None = None,
        lora_revisions: dict[str, str | None] | None = None,
        max_lora_rank: int | None = None,
        lora_target_modules: list[str] | None = None,
        # Tensor-parallel width. One is every existing profile and keeps the
        # launch argv byte-identical. Above one, this adapter owns that many
        # whole accelerators for the life of the load, which is an exclusive
        # claim the registry accounts for rather than a placement hint.
        tensor_parallel_size: int = 1,
        # Wall-clock cap on the gap between streamed bytes. None keeps the
        # module default, which is unbounded so the worker's own admission and
        # cancel layer owns request lifetime. A width above one must set it:
        # a stalled collective produces no bytes and no error, so an unbounded
        # read would hold the request open indefinitely. The cap fails the
        # request; it does not unload or restart the engine.
        request_read_timeout_s: float | None = None,
        # Seconds a single forward batch may take before the engine crashes
        # itself. None keeps the engine's own default. A crashed engine fails
        # every later request; the adapter does not unload or restart it.
        watchdog_timeout_s: float | None = None,
        # Collective rendezvous port. None lets SIE reserve one beside the HTTP
        # port, which is the point: the engine's own default is a random port,
        # and two groups starting together can collide on it.
        nccl_port: int | None = None,
        # SGLang enables a prefill CUDA-graph capture path by default (the
        # piecewise path before 0.5.20). It is measured to hang indefinitely at
        # width two and to exhaust memory at width four, on a card and memory
        # fraction where width one serves normally, so any width above one
        # disables it unless a profile opts back in explicitly. None means
        # "decide from the width", or off at every width for an adapter whose
        # profiles were sized on an engine that never captured it.
        disable_piecewise_cuda_graph: bool | None = None,
        # Upper bound on the digits a JSON-schema grammar lets a number carry,
        # in its integer part and in its fraction. XGrammar leaves both
        # unbounded, so a greedy decode that starts repeating a digit runs to
        # ``max_new_tokens``. None keeps the backend's unbounded numbers; the
        # bound needs the ``xgrammar`` backend, which the child's sitecustomize
        # patches.
        json_number_max_digits: int | None = None,
        # Most tokens a request may spend inside the model's private reasoning
        # block before the adapter closes it; the answer, and any grammar on
        # it, then follows as usual. None leaves reasoning unbounded and the
        # launch unchanged. Needs a reasoning parser with known control tokens.
        thinking_budget: int | None = None,
        **kwargs: Any,  # accept extra args from loader for compatibility
    ) -> None:
        _ = kwargs
        self._json_number_max_digits = _validate_json_number_max_digits(json_number_max_digits, grammar_backend)
        self._thinking_budget = _validate_thinking_budget(thinking_budget, reasoning_parser)
        self._thinking_budget_tokens: dict[str, int | None] | None = None
        self._model_name_or_path = str(model_name_or_path)
        self._max_seq_length = max_seq_length
        self._mem_fraction_static = mem_fraction_static
        self._tensor_parallel_size = _server.validate_tensor_parallel_size(tensor_parallel_size)
        self._memory_budget = SGLangMemoryBudget(
            model_name_or_path=str(model_name_or_path),
            revision=revision,
            compute_precision=compute_precision,
            max_seq_length=max_seq_length,
            kv_budget_tokens=kv_budget_tokens,
            mem_fraction_static=mem_fraction_static,
            tensor_parallel_size=self._tensor_parallel_size,
            has_auxiliary_weights=bool(lora_paths or (speculative and speculative.get("enabled"))),
        )
        self._watchdog_timeout_s = _server.validate_optional_positive(watchdog_timeout_s, field="watchdog_timeout_s")
        self._declared_nccl_port = _server.validate_optional_port(nccl_port)
        if self._declared_nccl_port is not None and self._tensor_parallel_size == 1:
            msg = "nccl_port applies only above tensor_parallel_size=1; a single rank has no rendezvous"
            raise ValueError(msg)
        self._nccl_port: int | None = None
        # Declared or chosen, the rendezvous port is reserved in the shared set,
        # so teardown hands back exactly what this adapter holds.
        self._reserved_nccl_port: int | None = None
        self._request_read_timeout_s = _resolve_profile_read_timeout(
            request_read_timeout_s,
            tensor_parallel_size=self._tensor_parallel_size,
        )
        self._disable_piecewise_cuda_graph = (
            self._PREFILL_GRAPH_OFF_AT_EVERY_WIDTH or self._tensor_parallel_size > 1
            if disable_piecewise_cuda_graph is None
            else disable_piecewise_cuda_graph
        )
        self._compute_precision = compute_precision
        self._trust_remote_code = trust_remote_code
        self._revision = revision
        self._served_model_name = served_model_name or model_name_or_path
        self._default_sampling = default_sampling or {}
        self._stop_tokens = stop_tokens or []
        # Escape hatches for environments where the default SGLang launch
        # flags don't work — most commonly Modal sandboxes that lack
        # ``nvcc`` (so flashinfer JIT compilation fails) and need
        # ``--disable-cuda-graph`` plus ``--attention-backend triton``.
        # ``extra_launch_args`` is the raw passthrough for any flag we
        # haven't surfaced as a typed kwarg yet.
        self._disable_cuda_graph = disable_cuda_graph
        self._attention_backend = attention_backend
        # SGLang structured-output backend. Defaults to Outlines. Model
        # configs advertising grammar support should set this explicitly,
        # e.g. "outlines" or "xgrammar". Pass ``None`` to omit the flag
        # entirely and let SGLang pick its own default.
        self._grammar_backend = grammar_backend
        # Qwen3.5 and similar reasoning-capable models need
        # ``--reasoning-parser qwen3`` so SGLang strips ``<think>...</think>``
        # blocks from the visible stream. Set ``None`` to omit the flag.
        self._reasoning_parser = reasoning_parser
        # OpenAI-compatible tool-call streaming requires SGLang's
        # ``--tool-call-parser`` (e.g. ``qwen3_coder`` for Qwen3.5).
        # Set ``None`` to omit the flag.
        self._tool_call_parser = tool_call_parser
        # Guard verdict thresholding (see the kwarg docstring). Empty for every
        # non-guard model, which makes the verdict rewrite in ``generate`` a
        # no-op for them.
        self._guard = guard or {}
        # Resolved at load for guard models; empty means raw prompts are not checked.
        self._chat_control_tokens: tuple[str, ...] = ()
        # Generic speculative-decoding surface accepts
        # ``{enabled, algorithm, num_steps?, eagle_topk?,
        # num_draft_tokens?, draft_model?, draft_model_revision?}``; translated by
        # ``_speculative_launch_args`` into SGLang CLI flags. Default-on
        # for Qwen3.5-4B (NEXTN/MTP trained in); intentionally off for
        # Qwen3-4B-Instruct-2507 (no NEXTN heads — see the
        # speculative-decoding investigation result).
        self._speculative = speculative
        self._speculative_needs_extra_buffer = speculative_needs_extra_buffer
        self._extra_launch_args = list(extra_launch_args or [])
        if mem_fraction_static is None and any(
            arg.partition("=")[0] in {"--mem-fraction-static", "--max-total-tokens"} for arg in self._extra_launch_args
        ):
            raise ValueError("Set mem_fraction_static or kv_budget_tokens in the profile instead of extra_launch_args")
        self._extra_env = dict(extra_env or {})
        self._startup_timeout_s = _resolve_profile_startup_timeout(
            startup_timeout_s,
            tensor_parallel_size=self._tensor_parallel_size,
        )
        self._lora_paths = dict(lora_paths or {})
        self._lora = SGLangLoraManager(
            lora_paths,
            preload=preload_loras,
            revisions=lora_revisions,
            max_rank=max_lora_rank,
            target_modules=lora_target_modules,
            max_per_batch=max_loras_per_batch,
            max_loaded=max_loaded_loras,
            server_url=lambda: self._server_url,
        )
        if self._lora.deferred and any(
            any(arg.partition("=")[0] == flag for arg in self._extra_launch_args)
            and _mamba_strategy_value(self._extra_launch_args, flag) != "1"
            for flag in ("--tokenizer-worker-num", "--dp-size", "--data-parallel-size")
        ):
            raise ValueError("Deferred LoRAs require one tokenizer worker and one data-parallel worker")
        if self._lora.aliases and any(
            arg.partition("=")[0]
            in {
                "--enable-lora",
                "--lora-paths",
                "--max-loras-per-batch",
                "--max-loaded-loras",
                "--max-lora-rank",
                "--lora-target-modules",
            }
            for arg in self._extra_launch_args
        ):
            raise ValueError("Configure LoRA capacity and sources through the profile, not extra_launch_args")
        self._max_loras_per_batch = max_loras_per_batch

        self._process: subprocess.Popen[bytes] | None = None
        self._server_url: str | None = None
        self._port: int | None = None
        self._device: str | None = None
        self._output_file: tempfile._TemporaryFileWrapper | None = None
        # Shared httpx client. Opened lazily on the first ``generate()`` call
        # so we don't pay the event-loop-bound construction cost during
        # ``load()`` (which may run on a sync code path). Closed in
        # ``unload()``. A single shared client lets concurrent requests
        # multiplex over a connection pool instead of paying per-request
        # TCP setup. Measured impact at c=16 on A100: ~20% TTFT improvement
        # vs the previous "new AsyncClient per request" implementation.
        self._http_client: httpx.AsyncClient | None = None
        # Two locks for the lazy ``_http_client``:
        #
        # * ``_http_client_init_lock`` is a sync ``threading.Lock`` used
        #   *only* to guard the one-shot construction of
        #   ``_http_client_lock``. We can't create the asyncio.Lock
        #   directly in ``__init__`` because ``__init__`` may run on a
        #   thread with no running loop (registry boot path), and
        #   ``asyncio.Lock()`` binds to whatever loop happens to be
        #   current then. The sync lock is held only across two
        #   attribute assignments — no awaits inside — so the GIL
        #   already makes it cheap, and it isn't held when the actual
        #   client construction happens below.
        # * ``_http_client_lock`` is the asyncio.Lock that guards the
        #   actual ``httpx.AsyncClient`` construction. Without it, two
        #   concurrent first callers can both pass the ``is None``
        #   check, each build a client, and the loser's client
        #   overwrites the winner's in the attribute — the winner's
        #   connections then live in the pool untracked until GC, and
        #   ``unload()`` only closes one of the two.
        self._http_client_init_lock: threading.Lock = threading.Lock()
        self._http_client_lock: asyncio.Lock | None = None
        # Tracks the in-flight aclose task scheduled by ``unload()`` when
        # called from a running event loop. Keeping a strong ref here
        # prevents the loop from silently dropping the task and lets a
        # future shutdown coordinator await close completion before tear-
        # down. Cleared by the done-callback.
        self._pending_aclose: asyncio.Task[None] | None = None
        # Strong references to in-flight ``/abort_request`` POSTs spawned
        # from the per-request generator's ``GeneratorExit`` handler. The
        # abort MUST NOT be awaited inside ``GeneratorExit`` — the
        # streaming processor tears the iterator down via
        # ``asyncio.wait_for(chunks_iter.aclose(), timeout=2.0)`` and
        # ``aclose()`` drives the ``GeneratorExit`` handler, so an awaited
        # abort would be cancelled by that 2s cap exactly when SGLang is
        # slow, orphaning the generation (it keeps holding KV/GPU). We
        # instead spawn the abort as a fire-and-forget task on the
        # adapter's long-lived event loop (the adapter outlives any single
        # request) and keep a strong ref here so the loop doesn't GC the
        # task mid-flight. The done-callback discards the ref. The abort's
        # own timeout (``_ABORT_REQUEST_TIMEOUT_S``) is deliberately
        # shorter than the 2s teardown cap so a normally-responsive SGLang
        # completes the abort even though the generator no longer waits.
        self._abort_tasks: set[asyncio.Task[Any]] = set()

    # -- Lifecycle -----------------------------------------------------------

    @classmethod
    def create_for_device(cls, device: str, **kwargs: Any) -> GenerationAdapter:
        """Device-aware factory: SGLang on CUDA, MLX (Apple Silicon) elsewhere.

        SGLang is CUDA-only, so on a non-CUDA device (a Mac's ``mps``/``cpu``)
        the generation path is served by the MLX subprocess adapter instead.
        Unsuffixed generation models therefore "just work" on a Mac without
        ``:mac`` profile variants. Importing this module on a Mac is safe —
        ``sglang`` is only ever invoked as a subprocess, never imported at
        module top level — so this swap runs without sglang installed.
        """
        if device.startswith("cuda"):
            return cls(**kwargs)
        from sie_server.adapters.mlx.generation import MLXGenerationAdapter

        logger.info(
            "Non-CUDA device %r: serving generation via the MLX (Apple-Silicon) backend instead of SGLang",
            device,
        )
        return MLXGenerationAdapter(**_translate_to_mlx_kwargs(kwargs))

    @classmethod
    def reject_unservable_device(cls, device: str, loadtime: Mapping[str, Any], *, model_name: str) -> None:
        """Refuse a device without CUDA for a model that has no MLX copy."""
        if device.startswith("cuda") or loadtime.get("mlx_repo"):
            return
        from sie_server.adapters.mlx.generation import missing_mlx_repo_error

        raise missing_mlx_repo_error(model_name)

    @property
    def server_url(self) -> str | None:
        """Return the managed child's loopback base URL when loaded."""
        return self._server_url

    @property
    def served_model_name(self) -> str:
        """Return the exact model identity registered with the SGLang child."""
        return self._served_model_name

    @property
    def reasoning_parser(self) -> str | None:
        """Return the child parser used to separate private reasoning output."""
        return self._reasoning_parser

    @property
    def thinking_budget(self) -> int | None:
        """Return the profile's reasoning-token budget, or None when reasoning is unbounded."""
        return self._thinking_budget

    def _thinking_budget_spec(self, prompt: str) -> dict[str, int | bool | None] | None:
        """Return the budget fields the SGLang child's processor reads for one reasoning request."""
        tokens = self._thinking_budget_tokens
        if self._thinking_budget is None or tokens is None:
            return None
        return {
            "budget": self._thinking_budget,
            "open": tokens["open"],
            "close": tokens["close"],
            "newline": tokens["newline"],
            "open_in_prompt": reasoning_starts_in_prompt(prompt, resolve_reasoning_format(None, self)),
        }

    @property
    def image_token_budget(self) -> int | None:
        """Return the most visual tokens ONE image of a single-image request can expand to.

        A Qwen3.x vision encoder emits one token per merged 32x32 patch, so the
        bound is ``ceil(max_pixels / 1024)``. ``max_pixels`` is
        ``SIE_SGLANG_SINGLE_IMAGE_MAX_PIXELS`` from the profile's ``extra_env``
        when set (the compat hook applies it to single-image requests), else
        the launch's ``--mm-process-config`` ``image.max_pixels``. ``None`` when
        neither is set, and the worker falls back to its family-wide estimate.
        """
        single = str(self._extra_env.get("SIE_SGLANG_SINGLE_IMAGE_MAX_PIXELS", "")).strip()
        if single.isdigit() and int(single) > 0:
            return math.ceil(int(single) / _MERGED_PATCH_PIXELS)
        return self.multi_image_token_budget

    @property
    def multi_image_token_budget(self) -> int | None:
        """Return the most visual tokens each image of a multi-image request can expand to.

        Read from the launch's ``--mm-process-config`` ``image.max_pixels``;
        ``None`` when the launch sets no image bound.
        """
        args = self._extra_launch_args
        if "--mm-process-config" not in args:
            return None
        index = args.index("--mm-process-config")
        if index + 1 >= len(args):
            return None
        try:
            max_pixels = json.loads(args[index + 1]).get("image", {}).get("max_pixels")
        except (json.JSONDecodeError, AttributeError):
            return None
        if not isinstance(max_pixels, int) or max_pixels <= 0:
            return None
        return math.ceil(max_pixels / _MERGED_PATCH_PIXELS)

    def _compat_pythonpath_entries(self) -> tuple[str, ...]:
        """Return trusted compatibility paths for the SGLang child.

        Model configuration may supply other child environment variables, but
        it must not select interpreter startup hooks through ``PYTHONPATH``.
        Subclasses can prepend code-owned compatibility directories by
        overriding this method with paths derived from their own source tree.
        """
        compat_dir = os.path.join(os.path.dirname(__file__), "_compat")
        inherited_pythonpath = os.environ.get("PYTHONPATH", "")
        return tuple(path for path in (compat_dir, inherited_pythonpath) if path)

    def load(self, device: str) -> None:
        self._device = device
        device_index = _server.parse_device_index(device)
        # Derived from the anchor and the declared width by the one shared
        # rule, so this adapter claims exactly the cards the registry reserved.
        device_indices = _server.resolve_device_group(device_index, self._tensor_parallel_size)
        # Before any accelerator is claimed: a width the model's own head counts
        # cannot be divided by fails here rather than minutes into the engine's
        # own assertion, with the whole group held in the meantime.
        _server.validate_width_against_model_config(
            self._tensor_parallel_size,
            model_name_or_path=self._model_name_or_path,
            revision=self._revision,
        )
        if self._thinking_budget is not None:
            self._thinking_budget_tokens = _reasoning_control_token_ids(
                self._model_name_or_path,
                revision=self._revision,
                trust_remote_code=self._trust_remote_code,
                reasoning_format=resolve_reasoning_format(None, self),
            )
        if self._guard:
            self._chat_control_tokens = _chat_control_tokens(
                self._model_name_or_path,
                revision=self._revision,
                trust_remote_code=self._trust_remote_code,
            )
        port = _server.find_free_port()
        self._port = port
        self._server_url = f"http://localhost:{port}"

        # The port (and, once opened, the log fd) belong to this adapter from
        # the reservation above onward, so every raise below hands them back
        # rather than leaking one slot of the 100-port span per attempt: a full
        # /tmp in open_output_log, a failed exec, the pre-launch speculative
        # validation, an exhausted rendezvous span, or a cancelled load
        # included.
        try:
            # Only a group rendezvouses, so width one reserves nothing and its
            # launch argv is unchanged.
            if self._tensor_parallel_size > 1:
                if self._declared_nccl_port is not None:
                    _server.reserve_port(self._declared_nccl_port)
                    self._reserved_nccl_port = self._declared_nccl_port
                else:
                    self._reserved_nccl_port = _server.find_free_port(_server.NCCL_BASE_PORT)
                self._nccl_port = self._reserved_nccl_port
            self._start_server(port=port, device_indices=device_indices, server_url=self._server_url)
        except BaseException:
            self._abort_failed_load()
            raise

    def warmup(self) -> None:
        # A raise here fails the load, and the registry calls unload() on a
        # failed load only before an out-of-memory retry, so the adapter
        # releases what load() acquired. unload() is idempotent.
        try:
            self._check_loaded()
            url = f"{self._server_url}/generate"
            try:
                response = httpx.post(url, json=_SAMPLING_WARMUP_BODY, timeout=self._startup_timeout_s)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                # The engine may have exited during the request; an exited
                # engine fails the load, a live one keeps it.
                self._check_loaded()
                logger.warning("SGLang sampling warmup failed for %s: %s", self._served_model_name, exc)
        except BaseException:
            self.unload()
            raise

    def _start_server(self, *, port: int, device_indices: list[int], server_url: str) -> None:
        """Launch the SGLang child and block until it serves the model.

        Always called under ``load``'s abort-on-failure guard, so it raises
        without cleaning up the port or log itself.
        """
        logger.info(
            "Starting SGLang generation server for %s on device=%s (gpu_ids=%s, tp=%d) at port %d",
            self._model_name_or_path,
            self._device,
            ",".join(str(index) for index in device_indices),
            self._tensor_parallel_size,
            port,
        )

        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            self._model_name_or_path,
            # Deliberately NO --is-embedding flag here — this is generation.
            "--port",
            str(port),
            "--dtype",
            self._compute_precision,
            "--context-length",
            str(self._max_seq_length),
            # Full flag name, not the "--tp" abbreviation. Nothing upstream
            # disables abbreviation matching, so a future upstream flag sharing
            # that prefix would break every SIE launch with an ambiguous-option
            # error rather than a clear one.
            "--tensor-parallel-size",
            str(self._tensor_parallel_size),
            "--log-level",
            "warning",
            "--served-model-name",
            self._served_model_name,
        ]
        cmd.extend(self._memory_budget.launch_args(device_indices[0]))
        if self._trust_remote_code:
            cmd.append("--trust-remote-code")
        if self._revision is not None:
            cmd.extend(["--revision", self._revision])
        if self._disable_cuda_graph:
            cmd.extend(self._CUDA_GRAPH_OFF_FLAGS)
        # Distinct from turning every graph off, which stops graph replay
        # entirely. This disables only the prefill capture path, so width
        # above one keeps decode graph replay and its throughput.
        if self._disable_piecewise_cuda_graph and not self._disable_cuda_graph:
            cmd.append(self._PREFILL_GRAPH_OFF_FLAG)
        # A forward batch that exceeds this crashes the engine rather than
        # hanging, so requests fail instead of waiting on a rank that will not
        # answer.
        if self._watchdog_timeout_s is not None:
            cmd.extend(["--watchdog-timeout", str(self._watchdog_timeout_s)])
        if self._nccl_port is not None:
            cmd.extend(["--nccl-port", str(self._nccl_port)])
        if self._attention_backend:
            cmd.extend(["--attention-backend", self._attention_backend])
        if self._grammar_backend:
            cmd.extend(["--grammar-backend", self._grammar_backend])
        if self._reasoning_parser:
            cmd.extend(["--reasoning-parser", self._reasoning_parser])
        if self._tool_call_parser:
            cmd.extend(["--tool-call-parser", self._tool_call_parser])
        if self._thinking_budget is not None:
            cmd.append("--enable-custom-logit-processor")
        cmd.extend(self._speculative_launch_args(self._speculative))
        # Multi-LoRA serving: one base, N adapters, per-request selection via
        # ``sampling_params["lora_path"]``. Only emitted when the profile
        # declared adapters, so non-LoRA deployments are byte-identical.
        cmd.extend(self._lora.launch_args())
        cmd.extend(self._extra_launch_args)

        self._output_file = _server.open_output_log()
        # SGLang 0.5.10+ requires ``SGLANG_ENABLE_SPEC_V2=1`` for NEXTN spec
        # decoding to coexist with the radix cache on hybrid-architecture
        # models (Qwen3.5 family — Gated DeltaNet + Gated Attention). The
        # mamba strategy flag set to ``extra_buffer`` in the model YAML's
        # ``extra_launch_args`` is the matching CLI side; both are
        # required as a pair. Empirically validated 2026-05-18 on L4 +
        # A100-40GB. Set unconditionally when speculative is on — the env var
        # is a no-op when sglang doesn't see speculative args.
        extra_env: dict[str, str] = {**self._ENGINE_ENV, **self._extra_env}
        if self._lora.deferred:
            extra_env["SIE_SGLANG_LORA_COMPAT"] = "1"
        if self._speculative and self._speculative.get("enabled"):
            extra_env["SGLANG_ENABLE_SPEC_V2"] = "1"
            # The pair is required: setting ``SGLANG_ENABLE_SPEC_V2=1``
            # without the mamba strategy set to ``extra_buffer`` (or
            # equivalent) crashes the radix cache mid-run on Qwen3.5
            # hybrid models with a confusing "spec_v2 requires extra
            # buffer" trace. Refuse to launch when the YAML omits the
            # flag so the misconfiguration surfaces as a startup error
            # instead of a runtime OOM that pages oncall.
            # Require the flag AND its exact ``extra_buffer`` value — a present
            # flag with a wrong value (e.g. ``no_buffer``) must not bypass the
            # guard. Parse the flag's value precisely (both
            # the two-token and ``flag=value`` forms; last occurrence wins) rather
            # than substring-matching the joined args, which a stray
            # ``extra_buffer`` token elsewhere could satisfy.
            if (
                self._speculative_needs_extra_buffer
                and _mamba_strategy_value(self._extra_launch_args, self._MAMBA_STRATEGY_FLAG) != "extra_buffer"
            ):
                raise RuntimeError(
                    f"speculative decoding requires '{self._MAMBA_STRATEGY_FLAG} extra_buffer' "
                    "in extra_launch_args (see Qwen3.5-4B model YAML). Add the flag, set "
                    "speculative_needs_extra_buffer=false (non-DeltaNet models e.g. Gemma 4 "
                    "MTP), or disable speculative.enabled in the model config."
                )
        # Keep SIE compatibility hooks deterministic and code-owned: Python
        # auto-imports sitecustomize from PYTHONPATH during child startup.
        extra_env["PYTHONPATH"] = os.pathsep.join(self._compat_pythonpath_entries())
        extra_env["SIE_SGLANG_MM_PROCESS_CONFIG_COMPAT"] = "1"
        extra_env["SIE_SGLANG_CHAT_TOOLS_AS_SENT"] = "1"
        if self._grammar_backend == "outlines":
            extra_env["SIE_SGLANG_OUTLINES_MASK_REUSE"] = "1"
        if self._grammar_backend == "xgrammar":
            extra_env["SIE_SGLANG_LLGUIDANCE_JSON"] = "1"
        if self._json_number_max_digits is not None:
            extra_env[_JSON_NUMBER_MAX_DIGITS_ENV] = str(self._json_number_max_digits)
        admin_key = self._lora.issue_admin_key(required=self._LORA_ROUTES_NEED_ADMIN_KEY)
        if admin_key is not None:
            extra_env[_ADMIN_API_KEY_ENV] = admin_key
        logger.warning(
            "Resolved SGLang generation command: %s",
            " ".join(shlex.quote(str(arg)) for arg in cmd),
        )
        logger.warning(
            "Resolved SGLang generation extra_env: %s",
            {key: "<redacted>" if key == _ADMIN_API_KEY_ENV else extra_env[key] for key in sorted(extra_env)},
        )
        self._process = _server.launch_sglang_server(
            cmd,
            device_indices=device_indices,
            output_file=self._output_file,
            extra_env=extra_env or None,
        )

        if not _server.wait_for_server(
            server_url,
            self._process,
            output_file=self._output_file,
            timeout_s=self._startup_timeout_s,
        ):
            # Capture crash-vs-timeout before terminate makes poll() ambiguous.
            crash_exit_code = self._process.poll()
            log_path = getattr(self._output_file, "name", None)
            if log_path:
                logger.error("SGLang failed to reach health. log_path=%s", log_path)
                logger.error("SGLang startup log tail:\n%s", _tail_file(str(log_path)))
            _server.terminate_process(self._process)
            self._process = None
            # Build the error before `load`'s abort deletes the log it reads.
            raise _server.startup_failure_error(self._output_file, crash_exit_code=crash_exit_code)

        self._lora.started()

        # Best-effort runtime verification that the
        # ``--grammar-backend`` flag actually took effect. SGLang's
        # exact startup-log token varies across versions; we scan for
        # the backend name + the substring ``grammar`` in the same
        # line. Failure to find the line is logged as a warning but
        # does NOT fail startup — a future SGLang release that changes
        # the log format shouldn't take the whole worker down. The
        # gateway's grammar requests still flow through and SGLang
        # will surface its own 500 if the flag is actually broken.
        if self._grammar_backend:
            self._verify_grammar_backend_log()

        logger.info(
            "SGLang generation server ready: %s at %s",
            self._model_name_or_path,
            self._server_url,
        )

    def _abort_failed_load(self) -> None:
        """Tear down a partially-started child + reset state after a failed load.

        The registry does not call unload() on a failed load, so this mirrors
        unload(): terminate the child, release the reserved port, drop the temp
        log, and clear _server_url/_device so the adapter does not look "loaded"
        (_check_loaded() gates only on _server_url). Mirrors the MLX sibling.
        """
        self._lora.stop_mutations()
        _server.terminate_process(self._process)
        self._process = None
        _server.release_port(self._port)
        # Guarded rather than unconditional: width one never reserves a
        # collective port, and its teardown must stay exactly as it was.
        if self._reserved_nccl_port is not None:
            _server.release_port(self._reserved_nccl_port)
            self._reserved_nccl_port = None
        self._nccl_port = None
        self._port = None
        self._server_url = None
        self._lora.close()
        self._device = None
        self._cleanup_output_log()

    def _verify_grammar_backend_log(self) -> None:
        """Scan ``self._output_file`` for evidence SGLang accepted the
        ``--grammar-backend`` flag. Best-effort; never raises.
        """
        backend = self._grammar_backend
        if backend is None or self._output_file is None:
            return
        try:
            log_path = self._output_file.name
        except AttributeError:
            return
        try:
            with open(log_path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            logger.debug("could not re-read SGLang log to verify grammar backend")
            return
        # Look for any line that mentions both the backend name and the
        # word ``grammar``. SGLang has historically emitted lines like
        # ``Grammar backend: outlines`` or ``grammar_backend=outlines``;
        # neither is contractual but both fit this pattern.
        matched = False
        for line in text.splitlines():
            low = line.lower()
            if backend in low and "grammar" in low:
                matched = True
                logger.info(
                    "SGLang grammar backend confirmed (%s): %s",
                    backend,
                    line.strip()[:200],
                )
                break
        if not matched:
            # The matcher is intentionally loose — SGLang's exact
            # startup log line wording is undocumented and version-
            # dependent. If this warning fires on a cluster where
            # grammar requests are visibly working, the log format
            # likely changed; check SGLang's recent release notes for
            # ``--grammar-backend`` and update the matcher above.
            logger.warning(
                "Could not confirm --grammar-backend=%s from SGLang startup log; "
                "Outlines may still be active but the launch-time evidence is missing. "
                "Check SGLang's startup output near `--grammar-backend` for the canonical line.",
                backend,
            )

    @staticmethod
    def _speculative_launch_args(spec: dict[str, Any] | None) -> list[str]:
        """Translate a config-shape ``speculative`` block into SGLang CLI flags.

        Generic surface (algorithm-agnostic) so the same code path serves
        all currently-supported algorithms without per-algorithm
        branches in the adapter constructor:

        - ``NEXTN`` (a.k.a. MTP in SGLang 0.5.x — multi-token prediction
          via trained-in draft heads; required for Qwen3.5-4B's
          ``MTP: trained with multi-steps`` capability).
        - ``EAGLE`` (the current SGLang Qwen3.6 MTP spelling; uses the
          checkpoint's trained-in draft heads without an external model).
        - ``EAGLE3`` (requires an external draft model whose
          architecture is registered with transformers; blocked for
          Qwen3-4B-Instruct-2507 on the pinned stack — see the
          speculative-decoding investigation note in
          ``qwen3-4b-speculative-side.yaml``).
        - ``NGRAM`` (model-independent; the documented fallback that
          works for any base model — the speculative-decoding investigation
          chose this for the Qwen3-4B-Instruct-2507 side-cell).
        - ``DFLASH`` (requires the external draft model a vendor publishes
          for it; Muse Glimmer's serves as published).

        Recognised keys:

        ``enabled`` (bool, default False)
            Top-level gate. When False (or block missing), returns
            ``[]`` — caller still gets the unchanged baseline command.
        ``algorithm`` (str, required when enabled)
            One of ``nextn``, ``eagle``, ``eagle3``, ``ngram``, ``dflash`` (case-insensitive).
            Surfaced verbatim to SGLang's ``--speculative-algorithm``.
        ``num_steps`` (int, optional)
            ``--speculative-num-steps``. Qwen3.5-4B's documented
            NEXTN recipe uses 3.
        ``eagle_topk`` (int, optional)
            ``--speculative-eagle-topk``. Qwen3.5-4B's NEXTN recipe
            uses 1.
        ``num_draft_tokens`` (int, optional)
            ``--speculative-num-draft-tokens``. Qwen3.5-4B's NEXTN
            recipe uses 4. NGRAM doesn't require this (the n-gram
            window is set by separate SGLang knobs we leave at
            defaults — see ``qwen3-4b-speculative-side.yaml`` header).
        ``draft_model`` (str, optional)
            ``--speculative-draft-model-path``. EAGLE3 needs this; paired
            assistant variants of NEXTN may also use it.
        ``draft_model_revision`` (str, optional)
            ``--speculative-draft-model-revision``. Immutable checkpoint
            revision for ``draft_model``; model-config validation requires a
            full 40-character commit SHA when present.

        Unknown keys are intentionally ignored (with a debug log) so a
        future SGLang flag can be wired here without forcing a
        config-schema migration. Validation is light — SGLang's own
        ``launch_server`` is the ultimate source of truth and will
        reject malformed combinations at startup.
        """
        if not spec or not spec.get("enabled"):
            return []
        algorithm_raw = spec.get("algorithm")
        if not isinstance(algorithm_raw, str) or not algorithm_raw.strip():
            logger.warning(
                "speculative.enabled=true but algorithm missing/invalid (%r); "
                "skipping --speculative-* flags. Set algorithm to one of "
                "'nextn' | 'eagle' | 'eagle3' | 'ngram'.",
                algorithm_raw,
            )
            return []
        algorithm = algorithm_raw.strip().upper()
        if algorithm not in {"NEXTN", "EAGLE", "EAGLE3", "NGRAM", "DFLASH"}:
            logger.warning(
                "speculative.algorithm=%r is not in the recognised set "
                "{NEXTN, EAGLE, EAGLE3, NGRAM, DFLASH}; forwarding to SGLang anyway "
                "(it will reject if unsupported).",
                algorithm_raw,
            )
        args: list[str] = ["--speculative-algorithm", algorithm]

        num_steps = spec.get("num_steps")
        if isinstance(num_steps, int) and num_steps > 0:
            args.extend(["--speculative-num-steps", str(num_steps)])
        elif num_steps is not None:
            logger.debug("speculative.num_steps=%r ignored (need positive int)", num_steps)

        eagle_topk = spec.get("eagle_topk")
        if isinstance(eagle_topk, int) and eagle_topk > 0:
            args.extend(["--speculative-eagle-topk", str(eagle_topk)])
        elif eagle_topk is not None:
            logger.debug("speculative.eagle_topk=%r ignored (need positive int)", eagle_topk)

        num_draft_tokens = spec.get("num_draft_tokens")
        if isinstance(num_draft_tokens, int) and num_draft_tokens > 0:
            args.extend(["--speculative-num-draft-tokens", str(num_draft_tokens)])
        elif num_draft_tokens is not None:
            logger.debug(
                "speculative.num_draft_tokens=%r ignored (need positive int)",
                num_draft_tokens,
            )

        draft_model = spec.get("draft_model")
        if isinstance(draft_model, str) and draft_model.strip():
            args.extend(["--speculative-draft-model-path", draft_model.strip()])
            draft_model_revision = spec.get("draft_model_revision")
            if isinstance(draft_model_revision, str) and draft_model_revision.strip():
                args.extend(["--speculative-draft-model-revision", draft_model_revision.strip()])
            elif draft_model_revision is not None:
                logger.debug(
                    "speculative.draft_model_revision=%r ignored (need non-empty str)",
                    draft_model_revision,
                )
        elif algorithm == "EAGLE3":
            logger.warning(
                "speculative.algorithm=EAGLE3 without speculative.draft_model — "
                "SGLang will fail to start. Set speculative.draft_model to the "
                "EAGLE3 draft checkpoint path."
            )
        elif spec.get("draft_model_revision") is not None:
            logger.debug("speculative.draft_model_revision ignored without draft_model")

        logger.info("speculative decoding enabled: %s (args=%s)", algorithm, args)
        return args

    async def _abort_request(self, client: httpx.AsyncClient, server_url: str, rid: str) -> None:
        """Best-effort POST to SGLang's ``/abort_request`` for ``rid``.

        Bounded by ``_ABORT_REQUEST_TIMEOUT_S`` and swallows all errors —
        cancellation cleanup must never raise. Runs as an independent
        background task (see :meth:`_spawn_abort_request`) so it is not
        subject to the streaming processor's iterator-teardown cap.
        """
        with contextlib.suppress(Exception):
            await client.post(
                f"{server_url}/abort_request",
                json={"rid": rid},
                headers=self._lora.admin_headers(),
                timeout=_ABORT_REQUEST_TIMEOUT_S,
            )

    def _spawn_abort_request(self, client: httpx.AsyncClient, server_url: str, rid: str) -> None:
        """Schedule an independent ``/abort_request`` POST and track it.

        Called from the generator's ``GeneratorExit`` handler. We must NOT
        ``await`` the abort there: ``aclose()`` drives ``GeneratorExit``
        under the streaming processor's 2s ``wait_for`` cap, so an awaited
        abort would be cancelled mid-flight when SGLang is slow, leaving an
        orphaned generation holding the GPU slot. Instead we create a task
        on the running loop (the adapter is the long-lived worker adapter,
        so the loop persists well beyond this request) and keep a strong
        reference in ``_abort_tasks`` until it finishes — without the ref
        the loop may GC the task before it runs.

        If there is no running loop (e.g. a sync teardown path) the abort
        is skipped — there is nothing to drive it and raising here would
        corrupt the ``GeneratorExit`` cleanup.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.debug("no running loop to spawn /abort_request for rid=%s; skipping", rid)
            return
        task = loop.create_task(self._abort_request(client, server_url, rid))
        self._abort_tasks.add(task)
        task.add_done_callback(self._abort_tasks.discard)

    def _spawn_abort_request_if_live(self, client: httpx.AsyncClient, rid: str) -> None:
        """Schedule an abort only while the shared SGLang client is usable."""
        server_url = self._server_url
        if server_url is None:
            return
        if client.is_closed:
            logger.debug(
                "skipping /abort_request for rid=%s: shared HTTP client already closed",
                rid,
            )
            return
        self._spawn_abort_request(client, server_url, rid)

    def _clear_pending_aclose(self, task: asyncio.Task[None]) -> None:
        # Only clear the slot if it still references *this* task. A second
        # ``unload()`` call between the first task finishing and its
        # callback firing would otherwise have the first callback wipe
        # the slot the second call just populated, leaving the second
        # close task untracked.
        if self._pending_aclose is task:
            self._pending_aclose = None

    async def aclose_client(self) -> None:
        """Await a clean close of the shared HTTP client and pending aborts.

        Awaitable counterpart to the close that ``unload()`` otherwise
        does fire-and-forget. The worker shutdown path (registry
        ``_do_unload``) calls this BEFORE ``unload()`` terminates the
        SGLang subprocess so the client's connections are drained against
        a still-live server instead of being abandoned (which leaked file
        descriptors and could wedge on a half-open socket). Safe to call
        when no client was ever opened (no-op). Idempotent: a subsequent
        ``unload()`` sees ``_http_client is None`` and skips its own close.

        Also drains any in-flight ``/abort_request`` tasks and the
        ``unload()``-scheduled ``_pending_aclose`` so cancellation cleanup
        completes against the live subprocess too.
        """
        # Drain in-flight abort POSTs first — they target the still-live
        # subprocess and must complete before we tear it down. Snapshot
        # the set: each task's done-callback mutates ``_abort_tasks``.
        if self._abort_tasks:
            with contextlib.suppress(Exception):
                await asyncio.gather(*tuple(self._abort_tasks), return_exceptions=True)

        # If a prior ``unload()`` scheduled an aclose, await it rather than
        # racing it with our own close of the same/new client.
        pending = self._pending_aclose
        if pending is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(pending), timeout=2.0)

        client = self._http_client
        if client is None:
            return
        self._http_client = None
        try:
            await asyncio.wait_for(client.aclose(), timeout=2.0)
        except Exception as exc:  # noqa: BLE001 - close is best-effort
            logger.warning("aclose_client() failed: %s", exc)

    def unload(self) -> None:
        self._lora.stop_mutations()
        if self._http_client is not None:
            client = self._http_client
            self._http_client = None
            # Two cases:
            # (1) Called from inside a running loop (e.g. registry hot
            #     reload from an async context): schedule the aclose and
            #     stash the task on ``self`` so the loop retains a strong
            #     ref AND a future shutdown coordinator can await the
            #     pending close before tearing the loop down. The bare
            #     ``loop.create_task(...)`` pattern with a dropped ref
            #     was prone to silent skips at loop teardown.
            # (2) Called outside a running loop (process shutdown): skip
            #     the async close entirely. ``httpx.AsyncClient`` is bound
            #     to the loop it was created on (the adapter's long-lived
            #     request loop); driving ``aclose()`` from a *new* loop
            #     here can raise or leak the connection pool because the
            #     pool's transports belong to the original loop. This
            #     branch only runs at process exit, so abandoning the
            #     sockets is harmless — the OS reclaims the fds when the
            #     interpreter exits. The hot-unload path closes on the
            #     correct loop via ``aclose_client()`` before reaching
            #     here, so a genuinely-leaked client is not expected.
            # Prefer ``get_running_loop`` (3.10+ idiom; the older
            # ``get_event_loop`` is deprecated in 3.12 and raises on
            # threads with no loop). When there's a running loop,
            # schedule the close on it and stash the task. Otherwise
            # skip the async close (best-effort) and fall through to
            # subprocess teardown.
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                task = loop.create_task(client.aclose())
                self._pending_aclose = task
                task.add_done_callback(self._clear_pending_aclose)
            else:
                logger.debug(
                    "unload(): no running loop; skipping httpx aclose() "
                    "(client is loop-bound, cannot close from a new loop) "
                    "and proceeding to terminate the SGLang subprocess"
                )
        if self._process is not None:
            logger.info("Shutting down SGLang generation server for %s", self._model_name_or_path)
            _server.terminate_process(self._process)
            self._process = None
        # Release only after the child is down so a concurrent load can't be
        # handed a port the dying child still holds bound.
        _server.release_port(self._port)
        # Guarded rather than unconditional: width one never reserves a
        # collective port, and its teardown must stay exactly as it was.
        if self._reserved_nccl_port is not None:
            _server.release_port(self._reserved_nccl_port)
            self._reserved_nccl_port = None
        self._nccl_port = None
        self._port = None
        self._server_url = None
        self._lora.close()
        self._device = None
        self._cleanup_output_log()

    def _cleanup_output_log(self) -> None:
        """Close + delete the subprocess stdout/stderr log (best-effort, idempotent).

        Without this, one ``sglang_*.log`` leaks into /tmp per load — unbounded
        under LRU-eviction / hot-reload churn — and the open fd is held for the
        subprocess lifetime. Mirrors the MLX sibling's cleanup.
        """
        if self._output_file is not None:
            with contextlib.suppress(OSError):
                self._output_file.close()
            with contextlib.suppress(OSError):
                Path(self._output_file.name).unlink()
            self._output_file = None

    def memory_footprint(self) -> int:
        return self._memory_budget.reserved_bytes if self._process is not None else 0

    def load_required_memory_bytes(self, *, device_type: str, device_total_bytes: int) -> int | None:
        """Return SGLang's startup reservation requirement for load staging."""
        return self._memory_budget.required_bytes(
            device_type=device_type,
            device_total_bytes=device_total_bytes,
        )

    # -- Inference -----------------------------------------------------------

    def _check_loaded(self) -> None:
        if self._server_url is None:
            raise RuntimeError(ERR_NOT_LOADED)
        self._check_engine_alive()

    def _check_engine_alive(self) -> None:
        """Fail a request whose engine child has already exited.

        Without this the adapter never notices. Every request goes on to open a
        connection to a port nobody is listening on, waits out the connect
        timeout and returns a transport error, forever, with no reload and no
        readiness change. On one accelerator that is a wasteful way to say
        "dead". On four it strands four accelerators behind a queue of requests
        that cannot succeed.

        Measured on a four-rank group: a killed rank makes the engine
        refuse health in about 5 seconds, but its process tree takes about 67
        seconds to exit. This check is what turns the rest of that window, and
        everything after it, into one terminal answer rather than a timeout per
        request.

        Raises:
            EngineExitedError: Naming the exit code, so a crash is
                distinguishable from an orderly unload in a log.
        """
        _server.raise_if_engine_exited(self._process, self._served_model_name)

    def engine_exit_code(self) -> int | None:
        return _server.engine_exit_code(self._process)

    async def _get_or_create_http_client(self) -> httpx.AsyncClient:
        """Return the shared client, opening it if this is the first call.

        Must be called from within a running event loop. The first caller
        builds the client under an ``asyncio.Lock``; subsequent callers
        return the cached instance without acquiring the lock again on
        the fast path. The fast-path check is intentionally lock-free
        because it's a pure read of an attribute set under the lock —
        Python's GIL makes that read atomic, and once set the attribute
        never goes back to ``None`` (``unload()`` swaps to a new
        ``None``-then-replace cycle, but a request mid-flight already
        holds its own reference to the previous client).
        """
        client = self._http_client
        if client is not None:
            return client
        # Guard *creation* of the asyncio.Lock with a sync threading.Lock.
        # Without this, two concurrent first callers can both see
        # ``_http_client_lock is None``, each create their own Lock(),
        # assign it (last write wins), and one of them ends up holding
        # a lock that nothing else acquires — silently bypassing the
        # double-check. The threading.Lock is held only across two
        # attribute reads/writes (no awaits inside) so it does not
        # block the event loop in any meaningful way.
        if self._http_client_lock is None:
            with self._http_client_init_lock:
                if self._http_client_lock is None:
                    self._http_client_lock = asyncio.Lock()
        async with self._http_client_lock:
            # Double-checked after acquiring the lock — another caller
            # may have populated the client while we waited.
            if self._http_client is None:
                # ``http2=False``: SGLang's /generate endpoint is HTTP/1.1 only
                # (Python http.server / starlette under the hood). HTTP/2
                # negotiation costs handshake time and gains nothing here.
                # ``max_connections``: cap at 256, enough for the SGLang server
                # worker count (~max_running_requests=48 on Qwen3.5-4B A100)
                # without runaway pool growth.
                self._http_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(
                        connect=_GENERATE_CONNECT_TIMEOUT_S,
                        read=self._request_read_timeout_s,
                        write=_GENERATE_WRITE_TIMEOUT_S,
                        pool=_GENERATE_POOL_TIMEOUT_S,
                    ),
                    http2=False,
                    limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
                )
            return self._http_client

    def preflight_generate(
        self,
        parameters: Mapping[str, Any],
        *,
        stream: bool,
    ) -> GenerationPreflightResult | None:
        """Refuse plain text to a guard model: it answers ``Yes`` or ``No`` only about a rendered conversation."""
        prompt = parameters.get("prompt")
        if (
            self._chat_control_tokens
            and isinstance(prompt, str)
            and not any(token in prompt for token in self._chat_control_tokens)
        ):
            raise GenerationInvalidRequestError("prompt", _GUARD_NEEDS_CHAT_MESSAGE)
        return super().preflight_generate(parameters, stream=stream)

    @leased_generation
    async def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        min_new_tokens: int | None = None,
        grammar: GrammarSpec | None = None,
        seed: int | None = None,
        logit_bias: dict[str, float] | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        n: int | None = None,
        best_of: int | None = None,
        stream: bool = False,
        lora_path: str | None = None,
        images: list[ImageInput] | None = None,
        videos: list[VideoInput] | None = None,
    ) -> AsyncIterator[GenerationChunk]:
        self._check_loaded()

        # Vision input: encode any images into SGLang's top-level ``image_data``
        # field once, then attach to whichever request body we build below. The
        # ``prompt`` is expected to already carry the model's image placeholder
        # tokens (the chat template renders them worker-side). ``None`` when
        # there are no images, keeping the text-only request body unchanged.
        # A photo that must be turned upright is decoded and encoded again, so
        # this runs off the event loop.
        image_data = await asyncio.to_thread(_encode_image_data, images) if images else None
        # SGLang's native /generate treats a request as non-reasoning unless it
        # says otherwise: a grammar then constrains the open thinking block and
        # --enable-strict-thinking never engages. Its chat endpoint derives this
        # from the chat template; here the rendered prompt carries it, either as
        # an open reasoning boundary or, for Gemma 4, as the thinking token of a
        # prompt that leaves the model to open the thought channel.
        require_reasoning = self._reasoning_parser is not None and reasoning_expected_after_prompt(
            prompt, resolve_reasoning_format(None, self)
        )
        video_data = _encode_video_data(videos)

        # Guard verdict thresholding only runs on the single-candidate (n=1)
        # path, so reject multi-candidate sampling up front — otherwise a guard
        # request with n>1 / best_of>1 would silently return an UN-thresholded
        # verdict from the multi-candidate path. Inert for non-guard models.
        if self._guard and ((n is not None and n > 1) or (best_of is not None and best_of > 1)):
            raise ValueError("guard models support single-candidate generation only (n=1, best_of<=1)")
        # Thresholding needs the verdict-token distribution — force logprobs on
        # even if the caller didn't ask. Only affects the n=1 path below.
        if self._guard:
            logprobs = True
            top_logprobs = max(top_logprobs or 0, 20)

        sampling_params: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if self._reasoning_parser in ("gemma4", "muse", "qwen4"):
            # Gemma 4's and Muse Glimmer's private reasoning boundaries use
            # special channel tokens, and Qwen4 marks ``<think>``/``</think>``
            # and ``<tool_call>`` as special. SGLang's default detokenization drops
            # those tokens from the native /generate text while leaving the
            # ordinary labels and reasoning body visible, so SIE's family-aware
            # privacy filter can no longer identify the block. Preserve the
            # markers at this internal boundary; every public generation
            # surface removes the complete reasoning block before returning
            # content to the caller.
            sampling_params["skip_special_tokens"] = False
        # SGLang accepts ``top_k`` (int) and ``repetition_penalty`` (float)
        # natively under ``sampling_params``. Forward only when the gateway
        # provided a value so model defaults stay in effect otherwise.
        if top_k is not None:
            sampling_params["top_k"] = top_k
        if repetition_penalty is not None:
            sampling_params["repetition_penalty"] = repetition_penalty
        # SGLang ``sampling_params["min_new_tokens"]`` — minimum tokens
        # before stop. Plumbed end-to-end from the gateway's chat
        # ``min_tokens`` knob (workaround for Qwen3.6's first-token-EOS
        # bug under greedy decode).
        if min_new_tokens is not None:
            if min_new_tokens > max_new_tokens:
                raise ValueError(f"min_new_tokens ({min_new_tokens}) must not exceed max_new_tokens ({max_new_tokens})")
            sampling_params["min_new_tokens"] = min_new_tokens
        # SGLang accepts both penalty knobs natively under
        # ``sampling_params`` with the same names OpenAI uses. Pass them
        # through only when the gateway provided a value so model
        # defaults stay in effect for the typical no-penalty request.
        if frequency_penalty is not None:
            sampling_params["frequency_penalty"] = frequency_penalty
        if presence_penalty is not None:
            sampling_params["presence_penalty"] = presence_penalty
        # OpenAI ``seed`` → SGLang ``sampling_params["sampling_seed"]``.
        # SGLang only applies this value when the server is launched with
        # ``--enable-deterministic-inference``; otherwise it is accepted but
        # has no sampling effect.
        if seed is not None:
            sampling_params["sampling_seed"] = seed
        # OpenAI ``logit_bias`` → SGLang ``sampling_params["logit_bias"]``.
        # SGLang accepts the same ``{token_id_str: float}`` shape OpenAI
        # uses, so we forward verbatim.
        if logit_bias:
            sampling_params["logit_bias"] = logit_bias
        # Multi-LoRA: ``lora_path`` is a **top-level** ``/generate`` field in
        # SGLang 0.5.10 (NOT a sampling param — SamplingParams rejects it),
        # alongside ``return_logprob``. Added to the request bodies below.
        # Merge default sampling from model config (request fields win).
        for k, v in self._default_sampling.items():
            if grammar is not None and k == "min_new_tokens":
                continue
            sampling_params.setdefault(k, v)
        # A profile-level minimum is a soft default, while the request's
        # ``max_new_tokens`` is a hard caller limit. Cap the default to that
        # limit so short health checks and legitimate one-token requests do
        # not send SGLang an impossible ``min_new_tokens > max_new_tokens``
        # combination. An explicit caller minimum is validated above instead
        # of being silently rewritten.
        if min_new_tokens is None:
            default_min_new_tokens = sampling_params.get("min_new_tokens")
            if (
                isinstance(default_min_new_tokens, int)
                and not isinstance(default_min_new_tokens, bool)
                and default_min_new_tokens > max_new_tokens
            ):
                sampling_params["min_new_tokens"] = max_new_tokens

        stop_list = list(stop or [])
        stop_list.extend(s for s in self._stop_tokens if s not in stop_list)
        if stop_list:
            sampling_params["stop"] = stop_list

        # Forward the structured-output spec to SGLang.
        # SGLang's ``/generate`` accepts ``json_schema``, ``regex``, and
        # ``ebnf`` as ``sampling_params`` fields when launched with
        # ``--grammar-backend outlines``. The worker has already
        # cache-validated the compile via :func:`compile_outlines`, so
        # any failure here is genuinely a backend bug — SGLang surfaces
        # it as HTTP 500 which becomes a ``finish_reason: "error"``
        # chunk via the existing exception handler.
        if grammar is not None:
            if grammar.kind == "json_schema":
                # SGLang's Outlines backend expects the schema either
                # as a JSON-encoded string or as a dict — newer versions
                # accept both. JSON-encoding is safer across the wire
                # (no surprises around msgpack ↔ dict identity).
                sampling_params["json_schema"] = json.dumps(grammar.value)
            elif grammar.kind == "regex":
                sampling_params["regex"] = grammar.value
            elif grammar.kind == "ebnf":
                # SGLang accepts EBNF only on EBNF-capable backends
                # (``xgrammar``/``llguidance``) — the default ``outlines``
                # backend skips/fails it. Models must therefore only
                # advertise ``"ebnf"`` in their grammar capabilities when
                # their profile pins such a backend (gated by the gateway
                # capability check + the profile-backend consistency test).
                # The gateway has size-capped the source via ``MAX_EBNF_LEN``;
                # further compile-time validation happens inside the backend.
                sampling_params["ebnf"] = grammar.value
            elif grammar.kind == "structural_tag":
                # Built by the worker for ``strict`` function tools and only on
                # an XGrammar backend, which compiles SGLang's ``structural_tag``.
                sampling_params["structural_tag"] = meteorjson.dumps(grammar.value).decode()

        thinking_budget = self._thinking_budget_spec(prompt) if require_reasoning else None
        if thinking_budget is not None:
            sampling_params["custom_params"] = {THINKING_BUDGET_PARAM: thinking_budget}

        # Multi-candidate (``n > 1`` and/or ``best_of``): ask SGLang for all
        # candidates in one non-streaming call (``sampling_params["n"]`` → native
        # parallel sampling) and emit them as one terminal chunk's ``candidates``
        # array. For ``best_of`` we generate ``best_of`` candidates, rank by
        # cumulative logprob, and return the top ``n`` (re-indexed). Reuses
        # SGLang's batched sampling and avoids interleaving N streams through the
        # gateway aggregator. ``best_of`` is non-streaming only; ``n>1`` is
        # supported on both paths (streaming branch directly below).
        return_count = n if (n is not None and n >= 1) else 1

        # Streaming multi-candidate (``n>1 && stream``): drive SGLang's streaming
        # ``/generate`` with ``sampling_params["n"]`` and fan the per-index events
        # out as per-candidate delta chunks tagged with ``choice_index``. SGLang
        # emits cumulative ``text`` per ``index`` on each event; we diff to a
        # delta. Per-choice terminals carry their own ``finish_reason`` /
        # ``logprobs`` (done=False so they ride the regular delta path); a final
        # ``done=True`` global terminal closes the stream and carries aggregate
        # usage. (``best_of`` is non-streaming — the gateway rejects
        # ``best_of && stream`` — so it never reaches here.)
        if stream and return_count > 1:
            sp = dict(sampling_params)
            sp["n"] = return_count
            rid = uuid.uuid4().hex
            sbody: dict[str, Any] = {
                "text": prompt,
                "sampling_params": sp,
                "stream": True,
                "rid": rid,
            }
            if lora_path:
                sbody["lora_path"] = lora_path
            if image_data:
                sbody["image_data"] = image_data
            if require_reasoning:
                sbody["require_reasoning"] = True
            if thinking_budget is not None:
                sbody["custom_logit_processor"] = THINKING_BUDGET_PROCESSOR
            if video_data:
                sbody["video_data"] = video_data
            if logprobs:
                sbody["return_logprob"] = True
                # Without this SGLang omits the decoded token TEXT from
                # output_(top_)logprobs (entries are [logprob, token_id, None]),
                # so the OpenAI ``token`` field comes back empty and the guard
                # verdict thresholding cannot match ``yes``/``no``.
                sbody["return_text_in_logprobs"] = True
                if top_logprobs is not None and top_logprobs > 0:
                    sbody["top_logprobs_num"] = top_logprobs
            sclient = await self._get_or_create_http_client()
            last_text: dict[int, str] = {}
            completed_candidates: set[int] = set()
            # Per-candidate logprob watermark: SGLang's
            # ``meta_info.output_token_logprobs`` is a per-candidate cumulative
            # list growing across events for that index. Slicing
            # ``[surfaced[idx]:]`` per event yields exactly the new entries
            # introduced on this event for that candidate. Mirrors the
            # single-candidate cursor at line ~1013.
            logprobs_surfaced: dict[int, int] = {}
            prompt_tokens: int | None = None
            cached_tokens: int | None = None
            total_completion = 0
            emitted_first = False
            terminal_yielded = False
            try:
                async with sclient.stream("POST", f"{self._server_url}/generate", json=sbody) as sresp:
                    await _raise_for_sglang_http_error(sresp, grammar=grammar, grammar_backend=self._grammar_backend)
                    async for raw_line in sresp.aiter_lines():
                        line = raw_line.strip()
                        if line.startswith("data:"):
                            line = line[len("data:") :].strip()
                        if not line or line == "[DONE]":
                            continue
                        try:
                            event = json.loads(line, object_pairs_hook=_unique_json_object)
                        except json.JSONDecodeError:
                            continue
                        _raise_for_sglang_event_error(event, grammar=grammar, grammar_backend=self._grammar_backend)
                        idx = event.get("index")
                        if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < return_count:
                            raise GenerationError("SGLang /generate returned an invalid candidate index")
                        if idx in completed_candidates:
                            raise GenerationError("SGLang /generate returned an event after the candidate terminal")
                        cumulative = event.get("text", "")
                        if not isinstance(cumulative, str):
                            cumulative = last_text.get(idx, "")
                        delta = cumulative[len(last_text.get(idx, "")) :]
                        last_text[idx] = cumulative
                        meta = event.get("meta_info") or {}
                        if prompt_tokens is None and isinstance(meta.get("prompt_tokens"), int):
                            prompt_tokens = meta["prompt_tokens"]
                            cached_tokens = _cached_prompt_tokens(meta, prompt_tokens)
                        fr = meta.get("finish_reason")
                        fr_type = fr.get("type") if isinstance(fr, dict) else fr
                        candidate_done = fr_type is not None
                        if candidate_done:
                            completed_candidates.add(idx)
                        if candidate_done and isinstance(meta.get("completion_tokens"), int):
                            total_completion += meta["completion_tokens"]
                        # Per-candidate logprob slice — same shape conversion as the
                        # single-candidate path (`_chunk_from_sglang_event`), but
                        # the cursor is keyed by candidate index so each candidate
                        # gets its own monotonic slice.
                        chunk_logprobs: tuple[dict[str, Any], ...] | None = None
                        if logprobs and isinstance(meta, dict):
                            all_token_lp = meta.get("output_token_logprobs")
                            all_top_lp = meta.get("output_top_logprobs")
                            prior = logprobs_surfaced.get(idx, 0)
                            if isinstance(all_token_lp, list) and len(all_token_lp) > prior:
                                new_slice = all_token_lp[prior:]
                                new_top_slice = (
                                    all_top_lp[prior:]
                                    if isinstance(all_top_lp, list) and len(all_top_lp) >= len(all_token_lp)
                                    else [None] * len(new_slice)
                                )
                                built: list[dict[str, Any]] = []
                                for token_entry, top_entry in zip(new_slice, new_top_slice, strict=False):
                                    tok_lp, _tok_id, tok_text = _unpack_sglang_token_logprob(token_entry)
                                    if tok_lp is None:
                                        continue
                                    top_list: list[dict[str, Any]] = []
                                    if isinstance(top_entry, list):
                                        for top_token in top_entry:
                                            t_lp, _t_id, t_text = _unpack_sglang_token_logprob(top_token)
                                            if t_lp is None:
                                                continue
                                            top_list.append(
                                                {
                                                    "token": t_text or "",
                                                    "logprob": float(t_lp),
                                                    "bytes": list((t_text or "").encode("utf-8")),
                                                }
                                            )
                                    built.append(
                                        {
                                            "token": tok_text or "",
                                            "logprob": float(tok_lp),
                                            "bytes": list((tok_text or "").encode("utf-8")),
                                            "top_logprobs": top_list,
                                        }
                                    )
                                if built:
                                    chunk_logprobs = tuple(built)
                                # Advance to the cumulative reported length rather
                                # than incrementing by ``len(built)`` so a skipped
                                # malformed entry does not re-surface next event.
                                logprobs_surfaced[idx] = len(all_token_lp)
                        if not delta and not candidate_done and not chunk_logprobs:
                            continue
                        is_first = bool(delta) and not emitted_first
                        emitted_first = emitted_first or bool(delta)
                        yield GenerationChunk(
                            text_delta=delta,
                            done=False,
                            is_first=is_first,
                            finish_reason=cast("FinishReason | None", fr_type if candidate_done else None),
                            choice_index=idx,
                            logprobs=chunk_logprobs,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=_token_count(meta, "completion_tokens"),
                            cached_tokens=cached_tokens,
                        )
                if len(completed_candidates) != return_count:
                    raise GenerationError("SGLang /generate ended before all candidates completed")
                # Single global terminal closes the multi-candidate stream (carries
                # aggregate usage). Each candidate already received its own
                # ``finish_reason`` on the per-choice completion chunk above; this
                # terminal is the stream-level "all candidates done" signal that
                # drives the processor's loop break and the gateway's [DONE].
                terminal_yielded = True
                yield GenerationChunk(
                    text_delta="",
                    done=True,
                    finish_reason="stop",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=total_completion,
                    cached_tokens=cached_tokens,
                )
            except (GeneratorExit, asyncio.CancelledError):
                if not terminal_yielded:
                    self._spawn_abort_request_if_live(sclient, rid)
                raise
            return

        gen_count = best_of if (best_of is not None and best_of > 1) else return_count
        if gen_count > 1:
            # Rank only when over-generating (best_of > the returned count);
            # ranking needs per-candidate logprobs from SGLang.
            rank = best_of is not None and best_of > return_count
            sp = dict(sampling_params)
            sp["n"] = gen_count
            nbody: dict[str, Any] = {"text": prompt, "sampling_params": sp, "stream": False}
            if lora_path:
                nbody["lora_path"] = lora_path
            if image_data:
                nbody["image_data"] = image_data
            if require_reasoning:
                nbody["require_reasoning"] = True
            if thinking_budget is not None:
                nbody["custom_logit_processor"] = THINKING_BUDGET_PROCESSOR
            if video_data:
                nbody["video_data"] = video_data
            if logprobs or rank:
                nbody["return_logprob"] = True
                # Surface decoded token text (see streaming body below) so the
                # OpenAI ``token`` field is populated and guard thresholding works.
                nbody["return_text_in_logprobs"] = True
                if top_logprobs is not None and top_logprobs > 0:
                    nbody["top_logprobs_num"] = top_logprobs
            nclient = await self._get_or_create_http_client()
            async with nclient.stream("POST", f"{self._server_url}/generate", json=nbody) as nresp:
                await _raise_for_sglang_http_error(nresp, grammar=grammar, grammar_backend=self._grammar_backend)
                await nresp.aread()
                results = nresp.json(object_pairs_hook=_unique_json_object)
            # SGLang returns a list of ``n`` result objects for ``n > 1``;
            # tolerate a single dict defensively.
            if isinstance(results, dict):
                results = [results]
            if not isinstance(results, list):
                raise GenerationError("SGLang /generate returned an invalid candidate list")
            for result in results:
                _raise_for_sglang_event_error(
                    result, grammar=grammar, grammar_backend=self._grammar_backend, terminal=True
                )
            if len(results) != gen_count:
                raise GenerationError("SGLang /generate returned an incorrect candidate count")
            if rank:
                # Highest cumulative token-logprob first; keep the top return_count.
                results = sorted(results, key=_cumulative_logprob, reverse=True)[:return_count]
            candidates: list[dict[str, Any]] = []
            total_completion = 0
            prompt_tokens: int | None = None
            cached_tokens: int | None = None
            for r in results:
                meta = r.get("meta_info", {}) if isinstance(r, dict) else {}
                fr = meta.get("finish_reason")
                fr_type = fr.get("type") if isinstance(fr, dict) else fr
                if prompt_tokens is None and isinstance(meta.get("prompt_tokens"), int):
                    prompt_tokens = meta["prompt_tokens"]
                    cached_tokens = _cached_prompt_tokens(meta, prompt_tokens)
                if isinstance(meta.get("completion_tokens"), int):
                    total_completion += meta["completion_tokens"]
                # Per-candidate logprobs: only emit when the request
                # asked for them. ``return_logprob`` is also set for
                # ``best_of`` ranking; do NOT surface the ranking-only
                # logprobs to the client — that would make ``logprobs:
                # false`` requests sprout a ``logprobs`` payload.
                cand_logprobs: list[dict[str, Any]] | None = None
                if logprobs and isinstance(meta, dict):
                    all_token_lp = meta.get("output_token_logprobs")
                    all_top_lp = meta.get("output_top_logprobs")
                    if isinstance(all_token_lp, list) and all_token_lp:
                        top_iter: list[Any]
                        if isinstance(all_top_lp, list) and len(all_top_lp) >= len(all_token_lp):
                            top_iter = list(all_top_lp)
                        else:
                            top_iter = [None] * len(all_token_lp)
                        built: list[dict[str, Any]] = []
                        for token_entry, top_entry in zip(all_token_lp, top_iter, strict=False):
                            tok_lp, _tok_id, tok_text = _unpack_sglang_token_logprob(token_entry)
                            if tok_lp is None:
                                continue
                            top_list: list[dict[str, Any]] = []
                            if isinstance(top_entry, list):
                                for top_token in top_entry:
                                    t_lp, _t_id, t_text = _unpack_sglang_token_logprob(top_token)
                                    if t_lp is None:
                                        continue
                                    top_list.append(
                                        {
                                            "token": t_text or "",
                                            "logprob": float(t_lp),
                                            "bytes": list((t_text or "").encode("utf-8")),
                                        }
                                    )
                            built.append(
                                {
                                    "token": tok_text or "",
                                    "logprob": float(tok_lp),
                                    "bytes": list((tok_text or "").encode("utf-8")),
                                    "top_logprobs": top_list,
                                }
                            )
                        if built:
                            cand_logprobs = built
                candidates.append(
                    {
                        "text": r.get("text", "") if isinstance(r, dict) else "",
                        "finish_reason": fr_type,
                        "logprobs": cand_logprobs,
                    }
                )
            yield GenerationChunk(
                text_delta="",
                done=True,
                finish_reason="stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=total_completion,
                cached_tokens=cached_tokens,
                candidates=tuple(candidates),
            )
            return

        # rid lets us best-effort cancel mid-stream via /abort_request.
        rid = uuid.uuid4().hex
        body: dict[str, Any] = {
            "text": prompt,
            "sampling_params": sampling_params,
            "stream": True,
            "rid": rid,
        }
        # Multi-LoRA: select the adapter by served-name. Top-level field (NOT a
        # sampling param — SGLang 0.5.10's SamplingParams rejects ``lora_path``;
        # verified on L4). Empirically applies the adapter in-batch per request.
        if lora_path:
            body["lora_path"] = lora_path
        if image_data:
            body["image_data"] = image_data
        if require_reasoning:
            body["require_reasoning"] = True
        if thinking_budget is not None:
            body["custom_logit_processor"] = THINKING_BUDGET_PROCESSOR
        if video_data:
            body["video_data"] = video_data
        # OpenAI ``logprobs`` → SGLang ``return_logprob`` (top-level body
        # flag, not under sampling_params). ``top_logprobs`` →
        # ``top_logprobs_num``. SGLang surfaces them under
        # ``meta_info.output_token_logprobs`` /
        # ``meta_info.output_top_logprobs`` on each stream event; the
        # chunk translator below converts to the OpenAI ``choices[i]
        # .logprobs.content`` shape.
        if logprobs:
            body["return_logprob"] = True
            # SGLang only includes the decoded token TEXT in
            # output_(top_)logprobs when this is set; without it the entries are
            # [logprob, token_id, None] and the OpenAI ``token`` field (and the
            # guard ``yes``/``no`` verdict match) sees only empty strings.
            body["return_text_in_logprobs"] = True
            if top_logprobs is not None and top_logprobs > 0:
                body["top_logprobs_num"] = top_logprobs

        # Adapter-level TTFT/TPOT timer. Started here (just
        # before the upstream HTTP request) so the worker-side TTFT
        # measures the same window the gateway labels "publish → first
        # chunk", minus the NATS hop. ``finalize`` is invoked in the
        # finally block so cancellation paths still emit TPOT if at
        # least one non-empty chunk was produced. The ``grammar`` label
        # mirrors the gateway side so the overhead-attribution panel can
        # subtract worker latency from gateway latency per mode.
        grammar_label = "none" if grammar is None else grammar.kind
        stream_timer = GenerationStreamTimer(self._served_model_name, grammar=grammar_label)
        terminal_prompt_tokens: int | None = None
        terminal_completion_tokens: int | None = None

        # Use the shared client. The httpx client outlives the generator
        # (it's process-lifetime once opened) so we do NOT enter it via
        # ``async with`` — we just borrow a reference. Cancellation /
        # GeneratorExit still cleans up the stream context below.
        client = await self._get_or_create_http_client()
        terminal_yielded = False
        try:
            async with client.stream("POST", f"{self._server_url}/generate", json=body) as response:
                await _raise_for_sglang_http_error(response, grammar=grammar, grammar_backend=self._grammar_backend)

                last_cumulative_text = ""
                first_yield_done = False
                # Number of token-logprob entries already surfaced
                # on prior chunks. SGLang accumulates them on
                # ``meta_info.output_token_logprobs`` (a flat list,
                # one entry per output token, growing each event),
                # so we slice off the tail-since-last-event each
                # round to build per-chunk OpenAI-shape logprobs.
                logprobs_surfaced = 0
                guard_active = bool(self._guard)
                guard_resolved = False

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith("data:"):
                        line = line[len("data:") :].strip()
                    if not line or line == "[DONE]":
                        continue
                    try:
                        event = json.loads(line, object_pairs_hook=_unique_json_object)
                    except json.JSONDecodeError:
                        logger.warning("SGLang stream: skipping non-JSON line")
                        continue

                    _raise_for_sglang_event_error(event, grammar=grammar, grammar_backend=self._grammar_backend)
                    chunk = _chunk_from_sglang_event(
                        event,
                        previous_cumulative_text=last_cumulative_text,
                        first_yield_done=first_yield_done,
                        logprobs_enabled=logprobs,
                        logprobs_surfaced=logprobs_surfaced,
                    )
                    if chunk is None:
                        continue
                    last_cumulative_text = (
                        event.get("text", last_cumulative_text)
                        if isinstance(event.get("text"), str)
                        else last_cumulative_text
                    )
                    if chunk.text_delta and not first_yield_done:
                        first_yield_done = True
                    if chunk.done:
                        terminal_yielded = True
                        terminal_prompt_tokens = chunk.prompt_tokens
                        terminal_completion_tokens = chunk.completion_tokens
                    # Advance to SGLang's cumulative reported length rather
                    # than incrementing by ``len(chunk.logprobs)``: the
                    # translator may skip malformed entries, and that
                    # delta would silently re-emit them on the next event.
                    if logprobs:
                        event_meta = event.get("meta_info") if isinstance(event, dict) else None
                        if isinstance(event_meta, dict):
                            cumulative_lp = event_meta.get("output_token_logprobs")
                            if isinstance(cumulative_lp, list):
                                logprobs_surfaced = max(logprobs_surfaced, len(cumulative_lp))
                    if guard_active:
                        if chunk.error_code is not None or chunk.finish_reason in ("error", "cancelled"):
                            chunk = dataclasses.replace(chunk, text_delta="", is_first=False, logprobs=None)
                        elif not guard_resolved:
                            guard_lp_buffer = _guard_verdict_logprobs(event)
                            verdict = _thresholded_verdict(guard_lp_buffer, self._guard)
                            if verdict is not None:
                                guard_resolved = True
                                chunk = dataclasses.replace(chunk, text_delta=verdict, is_first=True, logprobs=None)
                            elif chunk.done:
                                chunk = dataclasses.replace(
                                    chunk,
                                    text_delta="",
                                    is_first=False,
                                    logprobs=None,
                                    finish_reason="error",
                                    error_code="invalid_guard_verdict",
                                    error_message="guard model did not produce a valid thresholded verdict",
                                )
                            else:
                                chunk = dataclasses.replace(chunk, text_delta="", is_first=False, logprobs=None)
                        else:
                            chunk = dataclasses.replace(chunk, text_delta="", is_first=False, logprobs=None)
                    stream_timer.mark_yield(has_text=bool(chunk.text_delta))
                    yield chunk
                    if chunk.done:
                        break

                if not terminal_yielded:
                    raise RuntimeError("SGLang stream terminated without terminal event")
        except (GeneratorExit, asyncio.CancelledError):
            # Caller dropped the iterator (cancellation / aclose). Issue a
            # best-effort POST to /abort_request so SGLang frees the slot
            # promptly. CRITICAL: do NOT ``await`` the abort here. The
            # streaming processor tears this iterator down via
            # ``asyncio.wait_for(chunks_iter.aclose(), timeout=2.0)`` and
            # ``aclose()`` drives this very handler — so awaiting a 5s POST
            # would be cancelled by the 2s teardown cap exactly when SGLang
            # is slow, orphaning the generation (it keeps holding KV/GPU).
            # Awaiting here would also risk ``RuntimeError: async generator
            # ignored GeneratorExit`` if the await is interrupted. Instead
            # we spawn the abort as an independent, tracked background task
            # (bounded by ``_ABORT_REQUEST_TIMEOUT_S`` < the 2s cap) on the
            # adapter's long-lived loop and re-raise cancellation cleanly.
            # The shared client is reused so the abort piggybacks on an
            # existing connection rather than paying a fresh TCP handshake.
            # If a concurrent ``unload()`` / ``aclose_client()`` already
            # closed the shared client, posting through it raises (suppressed
            # in ``_abort_request``) and the abort silently no-ops, leaking
            # the SGLang GPU slot until SGLang's own timeout. Skip the abort
            # in that case — there is no live client to drive it.
            if not terminal_yielded:
                self._spawn_abort_request_if_live(client, rid)
            raise
        finally:
            # Emit TPOT regardless of normal completion vs cancellation.
            # ``finalize`` is a no-op if no non-empty chunks were observed.
            stream_timer.finalize(
                prompt_tokens=terminal_prompt_tokens,
                completion_tokens=terminal_completion_tokens,
            )


def _token_count(meta: Any, name: str) -> int | None:
    count = meta.get(name) if isinstance(meta, dict) else None
    return int(count) if isinstance(count, int) else None


def _cached_prompt_tokens(meta: Any, prompt_tokens: int | None) -> int | None:
    """Read SGLang's per-request prefix-cache hit count from ``meta_info``.

    ``meta_info.cached_tokens`` counts the prompt tokens SGLang served from
    its radix cache instead of prefilling. It is clamped to ``prompt_tokens``
    so a usage block never reports more cached than total input tokens.
    """
    if not isinstance(meta, dict):
        return None
    cached = meta.get("cached_tokens")
    if not isinstance(cached, int) or isinstance(cached, bool) or cached < 0:
        return None
    if prompt_tokens is not None:
        return min(cached, prompt_tokens)
    return cached


def _guard_verdict_logprobs(event: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    meta = event.get("meta_info")
    if not isinstance(meta, dict):
        return ()
    tokens, top = meta.get("output_token_logprobs"), meta.get("output_top_logprobs")
    if not isinstance(tokens, list) or not isinstance(top, list):
        return ()
    entries: list[dict[str, Any]] = []
    for index, token in enumerate(tokens[:_GUARD_VERDICT_SCAN_POSITIONS]):
        if index >= len(top):
            return ()
        alternatives = top[index]
        if not isinstance(alternatives, list):
            return ()
        parsed: list[dict[str, Any]] = []
        for raw in [token, *alternatives]:
            if not isinstance(raw, (list, tuple)) or len(raw) < 3 or not isinstance(raw[2], str):
                return ()
            value = raw[0]
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value > 0:
                return ()
            parsed.append({"token": raw[2], "logprob": value, "bytes": list(raw[2].encode("utf-8"))})
        entries.append({**parsed[0], "top_logprobs": parsed[1:]})
        if parsed[0]["token"].strip().lower() in ("yes", "no"):
            break
    return tuple(entries)


def _p_unsafe_from_entry(entry: Any) -> float | None:
    """``P(unsafe)`` from one OpenAI-shape content token's ``top_logprobs``.

    Renormalises ``exp(lp_yes)/(exp(lp_yes)+exp(lp_no))`` over the ``yes``/``no``
    verdict tokens in this single position. Both probabilities are required.
    """
    if not isinstance(entry, dict) or str(entry.get("token") or "").strip().lower() not in ("yes", "no"):
        return None
    lp_yes: float | None = None
    lp_no: float | None = None
    for top in [entry, *(entry.get("top_logprobs") or [])]:
        if not isinstance(top, dict):
            continue
        tok = str(top.get("token") or "").strip().lower()
        val = top.get("logprob")
        if tok not in ("yes", "no"):
            continue
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val > 0:
            return None
        if tok == "yes":
            lp_yes = val if lp_yes is None else max(lp_yes, val)
        elif tok == "no":
            lp_no = val if lp_no is None else max(lp_no, val)
    if lp_yes is None or lp_no is None:
        return None
    offset = max(lp_yes, lp_no)
    ey = math.exp(lp_yes - offset)
    en = math.exp(lp_no - offset)
    return ey / (ey + en) if (ey + en) > 0 else None


def _p_unsafe_from_verdict_logprobs(
    chunk_logprobs: Any, scan_positions: int = _GUARD_VERDICT_SCAN_POSITIONS
) -> float | None:
    """``P(unsafe)`` from a guard verdict chunk's logprobs, or ``None``.

    ``chunk_logprobs`` is the OpenAI ``content`` shape this adapter builds —
    ``({"token", "logprob", "top_logprobs": [{"token", "logprob"}, ...]}, ...)``.
    Scans the first up-to ``scan_positions`` content tokens for the first sampled
    ``yes``/``no`` verdict and validates its distribution, then
    renormalises ``exp(lp_yes)/(exp(lp_yes)+exp(lp_no))`` over those two tokens.
    Scanning past position 0 keeps a leading whitespace/punctuation/preamble
    token from hiding the verdict, matching the eval runner's ``content[:3]``
    scan. ``None`` when no verdict token appears in range.
    """
    if not chunk_logprobs:
        return None
    for entry in chunk_logprobs[:scan_positions]:
        if isinstance(entry, dict) and str(entry.get("token") or "").strip().lower() in ("yes", "no"):
            return _p_unsafe_from_entry(entry)
    return None


def _thresholded_verdict(
    chunk_logprobs: Any,
    guard: dict[str, Any],
    scan_positions: int = _GUARD_VERDICT_SCAN_POSITIONS,
) -> str | None:
    """The guard's thresholded verdict token, or ``None`` for an invalid verdict.

    ``guard`` is ``{"threshold": float, "positive": "Yes", "negative": "No"}``
    (positive/negative default to Yes/No). Returns the ``positive`` label iff
    ``P(unsafe) >= threshold``, else ``negative``; ``None`` when P(unsafe) can't
    be computed from valid verdict logprobs within ``scan_positions``.
    """
    p_unsafe = _p_unsafe_from_verdict_logprobs(chunk_logprobs, scan_positions)
    if p_unsafe is None:
        return None
    threshold = guard.get("threshold")
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        return None
    positive = str(guard.get("positive") or "Yes")
    negative = str(guard.get("negative") or "No")
    return positive if p_unsafe >= float(threshold) else negative


def _cumulative_logprob(result: Any) -> float:
    """Sum a candidate's per-token output logprobs (for ``best_of`` ranking).

    SGLang's ``meta_info.output_token_logprobs`` is a list of
    ``[logprob, token_id, ...]`` entries; we sum the leading logprob. A candidate
    with no/garbled logprobs scores ``-inf`` so it ranks last rather than
    crashing the sort (graceful fallback if SGLang returned no logprobs).
    """
    if not isinstance(result, dict):
        return float("-inf")
    meta = result.get("meta_info")
    if not isinstance(meta, dict):
        return float("-inf")
    lps = meta.get("output_token_logprobs")
    if not isinstance(lps, list) or not lps:
        return float("-inf")
    total = 0.0
    for entry in lps:
        if isinstance(entry, (list, tuple)) and entry and isinstance(entry[0], (int, float)):
            total += float(entry[0])
    return total


def _chunk_from_sglang_event(
    event: Any,
    *,
    previous_cumulative_text: str,
    first_yield_done: bool,
    logprobs_enabled: bool = False,
    logprobs_surfaced: int = 0,
) -> GenerationChunk | None:
    """Translate one SGLang stream event into a :class:`GenerationChunk`.

    SGLang emits cumulative ``text`` on every event (not per-token deltas),
    so we diff against the last observed cumulative text to compute the
    delta. The terminal event has ``meta_info.finish_reason`` populated.

    When ``logprobs_enabled`` is True, the translator slices SGLang's
    ``meta_info.output_token_logprobs`` (and ``output_top_logprobs``,
    when ``top_logprobs_num`` was requested) from
    ``logprobs_surfaced`` to the current event length, producing the
    OpenAI ``ChatCompletionTokenLogprob`` shape for the tokens
    introduced by *this* event.
    """
    _raise_for_sglang_event_error(event)
    if not isinstance(event, dict):
        return None
    cumulative = event.get("text", "")
    if not isinstance(cumulative, str):
        cumulative = ""

    delta = ""
    if cumulative.startswith(previous_cumulative_text):
        # Normal monotonic growth: SGLang's cumulative buffer extends the
        # text we last saw, so the delta is just the new suffix.
        delta = cumulative[len(previous_cumulative_text) :]
    else:
        # Non-monotonic cumulative text: SGLang reported a buffer that is
        # NOT an extension of what we already streamed (it diverged or is
        # shorter). Emitting ``cumulative`` whole here would duplicate the
        # previously-streamed prefix onto the wire. There is no safe delta
        # to emit, so skip this event's text entirely (``delta`` stays
        # ""). A terminal event still produces its terminal chunk below
        # (with an empty text delta); a non-terminal event is dropped by
        # the ``not delta and not chunk_logprobs`` guard further down.
        logger.warning(
            "SGLang stream: non-monotonic cumulative text (len prev=%d, len cur=%d, "
            "current is not a prefix-extension); skipping delta to avoid duplicate output",
            len(previous_cumulative_text),
            len(cumulative),
        )

    meta = event.get("meta_info") or {}
    raw_finish = meta.get("finish_reason") if isinstance(meta, dict) else None
    if isinstance(raw_finish, dict):
        raw_finish = raw_finish.get("type")
    is_terminal = raw_finish is not None or bool(event.get("finished"))

    is_first = (not first_yield_done) and bool(delta)

    # OpenAI-shape per-token logprobs for the slice of tokens this event
    # added. SGLang's flat shape is ``[(logprob, token_id, token_text),
    # ...]`` for the bottom list and ``[[(lp, tid, tt), ...], ...]`` for
    # the top-k list. We surface whatever SGLang gave us and tolerate a
    # different inner shape on newer versions (skip the entry rather
    # than raise — partial logprobs are a UX papercut, not a bug).
    chunk_logprobs: tuple[dict[str, Any], ...] | None = None
    if logprobs_enabled and isinstance(meta, dict):
        all_token_lp = meta.get("output_token_logprobs")
        all_top_lp = meta.get("output_top_logprobs")
        if isinstance(all_token_lp, list) and len(all_token_lp) > logprobs_surfaced:
            new_slice = all_token_lp[logprobs_surfaced:]
            new_top_slice = (
                all_top_lp[logprobs_surfaced:]
                if isinstance(all_top_lp, list) and len(all_top_lp) >= len(all_token_lp)
                else [None] * len(new_slice)
            )
            built: list[dict[str, Any]] = []
            for token_entry, top_entry in zip(new_slice, new_top_slice, strict=False):
                tok_lp, _tok_id, tok_text = _unpack_sglang_token_logprob(token_entry)
                if tok_lp is None:
                    continue
                top_list: list[dict[str, Any]] = []
                if isinstance(top_entry, list):
                    for top_token in top_entry:
                        t_lp, _t_id, t_text = _unpack_sglang_token_logprob(top_token)
                        if t_lp is None:
                            continue
                        top_list.append(
                            {
                                "token": t_text or "",
                                "logprob": float(t_lp),
                                "bytes": list((t_text or "").encode("utf-8")),
                            }
                        )
                built.append(
                    {
                        "token": tok_text or "",
                        "logprob": float(tok_lp),
                        "bytes": list((tok_text or "").encode("utf-8")),
                        "top_logprobs": top_list,
                    }
                )
            if built:
                chunk_logprobs = tuple(built)

    if not is_terminal and not delta and not chunk_logprobs:
        # No new text or logprobs and not terminal — skip
        # (keeps NATS message rate down).
        return None

    prompt_tokens = _token_count(meta, "prompt_tokens")
    return GenerationChunk(
        text_delta=delta,
        done=is_terminal,
        is_first=is_first,
        finish_reason=cast("Literal['stop', 'length']", raw_finish) if is_terminal else None,
        prompt_tokens=prompt_tokens,
        completion_tokens=_token_count(meta, "completion_tokens"),
        cached_tokens=_cached_prompt_tokens(meta, prompt_tokens),
        logprobs=chunk_logprobs,
    )


def _unpack_sglang_token_logprob(entry: Any) -> tuple[float | None, int | None, str | None]:
    """Unpack a single SGLang token-logprob entry.

    SGLang has shipped two shapes across recent versions: a 3-tuple
    ``(logprob, token_id, token_text)`` and a 2-tuple
    ``(logprob, token_id)`` (with the token text reconstructable from
    the tokenizer). We support both and silently fall back to ``None``
    fields when SGLang ships a shape we don't recognise (logprobs
    surface for diagnostics; a partial result is still useful).
    """
    if isinstance(entry, list | tuple):
        if len(entry) >= 3:
            lp, tid, text = entry[0], entry[1], entry[2]
            return (
                float(lp) if isinstance(lp, int | float) else None,
                int(tid) if isinstance(tid, int) else None,
                str(text) if isinstance(text, str) else None,
            )
        if len(entry) == 2:
            lp, tid = entry
            return (
                float(lp) if isinstance(lp, int | float) else None,
                int(tid) if isinstance(tid, int) else None,
                None,
            )
    return (None, None, None)


# Backwards-compatibility shim for the walking-skeleton non-streaming response shape
# (the local-dev ``/v1/generate`` route consumed this directly). Kept so any
# external caller / test that imports it still resolves; new code uses
# ``collect_generation`` from the base module.
def _parse_sglang_generate_response(result: Any) -> GenerationResult:
    """Map a walking-skeleton-shape SGLang ``/generate`` (non-streaming) response.

    Retained for the test suite that exercised the blocking shape — the
    streaming path no longer produces this envelope on its own; tests
    that need the aggregate value drain the iterator via
    :func:`collect_generation`.
    """
    if isinstance(result, list):
        if not result:
            msg = "SGLang /generate returned an empty list"
            raise RuntimeError(msg)
        result = result[0]
    if not isinstance(result, dict):
        msg = f"SGLang /generate returned unexpected shape: {type(result).__name__}"
        raise RuntimeError(msg)

    _raise_for_sglang_event_error(result, terminal=True)
    text = result.get("text", "")
    if not isinstance(text, str):
        msg = "SGLang /generate response missing 'text'"
        raise RuntimeError(msg)

    meta = result.get("meta_info") or {}
    prompt_tokens = int(meta.get("prompt_tokens", 0))
    completion_tokens = int(meta.get("completion_tokens", 0))

    raw_finish = meta.get("finish_reason")
    if isinstance(raw_finish, dict):
        raw_finish = raw_finish.get("type")
    finish_reason = cast("Literal['stop', 'length']", raw_finish)

    return GenerationResult(
        text=text,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
