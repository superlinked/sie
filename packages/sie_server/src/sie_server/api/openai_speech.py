"""OpenAI-compatible text-to-speech backed by native ``extract``.

``POST /v1/audio/speech`` turns one ``input`` text into one extract item for a
text-to-speech model such as ``hexgrad/Kokoro-82M``. ``voice`` and ``speed``
become the item's runtime options, and the WAV the model returns is sent back
as the binary response body: unchanged for ``response_format=wav``, or as its
raw 16-bit little-endian samples for ``response_format=pcm``. Other formats,
``instructions`` and streaming are refused with a 400 that names what is
supported.
"""

from __future__ import annotations

import base64
import binascii
import io
import logging
import math
import re
import wave
from dataclasses import dataclass
from typing import Annotated, Any, cast

import meteorjson
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse, Response
from sie_sdk.queue_types import denormalize_model_id

from sie_server.adapters.errors import InputTooLongError
from sie_server.api.extract import _extract_via_worker
from sie_server.api.helpers import (
    InferenceErrorHandler,
    ModelStateChecker,
    ResponseBuilder,
    check_sdk_version,
    oom_retry_after_from_registry,
)
from sie_server.api.openai_audio import _http_error_response, _openai_error
from sie_server.api.options import resolve_runtime_options
from sie_server.api.routing import error_code, fallback_refusal, remote_routing, route_request
from sie_server.api.validation import validate_machine_profile_header
from sie_server.core.inference_output import ExtractOutput
from sie_server.core.worker import QueueFullError
from sie_server.core.worker.handlers.extract import ExtractHandler
from sie_server.observability.tracing import tracer
from sie_server.observability.worker_telemetry import worker_telemetry, worker_telemetry_enabled
from sie_server.types.inputs import Item
from sie_server.types.responses import ErrorCode

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["openai-compat"], dependencies=[Depends(remote_routing)])

MAX_SPEECH_REQUEST_BYTES = 64 * 1024
MIN_SPEED = 0.5
MAX_SPEED = 2.0
_PCM16_SAMPLE_BYTES = 2
_MODEL_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._/-]*$")
_RESPONSE_FORMATS = {"wav": "audio/wav", "pcm": "audio/pcm"}
_OPENAI_ONLY_FORMATS = frozenset({"mp3", "opus", "aac", "flac"})
_ALLOWED_FIELDS = frozenset({"model", "input", "voice", "response_format", "speed", "stream_format"})
# Runtime options a model may refuse, in the order a refusal is matched to them.
_REFUSABLE_OPTIONS = ("voice", "speed")
_WORD = re.compile(r"[A-Za-z0-9_]+")
_SPEECH_OPENAPI: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "required": ["model", "input"],
                    "properties": {
                        "model": {
                            "type": "string",
                            "description": "A text-to-speech model, such as hexgrad/Kokoro-82M",
                        },
                        "input": {"type": "string", "minLength": 1, "description": "The text to speak"},
                        "voice": {
                            "type": "string",
                            "description": "A voice id of the model, such as af_heart; the model's default when omitted",
                        },
                        "response_format": {"type": "string", "enum": ["wav", "pcm"], "default": "wav"},
                        "speed": {"type": "number", "minimum": MIN_SPEED, "maximum": MAX_SPEED, "default": 1.0},
                        "stream_format": {"type": "string", "enum": ["audio"], "default": "audio"},
                    },
                    "additionalProperties": False,
                }
            }
        },
    },
    "responses": {
        "200": {
            "description": "The speech audio: a WAV file, or raw 16-bit little-endian PCM samples",
            "content": {
                "audio/wav": {"schema": {"type": "string", "format": "binary"}},
                "audio/pcm": {"schema": {"type": "string", "format": "binary"}},
            },
        }
    },
}


@dataclass(slots=True)
class _SpeechRequest:
    model: str
    input: str
    voice: str | None
    response_format: str
    speed: float | None


class _SpeechRequestError(Exception):
    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        code: str = "invalid_request",
        status_code: int = status.HTTP_400_BAD_REQUEST,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.param = param
        self.code = code
        self.status_code = status_code


def _request_error_response(error: _SpeechRequestError) -> JSONResponse:
    return _openai_error(error.message, status_code=error.status_code, param=error.param, code=error.code)


def _too_large() -> _SpeechRequestError:
    return _SpeechRequestError(
        f"request body exceeds {MAX_SPEECH_REQUEST_BYTES} bytes",
        code="payload_too_large",
        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
    )


async def _read_body(request: Request) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length is not None and content_length.isdigit() and int(content_length) > MAX_SPEECH_REQUEST_BYTES:
        raise _too_large()
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_SPEECH_REQUEST_BYTES:
            raise _too_large()
    return bytes(body)


def _parse_speech_request(body: bytes) -> _SpeechRequest:
    try:
        parsed = meteorjson.loads(body)
    except meteorjson.JSONDecodeError as exc:
        raise _SpeechRequestError("request body must be a JSON object") from exc
    if not isinstance(parsed, dict):
        raise _SpeechRequestError("request body must be a JSON object")
    fields = cast("dict[str, Any]", parsed)

    if "instructions" in fields:
        raise _SpeechRequestError(
            "field 'instructions' is not supported; control the speech with 'voice' and 'speed'",
            param="instructions",
            code="unsupported_field",
        )
    for name in fields:
        if name not in _ALLOWED_FIELDS:
            raise _SpeechRequestError(
                f"unsupported field '{name}'; supported fields are model, input, voice, response_format and speed",
                param=name,
                code="unsupported_field",
            )

    model = fields.get("model")
    if not isinstance(model, str) or not model.strip():
        raise _SpeechRequestError("field 'model' is required", param="model")
    model = model.strip()
    if ".." in model or "\\" in model or not _MODEL_ID_PATTERN.fullmatch(model):
        raise _SpeechRequestError("invalid model id for path", param="model")

    text = fields.get("input")
    if not isinstance(text, str) or not text.strip():
        raise _SpeechRequestError("field 'input' must be a non-empty string", param="input")

    voice = fields.get("voice")
    if voice is not None and (not isinstance(voice, str) or not voice.strip()):
        raise _SpeechRequestError("field 'voice' must be a non-empty string voice id", param="voice")

    response_format = fields.get("response_format", "wav")
    if not isinstance(response_format, str) or response_format not in _RESPONSE_FORMATS:
        openai_only = isinstance(response_format, str) and response_format in _OPENAI_ONLY_FORMATS
        code = "unsupported_field" if openai_only else "invalid_request"
        raise _SpeechRequestError(
            "response_format must be wav or pcm (24 kHz 16-bit little-endian mono)",
            param="response_format",
            code=code,
        )

    speed = fields.get("speed")
    if speed is not None and (
        isinstance(speed, bool)
        or not isinstance(speed, int | float)
        or not math.isfinite(speed)
        or not MIN_SPEED <= speed <= MAX_SPEED
    ):
        raise _SpeechRequestError(f"speed must be a number from {MIN_SPEED} to {MAX_SPEED}", param="speed")

    stream_format = fields.get("stream_format", "audio")
    if stream_format != "audio":
        raise _SpeechRequestError(
            "streaming speech is not supported; omit stream_format or set it to 'audio'",
            param="stream_format",
            code="unsupported_field",
        )

    return _SpeechRequest(
        model=model,
        input=text,
        voice=voice.strip() if isinstance(voice, str) else None,
        response_format=response_format,
        speed=float(speed) if speed is not None else None,
    )


def _refused_option(message: str, options: dict[str, Any]) -> str | None:
    """The option of the request that a model's refusal ``message`` names, if any.

    A worker reports a refused request as a code and a message, with no field,
    so the option is found by name: ``voice`` or ``speed`` as a whole word of
    the message, and only when the request sent that option. The gateway route
    applies the same rule.
    """
    words = {word.lower() for word in _WORD.findall(message)}
    return next((name for name in _REFUSABLE_OPTIONS if name in options and name in words), None)


def _pcm16_samples(wav: bytes) -> bytes:
    """The sample bytes of a 16-bit PCM WAV file."""
    try:
        with wave.open(io.BytesIO(wav), "rb") as reader:
            if reader.getsampwidth() != _PCM16_SAMPLE_BYTES or reader.getcomptype() != "NONE":
                raise ValueError("extract response audio is not 16-bit PCM")
            return reader.readframes(reader.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError("extract response audio is not a valid WAV file") from exc


def _speech_audio(data: dict[str, Any]) -> bytes:
    """The WAV bytes of one native extract result."""
    audio = data.get("audio")
    if not isinstance(audio, str) or data.get("format") != "wav":
        raise ValueError("extract response is missing WAV audio")
    try:
        return base64.b64decode(audio, validate=True)
    except binascii.Error as exc:
        raise ValueError("extract response audio is not valid base64") from exc


def _speech_response(wav: bytes, response_format: str, headers: dict[str, str]) -> Response:
    pcm = _pcm16_samples(wav)
    body = wav if response_format == "wav" else pcm
    return Response(content=body, media_type=_RESPONSE_FORMATS[response_format], headers=headers)


@router.post("/audio/speech", response_model=None, response_class=Response, openapi_extra=_SPEECH_OPENAPI)
async def create_speech(
    http_request: Request,
    x_machine_profile: Annotated[str | None, Header(alias="X-SIE-MACHINE-PROFILE")] = None,
) -> Response:
    """Synthesize speech for one text through SIE's native extract path."""
    try:
        validate_machine_profile_header(x_machine_profile)
        check_sdk_version(http_request)
        speech = _parse_speech_request(await _read_body(http_request))
    except _SpeechRequestError as error:
        return _request_error_response(error)
    except HTTPException as error:
        return _http_error_response(error)

    registry_key = denormalize_model_id(speech.model)
    registry = http_request.app.state.registry
    try:
        with tracer.start_as_current_span("openai_audio_speech") as span:
            span.set_attribute("model", registry_key)
            ModelStateChecker(registry, registry_key, span).check_exists()
            config = registry.get_config(registry_key)
            if config.tasks.extract is None or not config.inputs.text:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "code": ErrorCode.INVALID_INPUT.value,
                        "message": f"Model '{speech.model}' does not support text-to-speech",
                        "param": "model",
                    },
                )

            raw_options: dict[str, Any] = {}
            if speech.voice is not None:
                raw_options["voice"] = speech.voice
            if speech.speed is not None:
                raw_options["speed"] = speech.speed
            options = resolve_runtime_options(config, raw_options, span)
            route = await route_request(http_request, registry_key, span, queued_items=1)
            error_handler = InferenceErrorHandler(
                registry_key,
                "extract",
                span,
                oom_retry_after_s=oom_retry_after_from_registry(registry),
            )
            try:
                worker_result = await _extract_via_worker(
                    registry,
                    route.key,
                    [Item(text=speech.input)],
                    options=options,
                )
                output = ExtractHandler.format_output(cast("ExtractOutput", worker_result.output))
            except QueueFullError as error:
                raise error_handler.handle_queue_full(error) from error
            except InputTooLongError as error:
                raise error_handler.handle_input_too_long(error) from error
            except ValueError as error:
                refusal = error_handler.handle_value_error(error)
                param = _refused_option(str(error), raw_options)
                if param is not None and isinstance(refusal.detail, dict):
                    refusal.detail["param"] = param
                raise refusal from error
            except Exception as error:
                raise error_handler.handle_inference_error(error, "Speech synthesis") from error

            if len(output) != 1:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail={"code": ErrorCode.INFERENCE_ERROR.value, "message": "malformed extract response"},
                )
            item_error = output[0].get("error")
            if isinstance(item_error, dict):
                # The model refused this text, for example as longer than its limit.
                message = str(item_error.get("message") or "the model could not synthesize this input")
                code = str(item_error.get("code") or ErrorCode.INVALID_INPUT.value)
                param = "input" if code == ErrorCode.INPUT_TOO_LONG.value else _refused_option(message, raw_options)
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"code": code, "message": message, "param": param or "input"},
                )
            data = output[0].get("data")
            if not isinstance(data, dict) or "audio" not in data:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "code": ErrorCode.INVALID_INPUT.value,
                        "message": f"Model '{speech.model}' did not return speech audio",
                        "param": "model",
                    },
                )
            headers = ResponseBuilder.build_headers(worker_result.timing)
            headers.update(route.headers())
            response = _speech_response(_speech_audio(cast("dict[str, Any]", data)), speech.response_format, headers)
            if worker_telemetry_enabled():
                worker_telemetry().item_completed(
                    operation="extract",
                    outcome="success",
                    model=registry_key,
                    profile="default",
                    duration_s=worker_result.timing.total_ms / 1_000.0,
                    item_count=1,
                    tokenization_s=worker_result.timing.tokenization_ms / 1_000.0,
                    inference_s=worker_result.timing.inference_ms / 1_000.0,
                    postprocessing_s=worker_result.timing.postprocessing_ms / 1_000.0,
                )
            return response
    except HTTPException as error:
        return _http_error_response(fallback_refusal(http_request, error.status_code, error_code(error)) or error)
    except ValueError:
        logger.exception("Failed to format speech response for %s", registry_key)
        return _openai_error(
            "internal server error",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="internal_error",
        )
