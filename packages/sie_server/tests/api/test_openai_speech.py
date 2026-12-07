"""Contract tests for the OpenAI-compatible speech adapter."""

import base64
import io
import wave
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sie_server.api import openai_speech
from sie_server.config.model import ExtractTask, InputModalities, ModelConfig, ProfileConfig, Tasks
from sie_server.core.inference_output import ExtractItemError, ExtractOutput
from sie_server.core.registry import ModelRegistry
from sie_server.core.timing import RequestTiming
from sie_server.core.worker import WorkerResult
from sie_server.types.inputs import InvalidInputError

MODEL = "hexgrad/Kokoro-82M"
SAMPLES = bytes(range(256)) * 48  # 6,144 16-bit samples


def _wav(samples: bytes = SAMPLES, *, sample_width: int = 2) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(sample_width)
        writer.setframerate(24_000)
        writer.writeframes(samples)
    return buffer.getvalue()


WAV = _wav()


def _model_config(*, text: bool = True, extract: bool = True) -> ModelConfig:
    return ModelConfig(
        sie_id=MODEL,
        hf_id=MODEL,
        inputs=InputModalities(text=text),
        tasks=Tasks(extract=ExtractTask() if extract else None),
        profiles={
            "default": ProfileConfig(
                adapter_path="sie_server.adapters.kokoro.adapter:KokoroAdapter",
                max_batch_tokens=6_000,
            )
        },
    )


def _output(data: dict[str, Any], error: ExtractItemError | None = None) -> ExtractOutput:
    return ExtractOutput(
        entities=[[]],
        data=[data],
        errors=[error] if error is not None else None,
        batch_size=1,
    )


def _speech_data(audio: bytes = WAV) -> dict[str, Any]:
    return {
        "audio": base64.b64encode(audio).decode("ascii"),
        "format": "wav",
        "sample_rate": 24_000,
        "duration_ms": 256,
        "voice": "af_heart",
    }


@pytest.fixture
def registry() -> MagicMock:
    registry = MagicMock(spec=ModelRegistry)
    registry.has_model.return_value = True
    registry.is_loaded.return_value = True
    registry.is_loading.return_value = False
    registry.is_unloading.return_value = False
    registry.is_failed.return_value = False
    registry.get_failure.return_value = None
    registry.get_worker.return_value = None
    registry.get_config.return_value = _model_config()
    registry.device = "cpu"
    registry.engine_config = None
    return registry


@pytest.fixture
def extract_mock(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock(return_value=WorkerResult(output=_output(_speech_data()), timing=RequestTiming()))
    monkeypatch.setattr(openai_speech, "_extract_via_worker", mock)
    return mock


@pytest.fixture
def client(registry: MagicMock, extract_mock: AsyncMock) -> TestClient:
    del extract_mock
    app = FastAPI()
    app.include_router(openai_speech.router)
    app.state.registry = registry
    return TestClient(app, raise_server_exceptions=False)


def _post(client: TestClient, **fields: Any) -> Any:
    return client.post("/v1/audio/speech", json={"model": MODEL, "input": "Hello there.", **fields})


class TestSpeechSuccess:
    def test_wav_is_the_native_extract_audio(self, client: TestClient, extract_mock: AsyncMock) -> None:
        response = _post(client, voice="bf_emma", speed=1.25)

        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert response.content == WAV
        assert "x-sie-server-version" in response.headers

        args = extract_mock.await_args
        assert args.args[1] == MODEL
        assert len(args.args[2]) == 1
        assert args.args[2][0].text == "Hello there."
        assert args.kwargs["options"] == {"voice": "bf_emma", "speed": 1.25}

    def test_wav_is_the_default_and_omitted_options_are_not_sent(
        self, client: TestClient, extract_mock: AsyncMock
    ) -> None:
        response = _post(client)

        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert extract_mock.await_args.kwargs["options"] == {}

    def test_a_british_voice_leaves_the_language_to_the_model(
        self, client: TestClient, extract_mock: AsyncMock
    ) -> None:
        response = _post(client, voice="bf_emma")

        assert response.status_code == 200
        # No lang: the model derives it from the voice (Kokoro reads "b..." voices as British English).
        assert extract_mock.await_args.kwargs["options"] == {"voice": "bf_emma"}

    def test_pcm_is_the_wav_samples_without_the_header(self, client: TestClient) -> None:
        response = _post(client, response_format="pcm", voice="af_heart", speed=1)

        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/pcm"
        assert response.content == SAMPLES

    def test_explicit_audio_stream_format_is_accepted(self, client: TestClient) -> None:
        assert _post(client, stream_format="audio").status_code == 200

    def test_openai_client_reads_the_audio(self, client: TestClient) -> None:
        from openai import OpenAI

        openai_client = OpenAI(base_url="http://testserver/v1", api_key="unused", http_client=client)
        response = openai_client.audio.speech.create(
            model=MODEL,
            input="Hello there.",
            voice="af_heart",  # type: ignore[arg-type]
            response_format="wav",
        )

        assert response.content == WAV

    def test_success_records_worker_telemetry(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        telemetry = MagicMock()
        monkeypatch.setattr(openai_speech, "worker_telemetry_enabled", lambda: True)
        monkeypatch.setattr(openai_speech, "worker_telemetry", lambda: telemetry)

        assert _post(client).status_code == 200

        telemetry.item_completed.assert_called_once()
        assert telemetry.item_completed.call_args.kwargs["operation"] == "extract"
        assert telemetry.item_completed.call_args.kwargs["model"] == MODEL


class TestSpeechValidation:
    @pytest.mark.parametrize(
        ("fields", "param", "code"),
        [
            ({"response_format": "mp3"}, "response_format", "unsupported_field"),
            ({"response_format": "opus"}, "response_format", "unsupported_field"),
            ({"response_format": "aac"}, "response_format", "unsupported_field"),
            ({"response_format": "flac"}, "response_format", "unsupported_field"),
            ({"response_format": "ogg"}, "response_format", "invalid_request"),
            ({"response_format": []}, "response_format", "invalid_request"),
            ({"response_format": {}}, "response_format", "invalid_request"),
            ({"response_format": ["mp3"]}, "response_format", "invalid_request"),
            ({"instructions": "Speak slowly."}, "instructions", "unsupported_field"),
            ({"stream_format": "sse"}, "stream_format", "unsupported_field"),
            ({"stream": True}, "stream", "unsupported_field"),
            ({"speed": 0.25}, "speed", "invalid_request"),
            ({"speed": 4.0}, "speed", "invalid_request"),
            ({"speed": True}, "speed", "invalid_request"),
            ({"speed": "1.0"}, "speed", "invalid_request"),
            ({"voice": ""}, "voice", "invalid_request"),
            ({"voice": 3}, "voice", "invalid_request"),
            ({"input": ""}, "input", "invalid_request"),
            ({"input": "   "}, "input", "invalid_request"),
            ({"input": ["a"]}, "input", "invalid_request"),
            ({"model": ""}, "model", "invalid_request"),
            ({"model": "/leading"}, "model", "invalid_request"),
            ({"model": "two..dots"}, "model", "invalid_request"),
            ({"model": "back\\slash"}, "model", "invalid_request"),
            ({"model": "query?x=1"}, "model", "invalid_request"),
            ({"model": "unicode-model-模型"}, "model", "invalid_request"),
        ],
    )
    def test_strict_field_validation(
        self,
        client: TestClient,
        extract_mock: AsyncMock,
        fields: dict[str, Any],
        param: str,
        code: str,
    ) -> None:
        response = _post(client, **fields)

        assert response.status_code == 400
        error = response.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert error["param"] == param
        assert error["code"] == code
        extract_mock.assert_not_awaited()

    def test_unsupported_format_names_the_supported_ones(self, client: TestClient) -> None:
        message = _post(client, response_format="mp3").json()["error"]["message"]

        assert "wav" in message
        assert "pcm" in message

    @pytest.mark.parametrize("body", [b"not json", b"[1]", b'"text"'])
    def test_rejects_a_body_that_is_not_a_json_object(self, client: TestClient, body: bytes) -> None:
        response = client.post("/v1/audio/speech", content=body, headers={"content-type": "application/json"})

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_request"

    def test_rejects_body_above_declared_limit(self, client: TestClient) -> None:
        response = client.post(
            "/v1/audio/speech",
            headers={
                "content-type": "application/json",
                "content-length": str(openai_speech.MAX_SPEECH_REQUEST_BYTES + 1),
            },
            content=b"",
        )

        assert response.status_code == 413
        assert response.json()["error"]["code"] == "payload_too_large"

    def test_rejects_streamed_body_above_limit(self, client: TestClient) -> None:
        response = _post(client, input="x" * openai_speech.MAX_SPEECH_REQUEST_BYTES)

        assert response.status_code == 413
        assert response.json()["error"]["code"] == "payload_too_large"

    def test_model_not_found_uses_openai_error_envelope(self, client: TestClient, registry: MagicMock) -> None:
        registry.has_model.return_value = False

        response = _post(client)

        assert response.status_code == 404
        assert response.json()["error"] == {
            "message": f"Model '{MODEL}' not found",
            "type": "invalid_request_error",
            "param": None,
            "code": "model_not_found",
        }

    @pytest.mark.parametrize("config", [_model_config(text=False), _model_config(extract=False)])
    def test_rejects_models_without_text_extract(
        self,
        client: TestClient,
        registry: MagicMock,
        config: ModelConfig,
    ) -> None:
        registry.get_config.return_value = config

        response = _post(client)

        assert response.status_code == 400
        assert response.json()["error"]["param"] == "model"

    @pytest.mark.parametrize(
        ("message", "fields", "param"),
        [
            ("unknown Kokoro voice 'alloy'; available voices: af_heart", {"voice": "alloy"}, "voice"),
            ("speed must be a number from 0.8 to 1.2", {"speed": 1.5}, "speed"),
            ("Speed must be a number", {"voice": "af_heart", "speed": 1.5}, "speed"),
            # Named options the request did not send, or no option at all, stay unnamed.
            ("unknown Kokoro voice 'af_heart'", {}, None),
            ("available voices: af_heart; speedy", {"voice": "x", "speed": 1.5}, None),
            ("Kokoro text-to-speech does not accept labels", {"voice": "af_heart"}, None),
        ],
    )
    def test_model_refusal_of_an_option_names_it(
        self,
        client: TestClient,
        extract_mock: AsyncMock,
        message: str,
        fields: dict[str, Any],
        param: str | None,
    ) -> None:
        extract_mock.side_effect = InvalidInputError(message)

        response = _post(client, **fields)

        assert response.status_code == 400
        error = response.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert error["message"] == message
        assert error["param"] == param

    def test_item_refusal_of_an_option_names_it(self, client: TestClient, extract_mock: AsyncMock) -> None:
        extract_mock.return_value = WorkerResult(
            output=_output({}, ExtractItemError(code="INVALID_INPUT", message="unknown Kokoro voice 'alloy'")),
            timing=RequestTiming(),
        )

        response = _post(client, voice="alloy")

        assert response.status_code == 400
        assert response.json()["error"]["param"] == "voice"

    @pytest.mark.parametrize("options", [{}, {"speed": 1.0}, {"voice": "af_heart", "speed": 1.0}])
    def test_item_refusal_is_a_400_on_input(
        self, client: TestClient, extract_mock: AsyncMock, options: dict[str, Any]
    ) -> None:
        # The length refusal names the speed it was measured at; it is still about the input.
        extract_mock.return_value = WorkerResult(
            output=_output(
                {},
                ExtractItemError(
                    code="INPUT_TOO_LONG", message="text has 3001 characters; the limit at speed 1 is 3000"
                ),
            ),
            timing=RequestTiming(),
        )

        response = _post(client, **options)

        assert response.status_code == 400
        error = response.json()["error"]
        assert error["param"] == "input"
        assert "3000" in error["message"]

    @pytest.mark.parametrize(
        "message",
        [
            "text has a number too long to read aloud; separate long runs of digits with spaces",
            "text has nothing to speak: it has no English words, numbers or symbols, "
            "only other scripts, emoji or punctuation",
        ],
    )
    def test_unspeakable_text_is_a_400_on_input(
        self, client: TestClient, extract_mock: AsyncMock, message: str
    ) -> None:
        extract_mock.return_value = WorkerResult(
            output=_output({}, ExtractItemError(code="INVALID_INPUT", message=message)),
            timing=RequestTiming(),
        )

        response = _post(client, voice="af_heart", speed=1.0)

        assert response.status_code == 400
        error = response.json()["error"]
        assert error["param"] == "input"
        assert error["message"] == message

    def test_model_without_audio_output_is_a_400(self, client: TestClient, extract_mock: AsyncMock) -> None:
        extract_mock.return_value = WorkerResult(output=_output({"text": "not audio"}), timing=RequestTiming())

        response = _post(client)

        assert response.status_code == 400
        assert response.json()["error"]["param"] == "model"

    @pytest.mark.parametrize(
        "data",
        [
            {**_speech_data(), "audio": "not base64!"},
            {**_speech_data(), "format": "mp3"},
            _speech_data(b"RIFF-not-a-wav"),
            _speech_data(_wav(bytes(range(256)), sample_width=1)),
        ],
    )
    def test_malformed_native_audio_is_a_500_and_not_recorded_as_success(
        self,
        client: TestClient,
        extract_mock: AsyncMock,
        monkeypatch: pytest.MonkeyPatch,
        data: dict[str, Any],
    ) -> None:
        extract_mock.return_value = WorkerResult(output=_output(data), timing=RequestTiming())
        telemetry = MagicMock()
        monkeypatch.setattr(openai_speech, "worker_telemetry_enabled", lambda: True)
        monkeypatch.setattr(openai_speech, "worker_telemetry", lambda: telemetry)

        response = _post(client)

        assert response.status_code == 500
        assert response.json()["error"]["type"] == "server_error"
        telemetry.item_completed.assert_not_called()
