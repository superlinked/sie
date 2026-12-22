from __future__ import annotations

import json
import time
from unittest.mock import MagicMock

import httpx
import pytest
from sie_sdk.client._shared import (
    SERVER_TEXT_LIMIT,
    THIRD_PARTY_SERVING_DISABLED_ERROR_CODE,
    get_error_code,
    get_error_detail,
    get_error_param,
    handle_error,
    next_stream_retry_delay,
    parse_terminal_json_object,
    raise_if_estimate_unroutable,
    raise_if_input_too_long,
    raise_if_model_load_failed,
    safe_label,
    sse_chunk_error,
)
from sie_sdk.client.errors import (
    AccountInactiveError,
    AccountStateUnavailableError,
    EstimateUnroutableError,
    InputTooLongError,
    InsufficientCreditsError,
    ModelLoadFailedError,
    ProvisioningError,
    RateLimitError,
    RelayUnavailableError,
    RequestError,
    ResourceExhaustedError,
    ServerError,
    SpendLimitError,
)


def _response(status_code: int, code: str, *, param: str | None = "top_k") -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.headers = {"content-type": "application/json"}
    response.json.return_value = {
        "error": {
            "code": code,
            "message": "request failed",
            "param": param,
        }
    }
    response.text = ""
    return response


@pytest.mark.parametrize(
    ("status_code", "code", "error_type"),
    [
        (503, "PROVISIONING", ProvisioningError),
        (400, "INPUT_TOO_LONG", InputTooLongError),
        (429, "RATE_LIMIT", RateLimitError),
        (402, "INSUFFICIENT_CREDITS", InsufficientCreditsError),
        (402, "KEY_SPEND_LIMIT_EXCEEDED", SpendLimitError),
        (403, "ACCOUNT_SUSPENDED", AccountInactiveError),
        (503, "ACCOUNT_STATE_UNAVAILABLE", AccountStateUnavailableError),
    ],
)
def test_handle_error_preserves_param_on_specialized_errors(
    status_code: int,
    code: str,
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type) as exc_info:
        handle_error(_response(status_code, code))

    assert isinstance(
        exc_info.value,
        (
            ProvisioningError,
            InputTooLongError,
            RateLimitError,
            InsufficientCreditsError,
            SpendLimitError,
            AccountInactiveError,
            AccountStateUnavailableError,
        ),
    )
    assert exc_info.value.param == "top_k"


def test_model_load_failed_preserves_param() -> None:
    with pytest.raises(ModelLoadFailedError) as exc_info:
        raise_if_model_load_failed(_response(502, "MODEL_LOAD_FAILED", param="model"), model="m")

    assert exc_info.value.param == "model"


def test_estimate_unroutable_preserves_param() -> None:
    with pytest.raises(EstimateUnroutableError) as exc_info:
        raise_if_estimate_unroutable(_response(503, "QUEUE_UNAVAILABLE", param="model"))

    assert exc_info.value.param == "model"


def test_streaming_resource_exhausted_preserves_param() -> None:
    with pytest.raises(ResourceExhaustedError) as exc_info:
        next_stream_retry_delay(
            _response(503, "RESOURCE_EXHAUSTED", param="model"),
            model="m",
            gpu=None,
            wait_for_capacity=False,
            start_time=time.monotonic(),
            timeout=10.0,
            oom_retries=0,
            max_oom_retries=3,
        )

    assert exc_info.value.param == "model"


def test_streaming_gateway_timeout_preserves_param() -> None:
    response = _response(504, "GATEWAY_TIMEOUT", param="model")
    response.headers["Retry-After"] = "5"
    with pytest.raises(ServerError) as exc_info:
        next_stream_retry_delay(
            response,
            model="m",
            gpu=None,
            wait_for_capacity=True,
            start_time=time.monotonic(),
            timeout=10.0,
            oom_retries=0,
            max_oom_retries=3,
        )

    assert exc_info.value.param == "model"
    assert exc_info.value.retry_after == 5


@pytest.mark.parametrize(
    ("code", "retry_after_s", "expected"),
    [
        pytest.param("RESOURCE_EXHAUSTED", 12, 12, id="valid"),
        pytest.param("RESOURCE_EXHAUSTED", None, None, id="null"),
        pytest.param("RESOURCE_EXHAUSTED", True, None, id="boolean"),
        pytest.param("RESOURCE_EXHAUSTED", 12.5, None, id="fractional"),
        pytest.param("RESOURCE_EXHAUSTED", "12", None, id="string"),
        pytest.param("RESOURCE_EXHAUSTED", 0, None, id="below-domain"),
        pytest.param("RESOURCE_EXHAUSTED", 61, None, id="above-domain"),
        pytest.param("MODEL_LOADING", 12, None, id="wrong-code"),
    ],
)
def test_sse_chunk_error_validates_retry_after_s(
    code: str,
    retry_after_s: object,
    expected: int | None,
) -> None:
    parsed = sse_chunk_error(
        {
            "error": {
                "code": code,
                "message": "request failed",
                "retry_after_s": retry_after_s,
            }
        }
    )

    assert parsed == (code, "request failed", None, expected)


def test_sse_chunk_error_tolerates_missing_retry_after_s() -> None:
    assert sse_chunk_error({"error": {"code": "RESOURCE_EXHAUSTED", "message": "full"}}) == (
        "RESOURCE_EXHAUSTED",
        "full",
        None,
        None,
    )


# Server text in an error message has its control characters removed and is
# capped, whether it is the error object's message, the error string, the
# detail or the raw body.
_LONG_FORGED = "a\r\nforged\x1b[31m" + "x" * 5000


@pytest.mark.parametrize(
    ("response", "error_type"),
    [
        (httpx.Response(400, json={"error": {"message": _LONG_FORGED}}), RequestError),
        (httpx.Response(400, json={"error": _LONG_FORGED}), RequestError),
        (httpx.Response(400, json={"detail": _LONG_FORGED}), RequestError),
        (httpx.Response(400, json={"detail": {"message": _LONG_FORGED}}), RequestError),
        (httpx.Response(500, text=_LONG_FORGED), ServerError),
    ],
)
def test_handle_error_cleans_and_caps_server_text(response: httpx.Response, error_type: type[Exception]) -> None:
    with pytest.raises(error_type) as error:
        handle_error(response)
    message = str(error.value)
    assert message.startswith("aforged[31mxxx")
    assert not any(char in message for char in "\r\n\x1b")
    assert message.endswith(f"... [{len(_LONG_FORGED) - 3 - SERVER_TEXT_LIMIT} more characters]")
    assert len(message) < SERVER_TEXT_LIMIT + 40


# JSON nested deeper than the decoder's recursion limit raises RecursionError,
# not ValueError. Every reader of a server reply treats it as a body that is
# not JSON.
_DEEP_JSON = b"[" * 100_000 + b"]" * 100_000


def test_deeply_nested_reply_is_a_body_that_is_not_json() -> None:
    error_reply = httpx.Response(400, content=_DEEP_JSON, headers={"content-type": "application/json"})
    assert get_error_detail(error_reply) is None
    with pytest.raises(RequestError) as error:
        handle_error(error_reply)
    assert str(error.value).startswith("[[[")
    success_reply = httpx.Response(200, content=_DEEP_JSON, headers={"content-type": "application/json"})
    with pytest.raises(RequestError, match="Malformed job JSON response"):
        parse_terminal_json_object(success_reply, owner="job")


# The typed errors read from a reply's detail, and an SSE error chunk's
# message, are cleaned and capped like any other server text.
def _detail_response(status_code: int, code: str) -> httpx.Response:
    return httpx.Response(status_code, json={"detail": {"code": code, "message": _LONG_FORGED}})


def _assert_cleaned_and_capped(message: str) -> None:
    assert message.startswith("aforged[31mxxx")
    assert not any(char in message for char in "\r\n\x1b")
    assert message.endswith(f"... [{len(_LONG_FORGED) - 3 - SERVER_TEXT_LIMIT} more characters]")


def test_typed_errors_from_a_detail_clean_and_cap_server_text() -> None:
    with pytest.raises(EstimateUnroutableError) as unroutable:
        raise_if_estimate_unroutable(_detail_response(503, "QUEUE_UNAVAILABLE"))
    with pytest.raises(ModelLoadFailedError) as load_failed:
        raise_if_model_load_failed(_detail_response(502, "MODEL_LOAD_FAILED"), model="m")
    with pytest.raises(InputTooLongError) as too_long:
        raise_if_input_too_long(_detail_response(400, "INPUT_TOO_LONG"), model="m")
    for error in (unroutable, load_failed, too_long):
        _assert_cleaned_and_capped(str(error.value))


def test_sse_error_chunk_cleans_and_caps_server_text() -> None:
    parsed = sse_chunk_error({"error": {"code": "INTERNAL", "message": _LONG_FORGED}})
    assert parsed is not None
    _assert_cleaned_and_capped(parsed[1])


# Server text also loses lone surrogates, which no log or terminal can encode,
# and the bidi controls U+202A to U+202E and U+2066 to U+2069, which can
# reorder how the rest of a line reads.
def test_server_text_removes_lone_surrogates_and_bidi_controls() -> None:
    text = "a\u202ab\u202bc\u202cd\u202de\u202ef\u2066g\u2067h\u2068i\u2069j\ud800k\udfffl"
    response = httpx.Response(400, content=json.dumps({"detail": text}).encode())
    with pytest.raises(RequestError) as error:
        handle_error(response)
    assert str(error.value) == "abcdefghijkl"


# The code, from the X-SIE-Error-Code header or the body, the param and the
# region fields of an error are server text too. Each loses its control
# characters, as a name does through safe_label, and keeps its type.
_FORGED_CODE = "BAD\x1b[31m_CODE\r\nforged"
_FORGED_PARAM = "items\x1b[2K.0\n"


def test_error_code_and_param_from_the_body_lose_control_characters() -> None:
    body = {"detail": {"code": _FORGED_CODE, "param": _FORGED_PARAM, "message": "m"}}
    response = httpx.Response(400, content=json.dumps(body).encode())
    with pytest.raises(RequestError) as error:
        handle_error(response)
    assert (error.value.code, error.value.param) == ("BAD[31m_CODEforged", "items[2K.0")
    assert get_error_code(response) == "BAD[31m_CODEforged"
    assert get_error_param(response) == "items[2K.0"


def test_error_code_from_the_header_loses_control_characters() -> None:
    response = httpx.Response(500, headers={"X-SIE-Error-Code": "BAD\x1b[31m_CODE"}, content=b"{}")
    with pytest.raises(ServerError) as error:
        handle_error(response)
    assert error.value.code == "BAD[31m_CODE"
    assert get_error_code(response) == "BAD[31m_CODE"


def test_relay_regions_lose_control_characters() -> None:
    detail = {
        "code": THIRD_PARTY_SERVING_DISABLED_ERROR_CODE,
        "message": "m",
        "key_region": "eu\x1b[0m\n",
        "deployment_region": "us\x07",
    }
    response = httpx.Response(403, content=json.dumps({"detail": detail}).encode())
    with pytest.raises(RelayUnavailableError) as error:
        handle_error(response)
    assert (error.value.key_region, error.value.deployment_region) == ("eu[0m", "us")


def test_sse_error_chunk_code_and_param_lose_control_characters() -> None:
    parsed = sse_chunk_error({"error": {"code": _FORGED_CODE, "param": _FORGED_PARAM, "message": "m"}})
    assert parsed is not None
    assert (parsed[0], parsed[2]) == ("BAD[31m_CODEforged", "items[2K.0")


# A model load failure's error_class is server text too.
def test_model_load_failure_error_class_loses_control_characters() -> None:
    detail = {"code": "MODEL_LOAD_FAILED", "message": "m", "error_class": "OOM\u001b[2J\r\nforged"}
    response = httpx.Response(502, content=json.dumps({"detail": detail}).encode())
    with pytest.raises(ModelLoadFailedError) as error:
        raise_if_model_load_failed(response, model="m")
    assert error.value.error_class == "OOM[2Jforged"


# safe_label removes what server_text removes, lone surrogates and the bidi
# controls included, and cuts a label at 256 characters with a marker.
def test_safe_label_removes_surrogates_and_bidi_controls_and_caps_length() -> None:
    assert safe_label("a\u202ab\u2066c\ud800d\x1be") == "abcde"
    assert safe_label("x" * 256) == "x" * 256
    assert safe_label("x" * 300) == "x" * 256 + "... [44 more characters]"
    body = {"detail": {"code": "C" * 300, "param": "p\u202e", "message": "m"}}
    with pytest.raises(RequestError) as error:
        handle_error(httpx.Response(400, content=json.dumps(body).encode()))
    assert error.value.code == "C" * 256 + "... [44 more characters]"
    assert error.value.param == "p"


# An SSE error code made only of control characters falls back to "error",
# as a missing one does.
def test_sse_error_chunk_code_of_control_characters_is_error() -> None:
    parsed = sse_chunk_error({"error": {"code": "\x1b\r\n", "message": "m"}})
    assert parsed is not None
    assert parsed[0] == "error"
