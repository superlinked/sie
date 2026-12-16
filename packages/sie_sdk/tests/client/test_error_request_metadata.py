"""Request metadata retained by response-derived SDK exceptions."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest
from sie_sdk.client._shared import (
    CREDITS_DEBITED_HEADER,
    REQUEST_USAGE_HEADERS,
    get_retry_after,
    handle_error,
    parse_request_metadata,
)
from sie_sdk.client.errors import (
    AccountStateUnavailableError,
    LoraLoadingError,
    ModelLoadingError,
    ProvisioningError,
    RequestError,
    ServerError,
)


@pytest.mark.parametrize("unit", REQUEST_USAGE_HEADERS)
@pytest.mark.parametrize("value", [0, 42, 2**64 - 1])
def test_native_body_meters_survive_without_headers(unit: str, value: int) -> None:
    assert parse_request_metadata({}, {"items": [{}], "usage": {unit: value}}) == {"usage": {unit: value}}


@pytest.mark.parametrize("value", [-1, 2**64, True, False, "42", 1.5, None, {}, []])
def test_invalid_native_body_meter_is_not_an_observation(value: object) -> None:
    assert parse_request_metadata({}, {"items": [{}], "usage": {"input_tokens": value}}) is None


@pytest.mark.parametrize("header", ["7", "0", "-1", "07", "", "nan"])
def test_existing_meter_header_is_never_replaced_by_native_body(header: str) -> None:
    metadata = parse_request_metadata(
        {"x-sie-units-input-tokens": header}, {"items": [{}], "usage": {"input_tokens": 42}}
    )
    assert metadata == ({"usage": {"input_tokens": int(header)}} if header in {"7", "0"} else None)


def test_native_fallback_does_not_reinterpret_compatibility_usage() -> None:
    assert parse_request_metadata({}, {"object": "response", "usage": {"input_tokens": 42}}) is None


@pytest.mark.parametrize("value", [0, 42, 2**64 - 1, -1, 2**64, True, "42", None])
def test_native_content_meter_uses_the_nested_wire_value(value: object) -> None:
    body = {"scores": [], "usage": {"input_tokens_details": {"content_tokens": value}, "content_input_tokens": 999}}
    expected = {"usage": {"content_input_tokens": value}} if type(value) is int and 0 <= value < 2**64 else None
    assert parse_request_metadata({}, body) == expected


@pytest.mark.parametrize("header", ["7", "0", "bad"])
def test_native_content_meter_keeps_header_authority(header: str) -> None:
    body = {"scores": [], "usage": {"input_tokens_details": {"content_tokens": 42}}}
    assert parse_request_metadata({"x-sie-units-content-input-tokens": header}, body) == (
        {"usage": {"content_input_tokens": int(header)}} if header in {"7", "0"} else None
    )


# int() refuses a decimal string of more than 4300 digits. The largest meter
# value has 20, so a longer header is omitted like any other malformed one.
@pytest.mark.parametrize("header", [*REQUEST_USAGE_HEADERS.values(), CREDITS_DEBITED_HEADER])
@pytest.mark.parametrize("value", ["1" * 5000, "1" * 21])
def test_meter_header_longer_than_the_largest_meter_is_omitted(header: str, value: str) -> None:
    assert parse_request_metadata({"X-SIE-Request-ID": "req", header: value}) == {"id": "req"}


def test_meter_header_with_the_largest_meter_value_is_kept() -> None:
    largest = 2**64 - 1
    assert parse_request_metadata({"X-SIE-Units-Input-Tokens": str(largest), CREDITS_DEBITED_HEADER: str(largest)}) == {
        "usage": {"input_tokens": largest},
        "credits_debited": largest,
    }


def _error_response(status_code: int, headers: dict[str, str]) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.headers = {"content-type": "application/json", **headers}
    response.json.return_value = {"error": {"code": "terminal_error", "message": "terminal failure"}}
    response.content = b'{"error":{"code":"terminal_error","message":"terminal failure"}}'
    response.text = response.content.decode()
    return response


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [(400, RequestError), (500, ServerError)],
)
def test_response_errors_retain_canonical_request_metadata(
    status_code: int,
    error_type: type[RequestError | ServerError],
) -> None:
    response = _error_response(
        status_code,
        {
            "x-sie-request-id": "req-terminal",
            "x-sie-units-input-tokens": "11",
            "x-sie-units-output-tokens": "7",
            "x-sie-credits-debited": "23",
        },
    )

    with pytest.raises(error_type) as excinfo:
        handle_error(response)

    assert excinfo.value.request == {
        "id": "req-terminal",
        "usage": {"input_tokens": 11, "output_tokens": 7},
        "credits_debited": 23,
    }


def test_response_errors_omit_malformed_metadata_fields_independently() -> None:
    response = _error_response(
        500,
        {
            "x-sie-request-id": " req-with-whitespace ",
            "x-sie-units-input-tokens": "-1",
            "x-sie-units-output-tokens": "07",
            "x-sie-credits-debited": "0",
        },
    )

    with pytest.raises(ServerError) as excinfo:
        handle_error(response)

    assert excinfo.value.request == {"credits_debited": 0}


def test_error_constructor_positional_compatibility_and_missing_metadata() -> None:
    request_error = RequestError("bad request", "legacy_code", 400)
    server_error = ServerError("bad server", "legacy_code", 500)

    assert (request_error.code, request_error.status_code, request_error.request) == ("legacy_code", 400, None)
    assert (server_error.code, server_error.status_code, server_error.request) == ("legacy_code", 500, None)


def test_capacity_error_constructors_keep_their_arguments_and_default_to_no_metadata() -> None:
    provisioning = ProvisioningError("no capacity", gpu="l4", retry_after=30.0, param="model")
    model_loading = ModelLoadingError("loading", model="m")
    lora_loading = LoraLoadingError("lora loading", lora="adapter", model="m")

    assert (str(provisioning), provisioning.gpu, provisioning.retry_after, provisioning.param) == (
        "no capacity",
        "l4",
        30.0,
        "model",
    )
    assert (str(model_loading), model_loading.model) == ("loading", "m")
    assert (str(lora_loading), lora_loading.lora, lora_loading.model) == ("lora loading", "adapter", "m")
    assert provisioning.request is None
    assert model_loading.request is None
    assert lora_loading.request is None


def test_provisioning_refusal_retains_request_metadata() -> None:
    response = httpx.Response(
        503,
        headers={
            "Retry-After": "60",
            "X-SIE-Request-ID": "req-provisioning",
            "X-SIE-Served-By": "local",
            "X-SIE-Fallback-Reason": "provisioning",
            "X-SIE-Fallback-Error": "QUEUE_FULL",
        },
        json={"error": {"code": "PROVISIONING", "message": "Capacity for model 'm' is starting."}},
    )

    with pytest.raises(ProvisioningError) as excinfo:
        handle_error(response)

    assert str(excinfo.value) == "Capacity for model 'm' is starting."
    assert excinfo.value.retry_after == 60.0
    assert excinfo.value.request == {
        "id": "req-provisioning",
        "served_by": "local",
        "fallback_reason": "provisioning",
        "fallback_error": "QUEUE_FULL",
    }


@pytest.mark.parametrize("status_code", [500, 503, 504])
@pytest.mark.parametrize(
    ("hint", "expected"),
    [("5", 5.0), ("0", 0.0), ("nan", None), ("-1", None), ("not-a-date", None), (None, None)],
)
def test_terminal_server_error_preserves_validated_http_retry_hint(
    status_code: int, hint: str | None, expected: float | None
) -> None:
    response = httpx.Response(
        status_code,
        headers={"Retry-After": hint} if hint is not None else {},
        json={"error": {"code": "QUEUE_FULL", "message": "upstream unavailable"}},
    )
    assert get_retry_after(response) == expected
    with pytest.raises(ServerError) as excinfo:
        handle_error(response)
    assert excinfo.value.retry_after == expected
    assert excinfo.value.status_code == status_code
    assert excinfo.value.code == "QUEUE_FULL"


@pytest.mark.parametrize("hint", ["5", "0", "nan", "-1", "not-a-date", None])
def test_account_state_error_preserves_retry_hint_and_request_metadata(hint: str | None) -> None:
    response = httpx.Response(
        503,
        headers={"x-sie-request-id": "req-account", **({"Retry-After": hint} if hint is not None else {})},
        json={"error": {"code": "ACCOUNT_STATE_UNAVAILABLE", "message": "account unavailable", "param": "account"}},
    )
    with pytest.raises(AccountStateUnavailableError) as excinfo:
        handle_error(response)
    assert excinfo.value.retry_after == get_retry_after(response)
    assert excinfo.value.param == "account"
    assert excinfo.value.request == {"id": "req-account"}
    assert excinfo.value.code == "ACCOUNT_STATE_UNAVAILABLE"
    assert excinfo.value.status_code == 503
