"""SIEClient.decisions: the OpenAI-compatible ``POST /v1/decisions``."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sie_sdk import SIEAsyncClient, SIEClient
from sie_sdk.client.async_ import _AioResponse
from sie_sdk.client.errors import RequestError, ServerError

_FIXTURE = json.loads(
    (Path(__file__).resolve().parents[3] / "wire-fixtures" / "decisions.json").read_text(encoding="utf-8")
)
_ANSWERED = [case for case in [*_FIXTURE["requests"], *_FIXTURE["fixed_requests"]] if "response" in case]
MODEL = "acme/policy-classifier"
SPAM = {"type": "predicate", "name": "spam"}
ONE_ANSWER = {"model": MODEL, "answers": [{"type": "predicate", "name": "spam", "probability": 0.95}], "usage": {}}


def _reply(status: int, body: Any, headers: dict[str, str] | None = None) -> MagicMock:
    response = MagicMock(status_code=status, content=json.dumps(body).encode(), headers=headers or {})
    response.json.return_value = body
    return response


def _call(replies: list[MagicMock], *args: Any, **kwargs: Any) -> tuple[Any, list[dict[str, Any]]]:
    """The result of one sync call and the JSON bodies it sent."""
    with patch("sie_sdk.client.sync.httpx.Client") as http_client, patch("sie_sdk.client.sync.time.sleep"):
        post = http_client.return_value.post
        post.side_effect = replies
        client = SIEClient("http://localhost:8080")
        try:
            result = client.decisions(*args, **kwargs)
        finally:
            client.close()
    return result, [json.loads(call.kwargs["content"]) for call in post.call_args_list]


@pytest.mark.parametrize("case", _ANSWERED, ids=lambda case: case["name"])
def test_the_wire_request_and_response_pass_through_unchanged(case: dict[str, Any]) -> None:
    request = dict(case["request"])
    model, text = request.pop("model"), request.pop("input", None)
    result, sent = _call([_reply(200, case["response"])], model, text, **request)
    assert sent == [case["request"]]
    assert result == case["response"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _ANSWERED, ids=lambda case: case["name"])
async def test_async_matches_sync(case: dict[str, Any]) -> None:
    request = dict(case["request"])
    model, text = request.pop("model"), request.pop("input", None)
    client = SIEAsyncClient("http://localhost:8080")
    post = AsyncMock(return_value=_AioResponse(200, json.dumps(case["response"]).encode(), {}))
    with patch.object(client, "_post", post):
        result = await client.decisions(model, text, **request)
    assert post.call_args.args[0] == "/v1/decisions"
    assert json.loads(post.call_args.kwargs["data"]) == case["request"]
    assert result == case["response"]


def test_an_input_the_model_could_not_read_is_a_typed_entry() -> None:
    refused = {"error": {"message": "too long", "code": "INPUT_TOO_LONG"}}
    body = {"model": MODEL, "results": [{"answers": ONE_ANSWER["answers"]}, refused], "usage": {}}
    result, _ = _call([_reply(200, body)], MODEL, inputs=[{"input": "a"}, {"input": "b"}], questions=[SPAM])
    assert result["results"][1] == refused


def test_request_metadata_is_attached() -> None:
    headers = {"x-sie-request-id": "req-1", "x-sie-units-input-tokens": "42"}
    result, _ = _call([_reply(200, ONE_ANSWER, headers)], MODEL, "hi")
    assert result["request"]["id"] == "req-1"
    assert result["request"]["usage"]["input_tokens"] == 42


@pytest.mark.parametrize("code", ["LORA_LOADING", "MODEL_LOADING", "PROVISIONING", "RESOURCE_EXHAUSTED"])
def test_a_request_the_server_is_not_ready_for_is_sent_again(code: str) -> None:
    not_ready = _reply(
        503, {"error": {"code": code, "message": "wait"}}, {"Retry-After": "1", "X-SIE-Error-Code": code}
    )
    result, sent = _call([not_ready, _reply(200, ONE_ANSWER)], MODEL, "hi", lora_adapter="policy-v2")
    assert result["answers"] == ONE_ANSWER["answers"]
    assert len(sent) == 2


def test_a_gateway_timeout_is_sent_again_because_scoring_is_idempotent() -> None:
    result, sent = _call([_reply(504, {}), _reply(200, ONE_ANSWER)], MODEL, "hi")
    assert result["model"] == MODEL
    assert len(sent) == 2


def test_a_version_conflict_is_raised_with_its_code() -> None:
    conflict = _reply(
        503,
        {"error": {"code": "MODEL_VERSION_CONFLICT", "message": "rollout in progress"}},
        {"Retry-After": "1", "X-SIE-Error-Code": "MODEL_VERSION_CONFLICT"},
    )
    with pytest.raises(ServerError) as raised:
        _call([conflict], MODEL, inputs=[{"input": "a"}, {"input": "b"}])
    assert raised.value.code == "MODEL_VERSION_CONFLICT"


def test_lora_adapter_null_selects_the_base_and_omission_sends_nothing() -> None:
    _, [base] = _call([_reply(200, ONE_ANSWER)], MODEL, "hi", lora_adapter=None)
    _, [default] = _call([_reply(200, ONE_ANSWER)], MODEL, "hi")
    assert base == {"model": MODEL, "input": "hi", "lora_adapter": None}
    assert default == {"model": MODEL, "input": "hi"}


@pytest.mark.parametrize("arguments", [{}, {"input": "a", "inputs": [{"input": "b"}]}])
def test_exactly_one_of_input_and_inputs(arguments: dict[str, Any]) -> None:
    with pytest.raises(RequestError, match="exactly one of input and inputs"):
        _call([], MODEL, **arguments)


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        ({"model": MODEL}, "no results list"),
        ({"model": MODEL, "results": [{"answers": []}]}, "1 results for 2 inputs"),
        ({"model": MODEL, "results": [{"answers": []}, {}]}, "neither answers nor an error"),
    ],
)
def test_a_batch_reply_that_does_not_match_the_inputs_is_refused(body: dict[str, Any], problem: str) -> None:
    with pytest.raises(RequestError, match=problem) as raised:
        _call([_reply(200, body)], MODEL, inputs=[{"input": "a"}, {"input": "b"}])
    assert raised.value.code == "INVALID_RESPONSE"


def test_a_single_reply_without_answers_is_refused() -> None:
    with pytest.raises(RequestError, match="no answers list"):
        _call([_reply(200, {"model": MODEL, "results": []})], MODEL, "hi")
