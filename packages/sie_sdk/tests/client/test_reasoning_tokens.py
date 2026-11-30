"""Usage keeps the count of completion tokens a model spent on reasoning."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from sie_sdk import SIEClient
from sie_sdk.client.async_ import _parse_generate_result_async
from sie_sdk.client.sync import _parse_generate_result

_GENERATE_PARSERS = (_parse_generate_result, _parse_generate_result_async)
_USAGE = {"prompt_tokens": 9, "completion_tokens": 40, "total_tokens": 49}


@pytest.mark.parametrize("parse", _GENERATE_PARSERS)
@pytest.mark.parametrize("reasoning", [0, 32])
def test_generate_usage_keeps_reasoning_tokens(parse, reasoning: int) -> None:
    usage = {**_USAGE, "completion_tokens_details": {"reasoning_tokens": reasoning}}

    result = parse({"model": "m", "text": "", "usage": usage}, request=None)

    assert result["usage"]["completion_tokens_details"] == {"reasoning_tokens": reasoning}
    assert result["usage"]["completion_tokens"] == 40


@pytest.mark.parametrize("parse", _GENERATE_PARSERS)
@pytest.mark.parametrize(
    "details",
    [None, {}, {"reasoning_tokens": -1}, {"reasoning_tokens": True}, {"reasoning_tokens": "32"}, [32]],
)
def test_generate_usage_drops_absent_or_malformed_reasoning_tokens(parse, details) -> None:
    usage: dict[str, object] = dict(_USAGE)
    if details is not None:
        usage["completion_tokens_details"] = details

    result = parse({"model": "m", "text": "hi", "usage": usage}, request=None)

    assert "completion_tokens_details" not in result["usage"]


def _chat(usage: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
        "usage": usage,
    }


def _response(payload: dict[str, Any]) -> MagicMock:
    response = MagicMock()
    response.status_code = 200
    response.headers = {}
    response.content = json.dumps(payload).encode()
    response.json.return_value = payload
    return response


def test_chat_completion_usage_carries_reasoning_tokens() -> None:
    usage = {**_USAGE, "completion_tokens_details": {"reasoning_tokens": 40}}
    with patch("sie_sdk.client.sync.httpx.Client") as client_cls:
        client_cls.return_value.post.return_value = _response(_chat(usage))
        client = SIEClient("http://localhost:8080")
        out = client.chat_completions("m", [{"role": "user", "content": "hi"}], max_completion_tokens=40)
        client.close()

    assert out["usage"]["completion_tokens_details"] == {"reasoning_tokens": 40}
    assert out["choices"][0]["finish_reason"] == "length"
