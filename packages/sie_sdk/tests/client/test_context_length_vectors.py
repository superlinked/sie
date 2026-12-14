"""The SDK classifies the gateway's answer to an input over the context window.

The OpenAI-compatible routes send OpenAI's ``context_length_exceeded`` in the
body and the SIE code in ``X-SIE-Error-Code``. The cases come from
``conformance/openai_generation/context_length_vectors.json``, which the
gateway replays as what it answers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from sie_sdk.client._shared import handle_error
from sie_sdk.client.errors import InputTooLongError, RequestError

VECTORS = Path(__file__).resolve().parents[4] / "conformance/openai_generation/context_length_vectors.json"
CASES = json.loads(VECTORS.read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_the_sie_code_in_the_header_classifies_the_error(case: dict[str, Any]) -> None:
    response = httpx.Response(case["status"], headers=case["headers"], json=case["body"])

    with pytest.raises(RequestError) as raised:
        handle_error(response)

    assert raised.value.code == case["sdk"]["code"]
    assert raised.value.status_code == case["status"]
    assert isinstance(raised.value, InputTooLongError) is case["sdk"]["input_too_long"]
    assert str(raised.value) == case["body"]["error"]["message"]
