"""Replays conformance/model_not_found/echo_vectors.json on the single-instance server's not-found message."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from fastapi import HTTPException
from sie_server.api.generate import generate
from sie_server.core.model_suggestions import model_not_found_message

if TYPE_CHECKING:
    from fastapi import Request

VECTORS = Path(__file__).resolve().parents[4] / "conformance/model_not_found/echo_vectors.json"
DOCUMENT = json.loads(VECTORS.read_text())
CASES = DOCUMENT["cases"]
SLASH_PATH_CASES = DOCUMENT["slash_path_cases"]


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_the_requested_model_is_repeated_up_to_64_characters(case: dict[str, Any]) -> None:
    assert model_not_found_message(case["model"], ["BAAI/bge-m3"]) == f"Model '{case['shown']}' not found"


@pytest.mark.parametrize("case", SLASH_PATH_CASES, ids=[case["name"] for case in SLASH_PATH_CASES])
def test_a_slash_model_path_is_repeated_up_to_64_characters(case: dict[str, Any]) -> None:
    # The refusal comes before the registry lookup, so it never reads the request.
    with pytest.raises(HTTPException) as refused:
        asyncio.run(generate(case["model"], cast("Request", None)))

    assert refused.value.status_code == 400
    assert refused.value.detail == {
        "code": "MODEL_NOT_FOUND",
        "message": (
            f"model path '{case['shown']}' uses HuggingFace-style slashes; "
            f"use the SIE-safe id '{case['sie_safe']}' (double-underscore separator)"
        ),
        "param": "model",
    }
