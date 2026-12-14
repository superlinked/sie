"""Replays conformance/openai_generation/unknown_field_vectors.json on the single-instance server."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sie_server.api import openai_completions, openai_local

VECTORS = Path(__file__).resolve().parents[4] / "conformance/openai_generation/unknown_field_vectors.json"
CASES = json.loads(VECTORS.read_text())["cases"]


def _refusal(validate: Callable[[dict[str, Any]], object], body: dict[str, Any]) -> tuple[str, str]:
    with pytest.raises((HTTPException, openai_completions._CompletionError)) as raised:
        validate(body)
    error = raised.value
    if isinstance(error, HTTPException):
        return error.detail["param"], error.detail["message"]
    return error.param, str(error)


def _rerank_refusal(body: dict[str, Any]) -> tuple[str, str]:
    app = FastAPI()
    app.include_router(openai_local.router)
    app.state.registry = MagicMock()
    response = TestClient(app, raise_server_exceptions=False).post("/v1/rerank", json=body)
    assert response.status_code == 400
    error = response.json()["error"]
    return error["param"], error["message"]


def _refusals(case: dict[str, Any]) -> list[tuple[str, str]]:
    if case["route"] == "/v1/chat/completions":
        return [
            _refusal(validate, case["body"])
            for validate in (
                openai_local._validate_cuda_chat_body,
                openai_local._validate_mlx_chat_body,
            )
        ]
    if case["route"] == "/v1/completions":
        return [_refusal(openai_completions._parse_params, case["body"])]
    return [_rerank_refusal(case["body"])]


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_an_unknown_field_name_is_repeated_up_to_64_characters(case: dict[str, Any]) -> None:
    [unknown] = case["body"].keys() - {"model", "messages", "prompt", "query", "documents"}
    for param, message in _refusals(case):
        assert param == case["param"]
        assert f"'{param}'" in message
        if len(unknown) > len(param):
            assert unknown not in message
