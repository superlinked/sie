"""The server's generation request surfaces must agree with the shared field fixture.

``packages/wire-fixtures/generate_request.json`` declares the top-level fields a
native generation request may carry. The gateway checks its accept-list and its
``openapi.json`` against the same file, so the two processes cannot drift apart
on a field without a test failing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sie_server.api.generate import _SUPPORTED_FIELDS
from sie_server.api.generate import router as generate_router
from sie_server.types.openapi import GenerateRequestModel

_PACKAGES = Path(__file__).resolve().parents[3]
_FIXTURE: dict[str, Any] = json.loads((_PACKAGES / "wire-fixtures" / "generate_request.json").read_text())
_FIELDS = set(_FIXTURE["fields"])
_DOCUMENTED = _FIELDS - set(_FIXTURE["server_undocumented"])


def _document_fields(package: str) -> set[str]:
    document = json.loads((_PACKAGES / package / "openapi.json").read_text())
    content = document["paths"][_FIXTURE["path"]]["post"]["requestBody"]["content"]
    name = content["application/json"]["schema"]["$ref"].rsplit("/", 1)[-1]
    return set(document["components"]["schemas"][name]["properties"])


def test_fixture_is_well_formed() -> None:
    assert len(_FIXTURE["fields"]) == len(_FIELDS)
    assert set(_FIXTURE["server_undocumented"]) <= _FIELDS
    assert _FIXTURE["reject"]
    assert not {vector["field"] for vector in _FIXTURE["reject"]} & _FIELDS


def test_server_accepts_exactly_the_declared_fields() -> None:
    assert set(_SUPPORTED_FIELDS) == _FIELDS


def test_request_model_declares_the_documented_fields() -> None:
    assert set(GenerateRequestModel.model_fields) == _DOCUMENTED


@pytest.mark.parametrize(("package", "expected"), [("sie_server", _DOCUMENTED), ("sie_gateway", _FIELDS)])
def test_openapi_document_declares_the_fields(package: str, expected: set[str]) -> None:
    assert _document_fields(package) == expected


@pytest.mark.parametrize("vector", _FIXTURE["reject"], ids=[vector["field"] for vector in _FIXTURE["reject"]])
def test_server_refuses_each_reject_vector(vector: dict[str, Any]) -> None:
    app = FastAPI()
    app.include_router(generate_router)
    app.state.registry = MagicMock()
    body = {**_FIXTURE["reject_base"], vector["field"]: vector["value"]}

    response = TestClient(app).post("/v1/generate/Qwen__Qwen3.5-4B", json=body)

    assert response.status_code == _FIXTURE["reject_error"]["status"]
    # The router alone answers with the bare ``detail``. The app wraps it in its error envelope.
    error = response.json()["detail"]
    assert error["code"] == _FIXTURE["reject_error"]["code"]
    assert error["param"] == vector["field"]
