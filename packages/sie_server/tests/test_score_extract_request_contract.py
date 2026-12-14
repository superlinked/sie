"""Every surface that describes the score or extract request must agree with one declaration.

``packages/wire-fixtures/score_request.json`` and ``extract_request.json``
declare the request the server accepts at runtime. Each case compares one
aspect of one surface with a declaration: the runtime itself, the server and
gateway ``openapi.json`` documents, and the cases of ``sdk_requests.json`` that
both SDKs replay. The SDK type files declare no request body, so what each SDK
puts on the wire is checked through that fixture.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import msgspec
import pytest
from sie_server.types.requests import ExtractParams, ExtractRequest, ScoreRequest

_PACKAGES = Path(__file__).resolve().parents[2]
_FIXTURES = _PACKAGES / "wire-fixtures"
_DECLARATIONS: dict[str, dict[str, Any]] = {
    operation: json.loads((_FIXTURES / f"{operation}_request.json").read_text()) for operation in ("score", "extract")
}
_RUNTIME: dict[str, tuple[type[msgspec.Struct], type[msgspec.Struct] | None]] = {
    "score": (ScoreRequest, None),
    "extract": (ExtractRequest, ExtractParams),
}


def _aspects(operation: str) -> tuple[str, ...]:
    return ("fields", "required", "params") if "params" in _DECLARATIONS[operation] else ("fields", "required")


def _declared(operation: str, aspect: str) -> list[str]:
    declaration = _DECLARATIONS[operation]
    return declaration["params"]["fields"] if aspect == "params" else declaration[aspect]


def _resolve(schema: dict[str, Any], schemas: dict[str, Any]) -> dict[str, Any]:
    """Follow ``$ref`` and drop the ``null`` branch of an optional field."""
    while True:
        if "$ref" in schema:
            schema = schemas[schema["$ref"].rsplit("/", 1)[-1]]
            continue
        variants = [v for v in schema.get("anyOf", schema.get("oneOf", [])) if v.get("type") != "null"]
        if len(variants) != 1:
            return schema
        schema = variants[0]


def _document(package: str, operation: str) -> dict[str, list[str]]:
    document = json.loads((_PACKAGES / package / "openapi.json").read_text())
    schemas = document["components"]["schemas"]
    content = document["paths"][_DECLARATIONS[operation]["path"]]["post"]["requestBody"]["content"]
    body = _resolve(content["application/json"]["schema"], schemas)
    surface = {"fields": list(body["properties"]), "required": body.get("required", [])}
    if "params" in body["properties"]:
        surface["params"] = list(_resolve(body["properties"]["params"], schemas)["properties"])
    return surface


def _runtime(operation: str) -> dict[str, list[str]]:
    request, params = _RUNTIME[operation]
    fields = msgspec.structs.fields(request)
    surface = {
        "fields": [field.name for field in fields],
        "required": [field.name for field in fields if field.required],
    }
    if params is not None:
        surface["params"] = [field.name for field in msgspec.structs.fields(params)]
    return surface


def _sdk_requests(operation: str) -> dict[str, list[str]]:
    """The members the SDK cases of this operation send, across all of them."""
    fixture = json.loads((_FIXTURES / "sdk_requests.json").read_text())
    bodies = [
        case["request"]["body"]
        for case in fixture["cases"]
        if case["request"]["path"].startswith(_DECLARATIONS[operation]["path"].split("{")[0])
    ]
    assert bodies, f"sdk_requests.json has no {operation} case"
    surface = {"fields": sorted({key for body in bodies for key in body})}
    if "params" in _DECLARATIONS[operation]:
        surface["params"] = sorted({key for body in bodies for key in body.get("params") or {}})
    return surface


_READERS: dict[str, Callable[[str], dict[str, list[str]]]] = {
    "runtime": _runtime,
    "server document": lambda operation: _document("sie_server", operation),
    "gateway document": lambda operation: _document("sie_gateway", operation),
    "SDK requests fixture": _sdk_requests,
}
# The SDK cases may leave a required member out to test the server's refusal,
# so they are compared on the fields they send, not on the required set.
_SURFACE_SKIPS = {("SDK requests fixture", "required")}


def _cases() -> list[Any]:
    return [
        pytest.param(operation, surface, aspect, id=f"{operation}-{surface}-{aspect}")
        for operation in _DECLARATIONS
        for surface in _READERS
        for aspect in _aspects(operation)
        if (surface, aspect) not in _SURFACE_SKIPS
    ]


@pytest.mark.parametrize(("operation", "surface", "aspect"), _cases())
def test_surface_agrees_with_declaration(operation: str, surface: str, aspect: str) -> None:
    declared = set(_declared(operation, aspect))
    actual = set(_READERS[surface](operation)[aspect])
    missing, extra = sorted(declared - actual), sorted(actual - declared)
    assert (missing, extra) == ([], []), f"{operation} {surface} {aspect}: missing {missing}, not declared {extra}"
