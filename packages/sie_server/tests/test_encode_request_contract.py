"""Every surface that describes the encode request must agree with one declaration.

``packages/wire-fixtures/encode_request.json`` declares the encode request the
server accepts at runtime. Each case compares one aspect of one surface with it:
the runtime itself, the server and gateway ``openapi.json`` documents, the
Python SDK ``types.py`` and the TypeScript SDK ``types.ts``. A surface that
disagrees today is a strict expected failure naming the disagreement, so the
suite turns red when the surface is fixed and its mark is not removed. A separate
unmarked case pins each such disagreement to its recorded values, so the suite
also turns red when the surface drifts further.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

import msgspec
import numpy as np
import pytest
from sie_sdk import types as sdk_types
from sie_server.core.encode_pipeline import _ENCODE_OUTPUT_TYPES
from sie_server.core.inference_output import EncodeOutput
from sie_server.core.postprocessor import QuantizePostprocessor
from sie_server.types.requests import EncodeParams, EncodeRequest

_PACKAGES = Path(__file__).resolve().parents[2]
_DECLARATION: dict[str, Any] = json.loads((_PACKAGES / "wire-fixtures" / "encode_request.json").read_text())
_ENUMERATED = tuple(_DECLARATION["params"]["values"])
_ALL_ASPECTS = ("fields", "required", "params", *_ENUMERATED)

# The SDK type files declare no request body. What each SDK puts on the wire
# is pinned by sdk_requests.json, which both SDKs replay in their own tests.
_SURFACE_ASPECTS: dict[str, tuple[str, ...]] = {
    "runtime": _ALL_ASPECTS,
    "server document": _ALL_ASPECTS,
    "gateway document": _ALL_ASPECTS,
    "Python SDK types": _ENUMERATED,
    "TypeScript SDK types": _ENUMERATED,
    "SDK requests fixture": ("params",),
}

# (surface, aspect) -> (missing, not declared, reason)
_KNOWN_DISAGREEMENTS: dict[tuple[str, str], tuple[list[str], list[str], str]] = {
    ("server document", "output_dtype"): (
        ["ubinary", "uint8"],
        [],
        "server openapi.json leaves out uint8 and ubinary, which the server accepts",
    ),
    ("gateway document", "output_dtype"): (
        ["ubinary"],
        [],
        "gateway openapi.json leaves out ubinary, which the server accepts",
    ),
    ("TypeScript SDK types", "output_dtype"): (
        [],
        ["bfloat16"],
        "TypeScript outputDtype adds bfloat16, which the server refuses",
    ),
}


def _declared(aspect: str) -> list[str]:
    if aspect == "params":
        return _DECLARATION["params"]["fields"]
    if aspect in _ENUMERATED:
        return _DECLARATION["params"]["values"][aspect]
    return _DECLARATION[aspect]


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


def _document(package: str) -> dict[str, list[str]]:
    document = json.loads((_PACKAGES / package / "openapi.json").read_text())
    schemas = document["components"]["schemas"]
    content = document["paths"][_DECLARATION["path"]]["post"]["requestBody"]["content"]
    body = _resolve(content["application/json"]["schema"], schemas)
    params = _resolve(body["properties"]["params"], schemas)
    surface = {
        "fields": list(body["properties"]),
        "required": body.get("required", []),
        "params": list(params["properties"]),
    }
    for field in _ENUMERATED:
        schema = _resolve(params["properties"][field], schemas)
        if "items" in schema:
            schema = _resolve(schema["items"], schemas)
        surface[field] = schema["enum"]
    return surface


def _python_sdk() -> dict[str, list[str]]:
    return {"output_types": list(get_args(sdk_types.OutputType)), "output_dtype": list(get_args(sdk_types.OutputDType))}


def _typescript_sdk() -> dict[str, list[str]]:
    """The literal union behind each ``EncodeOptions`` member, read from ``types.ts``."""
    source = (_PACKAGES / "sie_ts_sdk" / "src" / "types.ts").read_text()
    options = re.search(r"^export interface EncodeOptions \{\n(.*?)^\}", source, re.MULTILINE | re.DOTALL)
    assert options is not None, "types.ts declares no EncodeOptions interface"
    surface = {}
    for field in _ENUMERATED:
        member = re.sub(r"_(\w)", lambda match: match.group(1).upper(), field)
        alias = re.search(rf"^\s*{member}\?: (\w+)(?:\[\])?;", options.group(1), re.MULTILINE)
        assert alias is not None, f"EncodeOptions declares no {member}"
        union = re.search(rf"^export type {alias.group(1)} = ([^;]+);", source, re.MULTILINE)
        assert union is not None, f"types.ts declares no type {alias.group(1)}"
        surface[field] = re.findall(r'"([^"]+)"', union.group(1))
    return surface


def _sdk_requests() -> dict[str, list[str]]:
    fixture = json.loads((_PACKAGES / "wire-fixtures" / "sdk_requests.json").read_text())
    sent = {
        key
        for case in fixture["cases"]
        if case["request"]["path"].startswith("/v1/encode/")
        for key in case["request"]["body"].get("params") or {}
    }
    return {"params": sorted(sent)}


def _quantizes(output_dtype: str) -> bool:
    output = EncodeOutput(dense=np.ones((1, 16), dtype=np.float32), batch_size=1)
    try:
        QuantizePostprocessor().quantize(output, output_dtype=output_dtype)
    except ValueError:
        return False
    return True


def _quantize_literals() -> set[str]:
    """Every string ``quantize`` compares ``output_dtype`` with, read from its source."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(QuantizePostprocessor.quantize)))
    return {
        constant.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "output_dtype"
        for comparator in node.comparators
        for constant in ast.walk(comparator)
        if isinstance(constant, ast.Constant) and isinstance(constant.value, str)
    }


def _runtime() -> dict[str, list[str]]:
    # The server parses output_dtype as any string and quantize decides, so the
    # accepted set is probed with every value quantize itself names and every
    # value any surface names.
    literals = _quantize_literals()
    assert literals, "quantize compares output_dtype with no string literal"
    candidates = literals | set(_declared("output_dtype"))
    for reader in (lambda: _document("sie_server"), lambda: _document("sie_gateway"), _python_sdk, _typescript_sdk):
        candidates.update(reader()["output_dtype"])
    return {
        "fields": [field.name for field in msgspec.structs.fields(EncodeRequest)],
        "required": [field.name for field in msgspec.structs.fields(EncodeRequest) if field.required],
        "params": [field.name for field in msgspec.structs.fields(EncodeParams)],
        "output_types": sorted(_ENCODE_OUTPUT_TYPES),
        "output_dtype": sorted(value for value in candidates if _quantizes(value)),
    }


_READERS: dict[str, Callable[[], dict[str, list[str]]]] = {
    "runtime": _runtime,
    "server document": lambda: _document("sie_server"),
    "gateway document": lambda: _document("sie_gateway"),
    "Python SDK types": _python_sdk,
    "TypeScript SDK types": _typescript_sdk,
    "SDK requests fixture": _sdk_requests,
}


def _cases() -> list[Any]:
    cases = []
    for surface, aspects in _SURFACE_ASPECTS.items():
        for aspect in aspects:
            known = _KNOWN_DISAGREEMENTS.get((surface, aspect))
            marks = [pytest.mark.xfail(strict=True, reason=known[2])] if known else []
            cases.append(pytest.param(surface, aspect, marks=marks, id=f"{surface}-{aspect}"))
    return cases


def _difference(surface: str, aspect: str) -> tuple[list[str], list[str]]:
    declared = set(_declared(aspect))
    actual = set(_READERS[surface]()[aspect])
    return sorted(declared - actual), sorted(actual - declared)


@pytest.mark.parametrize(("surface", "aspect"), _cases())
def test_surface_agrees_with_declaration(surface: str, aspect: str) -> None:
    missing, extra = _difference(surface, aspect)
    assert (missing, extra) == ([], []), f"{surface} {aspect}: missing {missing}, not declared {extra}"


@pytest.mark.parametrize(
    ("surface", "aspect"), list(_KNOWN_DISAGREEMENTS), ids=[f"{s}-{a}" for s, a in _KNOWN_DISAGREEMENTS]
)
def test_known_disagreement_is_the_recorded_one(surface: str, aspect: str) -> None:
    missing, extra, _ = _KNOWN_DISAGREEMENTS[(surface, aspect)]
    assert _difference(surface, aspect) == (missing, extra)


def test_every_known_disagreement_names_a_case() -> None:
    cases = {(surface, aspect) for surface, aspects in _SURFACE_ASPECTS.items() for aspect in aspects}
    assert set(_KNOWN_DISAGREEMENTS) <= cases
