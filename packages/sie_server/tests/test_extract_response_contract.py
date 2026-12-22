"""Every surface that describes an extract result item must agree with one declaration.

``packages/wire-fixtures/extract_response.json`` declares one member of the
extract response's ``items`` as the server returns it: its fields, the required
ones, and for each kind of result row its fields, required keys and integer
arrays. Each case compares one aspect of one surface with the declaration: the
runtime TypedDicts, the server and gateway ``openapi.json`` documents, and the
required row keys the Python SDK checks.
"""

from __future__ import annotations

import json
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import pytest
from sie_sdk.client._shared import _EXTRACT_REQUIRED_KEYS
from sie_server.types.responses import ExtractResult

_PACKAGES = Path(__file__).resolve().parents[2]
_DECLARATION: dict[str, Any] = json.loads((_PACKAGES / "wire-fixtures" / "extract_response.json").read_text())
_KINDS = tuple(_DECLARATION["rows"])
_ROW_ASPECTS = ("fields", "required", "integer_arrays")
_DOCUMENT_ROW_ASPECTS = (*_ROW_ASPECTS, "boxes")


def _declared(part: str, aspect: str) -> list[str]:
    if part == "result":
        return _DECLARATION[aspect]
    # Every integer-array field of a row must have the declared box shape.
    return _DECLARATION["rows"][part]["integer_arrays" if aspect == "boxes" else aspect]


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


def _types(schema: dict[str, Any]) -> set[str]:
    declared = schema.get("type", [])
    return {declared} if isinstance(declared, str) else set(declared)


def _is_box(array: dict[str, Any], schemas: dict[str, Any]) -> bool:
    """An array of exactly the declared number of items in the declared integer format."""
    box = _DECLARATION["box"]
    items = _resolve(array["items"], schemas)
    return (
        array.get("minItems") == box["items"]
        and array.get("maxItems") == box["items"]
        and items.get("format") == box["format"]
    )


def _object_surface(schema: dict[str, Any], schemas: dict[str, Any]) -> dict[str, list[str]]:
    properties = {name: _resolve(prop, schemas) for name, prop in schema.get("properties", {}).items()}
    integer_arrays = [
        name
        for name, prop in properties.items()
        if "array" in _types(prop) and "integer" in _types(_resolve(prop["items"], schemas))
    ]
    return {
        "fields": list(properties),
        "required": schema.get("required", []),
        "integer_arrays": integer_arrays,
        "boxes": [name for name in integer_arrays if _is_box(properties[name], schemas)],
    }


def _document(package: str) -> dict[str, dict[str, list[str]]]:
    document = json.loads((_PACKAGES / package / "openapi.json").read_text())
    schemas = document["components"]["schemas"]
    response = document["paths"][_DECLARATION["path"]]["post"]["responses"]["200"]
    body = _resolve(response["content"]["application/json"]["schema"], schemas)
    result = _resolve(_resolve(body["properties"]["items"], schemas)["items"], schemas)
    surface = {"result": _object_surface(result, schemas)}
    for kind in _KINDS:
        if kind in result.get("properties", {}):
            rows = _resolve(result["properties"][kind], schemas)
            surface[kind] = _object_surface(_resolve(rows["items"], schemas), schemas)
        else:
            surface[kind] = {"fields": [], "required": [], "integer_arrays": [], "boxes": []}
    return surface


def _is_integer_list(annotation: Any) -> bool:
    if get_origin(annotation) in (Union, types.UnionType):
        return any(_is_integer_list(arg) for arg in get_args(annotation) if arg is not type(None))
    return get_origin(annotation) is list and get_args(annotation) == (int,)


def _runtime() -> dict[str, dict[str, list[str]]]:
    hints = get_type_hints(ExtractResult)
    surface = {"result": {"fields": list(hints)}}
    for kind in _KINDS:
        (row_type,) = get_args(hints[kind])
        row_hints = get_type_hints(row_type)
        surface[kind] = {
            "fields": list(row_hints),
            "integer_arrays": [name for name, annotation in row_hints.items() if _is_integer_list(annotation)],
        }
    return surface


def _python_sdk() -> dict[str, dict[str, list[str]]]:
    return {kind: {"required": list(_EXTRACT_REQUIRED_KEYS[kind][1])} for kind in _KINDS}


_READERS: dict[str, Callable[[], dict[str, dict[str, list[str]]]]] = {
    "runtime": _runtime,
    "server document": lambda: _document("sie_server"),
    "gateway document": lambda: _document("sie_gateway"),
    "Python SDK": _python_sdk,
}


def _cases() -> list[Any]:
    aspects = [("result", "fields"), ("result", "required")] + [
        (kind, aspect) for kind in _KINDS for aspect in _DOCUMENT_ROW_ASPECTS
    ]
    return [
        pytest.param(surface, part, aspect, id=f"{surface}-{part}-{aspect}")
        for surface, reader in _READERS.items()
        for part, aspect in aspects
        if aspect in reader().get(part, {})
    ]


@pytest.mark.parametrize(("surface", "part", "aspect"), _cases())
def test_surface_agrees_with_declaration(surface: str, part: str, aspect: str) -> None:
    declared = set(_declared(part, aspect))
    actual = set(_READERS[surface]()[part][aspect])
    missing, extra = sorted(declared - actual), sorted(actual - declared)
    assert (missing, extra) == ([], []), f"{surface} {part} {aspect}: missing {missing}, not declared {extra}"


def test_every_surface_is_checked() -> None:
    """Guard the case list: a reader that stops reporting an aspect would silently drop its cases."""
    ids = {case.id for case in _cases()}
    for surface in ("server document", "gateway document"):
        assert {f"{surface}-result-fields", f"{surface}-result-required"} <= ids
        assert {f"{surface}-{kind}-{aspect}" for kind in _KINDS for aspect in _DOCUMENT_ROW_ASPECTS} <= ids
    assert {f"runtime-{kind}-{aspect}" for kind in _KINDS for aspect in ("fields", "integer_arrays")} <= ids
    assert {f"Python SDK-{kind}-required" for kind in _KINDS} <= ids
