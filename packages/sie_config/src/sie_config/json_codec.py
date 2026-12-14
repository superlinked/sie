"""JSON for sie-config, on the standard library.

``loads`` accepts exactly the documents meteorjson (the orjson fork sie-config
used before) accepts, and refuses the rest:

- input is UTF-8 bytes, or a str that encodes to UTF-8. A byte order mark,
  invalid UTF-8 and unpaired surrogates, raw or escaped, are refused;
- ``NaN``, ``Infinity``, ``-Infinity`` and numbers that overflow a double are
  refused;
- integers outside the signed and unsigned 64-bit range become floats;
- nesting deeper than 1024 arrays and objects is refused.

Every refusal raises ``json.JSONDecodeError``.

``dumps`` writes compact UTF-8 JSON with non-ASCII text unescaped. It refuses
NaN and infinities with ``ValueError``, so a non-finite value fails in
sie-config instead of in a consumer such as the gateway. Enums are written by
value, dates and times in ISO 8601, UUIDs as strings and dataclasses as
objects, as meteorjson writes them.
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
import json
import math
import re
import uuid
from collections.abc import Callable
from typing import Any

# meteorjson refuses a document nested deeper than this many containers.
_MAX_DEPTH = 1024
_INT_MIN = -(2**63)
_INT_MAX = 2**64 - 1
# 2**64 - 1 has 20 digits, so a longer integer is out of range without int().
_MAX_INT_DIGITS = 20
_BOM = b"\xef\xbb\xbf"
_STRING_OR_BRACKET = re.compile(rb'"(?:[^"\\]|\\.)*"|[\[\]{}]', re.DOTALL)
# Text that is valid UTF-8 can only carry a surrogate as a \uD800-\uDFFF escape.
_SURROGATE_ESCAPE = re.compile(r"\\u[dD][89a-fA-F]")
_SURROGATE = re.compile("[\ud800-\udfff]")


def _refuse(message: str, document: str = "", position: int = 0) -> json.JSONDecodeError:
    return json.JSONDecodeError(message, document, position)


def _parse_int(text: str) -> int | float:
    if len(text.lstrip("-")) <= _MAX_INT_DIGITS:
        number = int(text)
        if _INT_MIN <= number <= _INT_MAX:
            return number
    return _parse_float(text)


def _parse_float(text: str) -> float:
    number = float(text)
    if math.isinf(number):
        raise _refuse("number is infinity when parsed as double", text)
    return number


def _parse_constant(text: str) -> float:
    raise _refuse(f"{text} is not valid JSON", text)


_DECODER = json.JSONDecoder(parse_float=_parse_float, parse_int=_parse_int, parse_constant=_parse_constant)


def _check_depth(raw: bytes) -> None:
    if raw.count(b"[") + raw.count(b"{") <= _MAX_DEPTH:
        return
    depth = 0
    for match in _STRING_OR_BRACKET.finditer(raw):
        token = match.group()
        if token in (b"[", b"{"):
            depth += 1
            if depth > _MAX_DEPTH:
                raise _refuse("depth limit exceeded", "", match.start())
        elif token in (b"]", b"}"):
            depth -= 1


def _check_surrogates(value: object, text: str) -> None:
    if not _SURROGATE_ESCAPE.search(text):
        return
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if _SURROGATE.search(item):
                raise _refuse("unpaired surrogate in string", text)
        elif isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)


def loads(data: bytes | bytearray | memoryview | str) -> Any:
    """Parse one JSON document, accepting what meteorjson accepts."""
    if isinstance(data, str):
        try:
            raw = data.encode("utf-8")
        except UnicodeEncodeError as error:
            raise _refuse("str is not valid UTF-8: surrogates not allowed", data, error.start) from error
    else:
        raw = bytes(data)
    if raw.startswith(_BOM):
        raise _refuse("UTF-8 byte order mark (BOM) is not supported")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise _refuse("str is not valid UTF-8", "", error.start) from error
    _check_depth(raw)
    try:
        value = _DECODER.decode(text)
    except RecursionError as error:
        raise _refuse("depth limit exceeded", text) from error
    _check_surrogates(value, text)
    return value


def _native(value: object) -> object:
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, datetime.datetime | datetime.date | datetime.time):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    raise TypeError(f"Type is not JSON serializable: {type(value).__name__}")


def dumps(
    value: object,
    *,
    sort_keys: bool = False,
    default: Callable[[Any], object] | None = None,
) -> bytes:
    """Serialize ``value`` as compact UTF-8 JSON, refusing NaN and infinities."""

    def fallback(item: object) -> object:
        try:
            return _native(item)
        except TypeError:
            if default is None:
                raise
            return default(item)

    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
        sort_keys=sort_keys,
        default=fallback,
    ).encode("utf-8")
