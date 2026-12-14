"""Canonical JSON bytes for values that are hashed or compared byte for byte.

The bundle configuration hash is computed by the worker, the config service and
the gateway over these bytes, so they are a wire contract. The shared vectors in
``conformance/bundle_config_hash/canonical_json_vectors.json`` pin them for this
encoder and for the gateway's serde_json. The format, using only the standard
library:

- object keys sorted by code point at every level, no whitespace;
- strings as UTF-8, escaping only the quote, the backslash and U+0000 to U+001F;
- integers in the signed or unsigned 64-bit range;
- floats as the shortest round-trip digits, in decimal notation for
  ``1e-5 <= |x| < 1e16`` and otherwise as ``<digits>e+<exp>`` or
  ``<digits>e-<exp>`` without exponent padding; NaN and infinities as ``null``;
- enums by value; dates, times and datetimes in ISO 8601, with a UTC offset
  rounded to the nearest minute.

For every value listed above the output is
``orjson.dumps(value, option=orjson.OPT_SORT_KEYS)``. A value orjson refuses
raises ``TypeError`` here too. So do dataclasses and UUIDs, which orjson
serializes but which never reach a hash.
"""

from __future__ import annotations

import datetime
import enum
import json
import math
from collections.abc import Sequence
from typing import Any

# orjson refuses a value nested deeper than this many containers.
_MAX_DEPTH = 254
_INT_MIN = -(2**63)
_INT_MAX = 2**64 - 1
_encode_str = json.encoder.encode_basestring  # type: ignore[attr-defined]


def dumps(value: object) -> bytes:
    """Serialize ``value`` to canonical JSON bytes."""
    parts: list[str] = []
    _encode(value, parts, 0)
    try:
        return "".join(parts).encode("utf-8")
    except UnicodeEncodeError as error:
        msg = "str is not valid UTF-8: surrogates not allowed"
        raise TypeError(msg) from error


def format_float(value: float) -> str:
    """The canonical spelling of one float."""
    if math.isnan(value) or math.isinf(value):
        return "null"
    text = repr(value)
    mantissa, separator, exponent_text = text.partition("e")
    if not separator:
        # repr is in decimal notation for 1e-4 <= |x| < 1e16, as is the canonical form.
        return text
    exponent = int(exponent_text)
    if exponent == -5:
        # repr switches to exponent notation one decade earlier than the canonical form.
        sign = "-" if mantissa.startswith("-") else ""
        digits = mantissa.lstrip("-").replace(".", "")
        return f"{sign}0.0000{digits}"
    return f"{mantissa}e{'+' if exponent > 0 else '-'}{abs(exponent)}"


def _encode(value: object, parts: list[str], depth: int) -> None:
    if isinstance(value, str):
        parts.append(_encode_str(value))
    elif value is None:
        parts.append("null")
    elif value is True:
        parts.append("true")
    elif value is False:
        parts.append("false")
    elif isinstance(value, enum.Enum):
        _encode(value.value, parts, depth)
    elif isinstance(value, int):
        number = int(value)
        if not _INT_MIN <= number <= _INT_MAX:
            msg = "Integer exceeds 64-bit range"
            raise TypeError(msg)
        parts.append(str(number))
    elif type(value) is float:
        parts.append(format_float(value))
    elif isinstance(value, dict):
        _encode_object(value, parts, depth + 1)
    elif isinstance(value, list) or type(value) is tuple:
        _encode_array(value, parts, depth + 1)
    elif type(value) is datetime.datetime:
        parts.append(f'"{_format_datetime(value)}"')
    elif type(value) is datetime.date:
        parts.append(f'"{value.isoformat()}"')
    elif type(value) is datetime.time:
        if value.tzinfo is not None:
            msg = "datetime.time must not have tzinfo set"
            raise TypeError(msg)
        parts.append(f'"{value.isoformat()}"')
    else:
        msg = f"Type is not JSON serializable: {type(value).__name__}"
        raise TypeError(msg)


def _format_datetime(value: datetime.datetime) -> str:
    local = value.replace(tzinfo=None).isoformat()
    if value.tzinfo is None:
        return local
    offset = value.utcoffset() or datetime.timedelta(0)
    # Whole seconds of the offset, microseconds dropped, as orjson reads them.
    seconds = offset.seconds
    if seconds == 0:
        return f"{local}+00:00"
    sign = "+"
    if offset.days < 0:
        sign = "-"
        seconds = 86400 - seconds
    hours, remainder = divmod(seconds, 3600)
    minutes, leftover = divmod(remainder, 60)
    # Round half up to the minute, without carrying into the hour.
    if leftover >= 30:
        minutes += 1
    return f"{local}{sign}{hours:02d}:{minutes:02d}"


def _encode_object(value: dict[Any, Any], parts: list[str], depth: int) -> None:
    if depth > _MAX_DEPTH:
        msg = "Recursion limit reached"
        raise TypeError(msg)
    if not all(type(key) is str for key in value):
        msg = "Dict key must be str"
        raise TypeError(msg)
    parts.append("{")
    for index, key in enumerate(sorted(value)):
        if index:
            parts.append(",")
        parts.append(_encode_str(key))
        parts.append(":")
        _encode(value[key], parts, depth)
    parts.append("}")


def _encode_array(value: Sequence[object], parts: list[str], depth: int) -> None:
    if depth > _MAX_DEPTH:
        msg = "Recursion limit reached"
        raise TypeError(msg)
    parts.append("[")
    for index, item in enumerate(value):
        if index:
            parts.append(",")
        _encode(item, parts, depth)
    parts.append("]")
