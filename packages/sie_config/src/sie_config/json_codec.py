"""JSON for sie-config, on the standard library.

``loads`` accepts exactly the documents meteorjson (the orjson fork sie-config
used before) accepts, and refuses the rest:

- input is UTF-8 bytes, or a str that encodes to UTF-8. A byte order mark,
  invalid UTF-8 and unpaired surrogates, raw or escaped, are refused, also in
  an object member that a later duplicate key replaces;
- ``NaN``, ``Infinity``, ``-Infinity`` and numbers that overflow a double are
  refused;
- integers outside the signed and unsigned 64-bit range become floats;
- nesting deeper than 1024 arrays and objects is refused.

Every refusal raises ``json.JSONDecodeError``.

``dumps`` writes compact UTF-8 JSON with non-ASCII text unescaped. It refuses
NaN and infinities with ``ValueError``, so a non-finite value fails in
sie-config instead of in a consumer such as the gateway, and object keys that
are not ``str`` with ``TypeError``, as meteorjson does, so ``{1: a, "1": b}``
cannot become two equal keys. YAML can carry both into a config (``.nan``,
``.inf``, ``1:``): ``first_non_finite`` and ``first_non_str_key`` find them
before they get here, and ``non_finite_as_null`` writes NaN and infinities as
``null``, as meteorjson did, where a stored config must still be served. Enums are written by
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
from collections.abc import Callable, Iterator
from typing import Any

# meteorjson refuses a document nested deeper than this many containers.
_MAX_DEPTH = 1024
_INT_MIN = -(2**63)
_INT_MAX = 2**64 - 1
# 2**64 - 1 has 20 digits, so a longer integer is out of range without int().
_MAX_INT_DIGITS = 20
_BOM = b"\xef\xbb\xbf"
_QUOTE, _BACKSLASH = 0x22, 0x5C
_OPENING = frozenset(b"[{")
_CLOSING = frozenset(b"]}")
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
    # One linear pass over the bytes. Brackets inside strings do not count. An
    # unterminated string ends the count, and the parser then refuses the body.
    depth = 0
    in_string = escaped = False
    for position, byte in enumerate(raw):
        if in_string:
            if escaped:
                escaped = False
            elif byte == _BACKSLASH:
                escaped = True
            elif byte == _QUOTE:
                in_string = False
        elif byte == _QUOTE:
            in_string = True
        elif byte in _OPENING:
            depth += 1
            if depth > _MAX_DEPTH:
                raise _refuse("depth limit exceeded", "", position)
        elif byte in _CLOSING:
            depth -= 1


def _holds_surrogate(value: object) -> bool:
    """Whether a str, or a str in nested arrays, holds a surrogate.

    Objects are not entered: ``_checked_object`` checks each one as it is built.
    """
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if _SURROGATE.search(item):
                return True
        elif isinstance(item, list):
            pending.extend(item)
    return False


def _checked_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # Every member is checked before dict() keeps only the last of duplicate keys.
    for key, value in pairs:
        if _SURROGATE.search(key) or _holds_surrogate(value):
            raise _refuse("unpaired surrogate in string")
    return dict(pairs)


# Used only for text with a surrogate escape, so other documents skip the hook.
_CHECKING_DECODER = json.JSONDecoder(
    parse_float=_parse_float,
    parse_int=_parse_int,
    parse_constant=_parse_constant,
    object_pairs_hook=_checked_object,
)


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
    decoder = _CHECKING_DECODER if _SURROGATE_ESCAPE.search(text) else _DECODER
    try:
        value = decoder.decode(text)
    except RecursionError as error:
        raise _refuse("recursion limit reached while parsing", text) from error
    if decoder is _CHECKING_DECODER and _holds_surrogate(value):
        raise _refuse("unpaired surrogate in string", text)
    return value


_JSON_SCALARS = (str, int, float, bool, type(None))
# YAML loads an unquoted date or timestamp as one, and dumps writes it in ISO 8601.
_ISO_VALUES = (datetime.date, datetime.datetime)
# The integers meteorjson wrote and ``loads`` accepts.
_MIN_INT = -(2**63)
_MAX_INT = 2**64 - 1


def _step_text(step: object) -> str:
    # A key with an unpaired surrogate is written as its escape, so the path
    # can go into a JSON answer.
    return f"{step}".encode("utf-8", "backslashreplace").decode("utf-8")


def _render(steps: list[tuple[object, bool]], *, key_hit: bool = False) -> str:
    """The dotted path of ``steps``, each a key or an index, built only on a hit."""
    parts: list[str] = []
    for position, (step, is_index) in enumerate(steps):
        if is_index:
            parts.append(f"[{step}]")
            continue
        last_key = key_hit and position == len(steps) - 1
        text = repr(step) if last_key and not isinstance(step, str) else _step_text(step)
        parts.append(f".{text}" if parts else text)
    return "".join(parts) or "<root>"


def _first_path(
    value: object,
    bad_value: Callable[[object], bool],
    bad_key: Callable[[object], bool] | None = None,
    *,
    refuse_cycles: bool = False,
) -> str | None:
    """Depth-first search for the first bad value or mapping key, returning its path.

    The search keeps one iterator and one step per level of the current path,
    and the ids of the containers it has entered, so a container shared through
    YAML aliases is walked once. It holds no path per node: the path is
    rendered from the current steps on a hit. With ``refuse_cycles``, a
    container met again while it is on the current path is a hit.
    """
    steps: list[tuple[object, bool]] = []
    iterators: list[tuple[Iterator[tuple[object, object]], bool, int]] = []
    seen: set[int] = set()
    on_path: set[int] = set()
    item = value
    while True:
        if bad_value(item):
            return _render(steps)
        if refuse_cycles and isinstance(item, dict | list | tuple) and id(item) in on_path:
            return _render(steps)
        if isinstance(item, dict | list | tuple) and id(item) not in seen:
            seen.add(id(item))
            on_path.add(id(item))
            children: Iterator[tuple[object, object]]
            if isinstance(item, dict):
                if bad_key is not None:
                    for key in item:
                        if bad_key(key):
                            return _render([*steps, (key, False)], key_hit=True)
                children, is_index = iter(item.items()), False
            else:
                children, is_index = enumerate(item), True
            iterators.append((children, is_index, id(item)))
            steps.append((None, is_index))
        while iterators:
            children, is_index, container = iterators[-1]
            entry = next(children, None)
            if entry is None:
                iterators.pop()
                steps.pop()
                on_path.discard(container)
                continue
            step, item = entry
            steps[-1] = (step, is_index)
            break
        else:
            return None


def _own_size(item: object) -> int:
    # One per node, plus at most what JSON writes for a scalar, so a scalar
    # written many times through aliases counts for what it writes. The digits
    # of an integer come from its bit length, without converting it.
    if isinstance(item, str):
        return 1 + len(item)
    if isinstance(item, bool) or item is None:
        return 6
    if isinstance(item, int):
        return 3 + (item.bit_length() * 1233 >> 12)
    if isinstance(item, float):
        return 1 + len(repr(item))
    if isinstance(item, datetime.date):
        return 1 + len(item.isoformat())
    return 1


def _first_expansion_past(value: object, cap: int, weigh: Callable[[object], int] = _own_size) -> str | None:
    """The path of the first container whose size, with every alias expanded, passes ``cap``.

    The size of a mapping is one, plus the weight of each key, plus the size
    of each value. A list is one plus the size of each item, and a scalar is
    its weight. A container shared through YAML aliases is sized once and its
    size is kept by id, so the work is linear in the distinct containers, not
    in the expanded size. The first container found past the cap is the
    deepest one on its path. A container met again while it is on the current
    path also passes the cap, as its expansion has no end.
    """
    sizes: dict[int, int] = {}
    steps: list[tuple[object, bool]] = []
    frames: list[tuple[Iterator[tuple[object, object]], bool, int]] = []
    totals: list[int] = []
    on_path: set[int] = set()
    item = value
    while True:
        if isinstance(item, dict | list | tuple):
            known = sizes.get(id(item))
            if known is None and id(item) in on_path:
                return _render(steps)
            if known is None:
                children: Iterator[tuple[object, object]]
                if isinstance(item, dict):
                    children, is_index = iter(item.items()), False
                    total = 1 + sum(weigh(key) for key in item)
                else:
                    children, is_index = enumerate(item), True
                    total = 1
                if total > cap:
                    return _render(steps)
                frames.append((children, is_index, id(item)))
                on_path.add(id(item))
                totals.append(total)
                steps.append((None, is_index))
            else:
                totals[-1] += known
        elif totals:
            totals[-1] += weigh(item)
        else:
            return None
        while frames:
            if totals[-1] > cap:
                steps.pop()
                return _render(steps)
            children, is_index, container = frames[-1]
            entry = next(children, None)
            if entry is None:
                frames.pop()
                steps.pop()
                on_path.discard(container)
                size = totals.pop()
                sizes[container] = size
                if totals:
                    totals[-1] += size
                continue
            step, item = entry
            steps[-1] = (step, is_index)
            break
        else:
            return None


def _is_non_finite(item: object) -> bool:
    return isinstance(item, float) and not math.isfinite(item)


def _is_unsupported(item: object) -> bool:
    if isinstance(item, str):
        return _SURROGATE.search(item) is not None
    if isinstance(item, float):
        return not math.isfinite(item)
    if isinstance(item, int) and not isinstance(item, bool):
        return not _MIN_INT <= item <= _MAX_INT
    return not isinstance(item, (dict, list, *_JSON_SCALARS, *_ISO_VALUES))


def first_non_finite(value: object) -> str | None:
    """The dotted path of the first NaN or infinity in ``value``, or None."""
    return _first_path(value, _is_non_finite)


def first_non_str_key(value: object) -> str | None:
    """The dotted path of the first mapping key that is not a ``str``, or None."""
    return _first_path(value, lambda _item: False, lambda key: type(key) is not str)


def _first_deeper_than(value: object, limit: int) -> str | None:
    """The path of the first container nested deeper than ``limit``, counting every alias where it is used.

    The root container is at depth one. The height of each container is kept
    by id, so a container reached again through an alias is checked at that
    depth without being walked again.
    """
    heights: dict[int, int] = {}
    steps: list[tuple[object, bool]] = []
    frames: list[tuple[Iterator[tuple[object, object]], bool, int]] = []
    tallest: list[int] = []
    on_path: set[int] = set()
    item = value
    while True:
        if isinstance(item, dict | list | tuple):
            known = heights.get(id(item))
            if known is None and (id(item) in on_path or len(frames) + 1 > limit):
                return _render(steps)
            if known is None:
                children: Iterator[tuple[object, object]]
                if isinstance(item, dict):
                    children, is_index = iter(item.items()), False
                else:
                    children, is_index = enumerate(item), True
                frames.append((children, is_index, id(item)))
                on_path.add(id(item))
                tallest.append(0)
                steps.append((None, is_index))
            elif len(frames) + known > limit:
                return _render(steps)
            else:
                tallest[-1] = max(tallest[-1], known)
        while frames:
            children, is_index, container = frames[-1]
            entry = next(children, None)
            if entry is None:
                frames.pop()
                steps.pop()
                on_path.discard(container)
                height = 1 + tallest.pop()
                heights[container] = height
                if tallest:
                    tallest[-1] = max(tallest[-1], height)
                continue
            step, item = entry
            steps[-1] = (step, is_index)
            break
        else:
            return None


def first_deeper_than(value: object, limit: int) -> str | None:
    """The dotted path of the first mapping or list nested deeper than ``limit``, or None.

    ``dumps`` writes every alias in full, so an anchor used below another
    counts at the depth where it is used.
    """
    return _first_deeper_than(value, limit)


def first_cycle(value: object) -> str | None:
    """The dotted path where ``value`` holds a container inside itself, or None.

    YAML can load ``&a {x: *a}``, a mapping that holds itself. JSON cannot
    carry it, and ``dumps`` refuses it. A container reached twice through
    aliases without holding itself is not a cycle.
    """
    return _first_path(value, lambda _item: False, refuse_cycles=True)


def first_expansion_past(value: object, cap: int) -> str | None:
    """The dotted path of the first container larger than ``cap`` once its aliases are expanded, or None.

    The size counts one per mapping, list, scalar and mapping key, plus the
    length of each string and key and at most the characters JSON writes for
    any other scalar. ``dumps`` writes every alias of a YAML anchor in
    full, so a chain of anchors, each holding several aliases of the one
    before, writes a size exponential in the chain's length.
    """
    return _first_expansion_past(value, cap)


def _one(_item: object) -> int:
    return 1


def first_node_count_past(value: object, cap: int) -> str | None:
    """The dotted path of the first container of more than ``cap`` YAML nodes once its aliases are expanded, or None.

    A node is a mapping, a list or a scalar, a mapping key included: what a
    YAML parser emits a start or scalar event for. YAML written without
    anchors or aliases holds each expanded node once. Shared containers are
    counted once each, as in ``first_expansion_past``.
    """
    return _first_expansion_past(value, cap, _one)


def first_unsupported_value(value: object) -> str | None:
    """The dotted path of the first value or key JSON cannot carry, or None.

    JSON carries mappings, lists, strings without unpaired surrogates, integers
    from -(2**63) to 2**64 - 1 (what meteorjson wrote and ``loads`` accepts),
    finite floats, booleans and null. Dates and datetimes are carried too, as
    ``dumps`` writes them in ISO 8601. Anything else a YAML document can load,
    such as bytes (``!!binary``) or sets (``!!set``), is refused here.
    """
    return _first_path(
        value,
        _is_unsupported,
        lambda key: not isinstance(key, str) or _SURROGATE.search(key) is not None,
    )


def non_finite_as_null(value: Any) -> Any:
    """A copy of ``value`` with every NaN and infinity replaced by None."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: non_finite_as_null(child) for key, child in value.items()}
    if isinstance(value, list | tuple):
        return [non_finite_as_null(child) for child in value]
    return value


def _refuse_non_str_keys(value: object) -> None:
    pending = [value]
    seen: set[int] = set()
    while pending:
        item = pending.pop()
        if not isinstance(item, dict | list | tuple) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, dict):
            if not all(type(key) is str for key in item):
                raise TypeError("Dict key must be str")
            pending.extend(item.values())
        else:
            pending.extend(item)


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
    """Serialize ``value`` as compact UTF-8 JSON, refusing NaN, infinities and non-str keys."""

    def fallback(item: object) -> object:
        try:
            converted = _native(item)
        except TypeError:
            if default is None:
                raise
            converted = default(item)
        _refuse_non_str_keys(converted)
        return converted

    _refuse_non_str_keys(value)

    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
        sort_keys=sort_keys,
        default=fallback,
    ).encode("utf-8")
