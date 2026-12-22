"""The canonical JSON encoder writes the bundle configuration hash bytes.

The golden vectors and the shared conformance vectors run everywhere. The
corpus tests compare against meteorjson, the maintained orjson fork that wrote
these bytes before, byte for byte.
"""

from __future__ import annotations

import datetime
import enum
import hashlib
import importlib.util
import json
import random
import struct
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pytest
from sie_sdk.canonical_json import dumps


class _Color(enum.Enum):
    RED = "red"
    TWO = 2
    HALF = 0.5
    NESTED = {"b": [1, 2], "a": None}  # noqa: RUF012 -- an enum value, not a class attribute
    PAIR = (1, "x")


class _Level(enum.IntEnum):
    HIGH = 3


class _Name(str, enum.Enum):
    ALPHA = "alpha"


class _Str(str):
    __slots__ = ()


class _Int(int):
    pass


class _Dict(dict):
    pass


class _List(list):
    pass


class _Float(float):
    pass


class _Tuple(tuple):
    __slots__ = ()


class _DateTime(datetime.datetime):
    pass


class _Date(datetime.date):
    pass


def _tz(**offset: float) -> datetime.timezone:
    return datetime.timezone(datetime.timedelta(**offset))


_GOLDEN: list[tuple[object, bytes]] = [
    (None, b"null"),
    (True, b"true"),
    (False, b"false"),
    ("", b'""'),
    ({}, b"{}"),
    ([], b"[]"),
    ((1, "a"), b'[1,"a"]'),
    # Strings: UTF-8, only quote, backslash and C0 controls escaped.
    ("naïve 日本 🎉 \u2028\u2029", '"naïve 日本 🎉 \u2028\u2029"'.encode()),
    ("tab\tnl\n\r\b\f\x00\x01\x1f\x7f", b'"tab\\tnl\\n\\r\\b\\f\\u0000\\u0001\\u001f\x7f"'),
    ('"\\/', b'"\\"\\\\/"'),
    # Integers: the signed and unsigned 64-bit range.
    (
        [0, -1, 2**53 + 1, 2**63 - 1, -(2**63), 2**64 - 1],
        b"[0,-1,9007199254740993,9223372036854775807,-9223372036854775808,18446744073709551615]",
    ),
    # Floats: shortest round trip, decimal for 1e-5 <= |x| < 1e16.
    (
        [0.0, -0.0, 0.1, 100.0, 123456789.123, 1e15, 9999999999999998.0, 1e-4, 9.999999999999999e-5],
        b"[0.0,-0.0,0.1,100.0,123456789.123,1000000000000000.0,9999999999999998.0,0.0001,0.00009999999999999999]",
    ),
    ([1e-05, 2.5e-05, -1.2345678901234568e-05], b"[0.00001,0.000025,-0.000012345678901234568]"),
    ([9.999999999999999e-06, 1e-06, 2.5e-07, 1e-10, 5e-324], b"[9.999999999999999e-6,1e-6,2.5e-7,1e-10,5e-324]"),
    ([1e16, -1.5e17, 1e21, 1.7976931348623157e308], b"[1e+16,-1.5e+17,1e+21,1.7976931348623157e+308]"),
    ([float("nan"), float("inf"), float("-inf")], b"[null,null,null]"),
    # Keys: sorted by code point at every level.
    (
        {"b": 1, "a": {"z": 1, "y": 2}, "B": 3, "aa": 4, "é": 5, "日": 6, "🎉": 7, "\uffff": 8},
        '{"B":3,"a":{"y":2,"z":1},"aa":4,"b":1,"é":5,"日":6,"\uffff":8,"🎉":7}'.encode(),
    ),
    (OrderedDict([("b", 1), ("a", 2)]), b'{"a":2,"b":1}'),
    (_Dict(b=1, a=2), b'{"a":2,"b":1}'),
    ([_Str("s"), _Int(4), _List([1])], b'["s",4,[1]]'),
    # Enums by value.
    ([_Color.RED, _Color.TWO, _Color.HALF, _Level.HIGH, _Name.ALPHA], b'["red",2,0.5,3,"alpha"]'),
    ([_Color.NESTED, _Color.PAIR], b'[{"a":null,"b":[1,2]},[1,"x"]]'),
    # Dates and times in ISO 8601, offsets rounded half up to the minute.
    (
        [
            datetime.date(2026, 1, 2),
            datetime.date(5, 1, 2),
            datetime.datetime(2026, 1, 2, 3, 4, 5),  # noqa: DTZ001 -- naive datetimes are part of the contract
            datetime.datetime(999, 1, 2, 3, 4, 5, 600, tzinfo=datetime.timezone.utc),
            datetime.datetime(2026, 1, 2, tzinfo=_tz(hours=-5, minutes=-30)),
            datetime.time(1, 2, 3, 4),
        ],
        b'["2026-01-02","0005-01-02","2026-01-02T03:04:05","0999-01-02T03:04:05.000600+00:00",'
        b'"2026-01-02T00:00:00-05:30","01:02:03.000004"]',
    ),
    (
        [
            datetime.datetime(2026, 1, 2, tzinfo=_tz(hours=5, minutes=30, seconds=29)),
            datetime.datetime(2026, 1, 2, tzinfo=_tz(hours=5, minutes=30, seconds=30)),
            datetime.datetime(2026, 1, 2, tzinfo=_tz(hours=-1, seconds=-31)),
            datetime.datetime(2026, 1, 2, tzinfo=_tz(microseconds=-1)),
            datetime.datetime(2026, 1, 2, tzinfo=_tz(hours=23, minutes=59, seconds=59)),
            # Whole seconds of -23:59:59.999999 are 0 once microseconds are dropped.
            datetime.datetime(2026, 1, 2, tzinfo=_tz(hours=-23, minutes=-59, seconds=-59, microseconds=-999999)),
        ],
        b'["2026-01-02T00:00:00+05:30","2026-01-02T00:00:00+05:31","2026-01-02T00:00:00-01:01",'
        b'"2026-01-02T00:00:00-00:00","2026-01-02T00:00:00+23:60","2026-01-02T00:00:00+00:00"]',
    ),
]


def _nested(depth: int) -> list[object]:
    root: list[object] = []
    current = root
    for _ in range(depth - 1):
        child: list[object] = []
        current.append(child)
        current = child
    return root


def _nested_objects(depth: int) -> dict[str, object]:
    root: dict[str, object] = {}
    current = root
    for _ in range(depth - 1):
        child: dict[str, object] = {}
        current["k"] = child
        current = child
    return root


_REFUSED: list[object] = [
    b"bytes",
    bytearray(b"x"),
    {1},
    frozenset(),
    {1: "int key"},
    {_Str("k"): 1},
    {_Name.ALPHA: 1},
    {("a",): 1},
    "\ud800",
    {"\udfff": 1},
    2**64,
    -(2**63) - 1,
    _Float(1.5),
    _Tuple((1,)),
    _DateTime(2026, 1, 2),
    _Date(2026, 1, 2),
    datetime.time(1, 2, tzinfo=datetime.timezone.utc),
    datetime.timedelta(seconds=1),
    1j,
    object(),
    _nested(255),
    _nested_objects(255),
    [{"k": _nested(253)}],
]


@pytest.mark.parametrize(("value", "expected"), _GOLDEN)
def test_golden_vectors(value: object, expected: bytes) -> None:
    assert dumps(value) == expected


def _conformance_cases() -> list[dict[str, Any]]:
    for parent in Path(__file__).resolve().parents:
        fixture = parent / "conformance" / "bundle_config_hash" / "canonical_json_vectors.json"
        if fixture.exists():
            return json.loads(fixture.read_text(encoding="utf-8"))["cases"]
    msg = "canonical_json_vectors.json not found in any parent directory"
    raise FileNotFoundError(msg)


@pytest.mark.parametrize("case", _conformance_cases(), ids=lambda case: case["name"])
def test_shared_conformance_vectors(case: dict[str, Any]) -> None:
    """The gateway asserts the same text and digest in ``canonical_json.rs``."""
    encoded = dumps(case["items"])
    assert encoded == case["canonical"].encode()
    assert hashlib.sha256(encoded).hexdigest() == case["sha256"]


@pytest.mark.parametrize("value", _REFUSED, ids=lambda value: type(value).__name__)
def test_unsupported_values_raise_type_error(value: object) -> None:
    with pytest.raises(TypeError):
        dumps(value)


def test_nesting_up_to_the_depth_limit_is_accepted() -> None:
    assert dumps(_nested(254)).startswith(b"[[")
    assert dumps(_nested_objects(254)).startswith(b'{"k":{')
    assert dumps([{"k": _nested(252)}]).startswith(b'[{"k":[[')


def _meteorjson() -> Any:
    """meteorjson, which must be present wherever sie-server or sie-config is."""
    if importlib.util.find_spec("sie_server") is None and importlib.util.find_spec("sie_config") is None:
        return pytest.importorskip("meteorjson")
    import meteorjson

    return meteorjson


def _orjson_bytes(meteorjson: Any, value: object) -> bytes:
    return meteorjson.dumps(value, option=meteorjson.OPT_SORT_KEYS)


def _random_float(rng: random.Random) -> float:
    choice = rng.random()
    if choice < 0.5:
        return struct.unpack("<d", rng.getrandbits(64).to_bytes(8, "little"))[0]
    if choice < 0.8:
        return rng.choice((1.0, -1.0)) * 10 ** rng.uniform(-9.0, -2.0)
    return rng.choice((1.0, -1.0)) * 10 ** rng.uniform(13.0, 18.0)


def _random_str(rng: random.Random) -> str:
    alphabet = (
        (0x00, 0x20),
        (0x20, 0x7F),
        (0x7F, 0x800),
        (0x800, 0xD800),
        (0xE000, 0x10000),
        (0x10000, 0x110000),
    )
    out = []
    for _ in range(rng.randint(0, 12)):
        low, high = rng.choice(alphabet)
        out.append(chr(rng.randrange(low, high)))
    return "".join(out)


_TIMEZONES = (datetime.timezone.utc, _tz(hours=5, minutes=30), _tz(hours=-3, minutes=-30))
_FIRST_MOMENT = datetime.datetime(1, 1, 1)  # noqa: DTZ001 -- naive, a timezone is chosen per value
_DATETIME_SPAN = datetime.timedelta(days=(datetime.date.max - datetime.date.min).days + 1)


def _random_offset(rng: random.Random) -> datetime.timezone:
    return _tz(seconds=rng.randint(-86400, 86398), microseconds=rng.choice((1, rng.randrange(1, 10**6))))


def _random_datetime(rng: random.Random) -> datetime.datetime:
    moment = _FIRST_MOMENT + datetime.timedelta(
        microseconds=rng.randrange(_DATETIME_SPAN // datetime.timedelta(microseconds=1))
    )
    if rng.random() < 0.3:
        moment = moment.replace(microsecond=0)
    tzinfo = rng.choice((None, None, *_TIMEZONES, _random_offset(rng)))
    return moment.replace(tzinfo=tzinfo)


def _random_scalar(rng: random.Random) -> object:
    kind = rng.randrange(14)
    if kind == 0:
        return rng.choice((None, True, False))
    if kind == 1:
        return rng.randint(-(2**63), 2**64 - 1)
    if kind == 2:
        return rng.randint(-1000, 1000)
    if kind == 3:
        return _random_float(rng)
    if kind == 4:
        return _random_str(rng)
    if kind == 5:
        return _Str(_random_str(rng))
    if kind == 6:
        return _Int(rng.randint(-1000, 1000))
    if kind == 7:
        return rng.choice(list(_Color) + list(_Level) + list(_Name))
    if kind == 8:
        return _random_datetime(rng)
    if kind == 9:
        return _random_datetime(rng).date()
    if kind == 10:
        return _random_datetime(rng).time()
    if kind == 11:
        return float(rng.choice(("nan", "inf", "-inf")))
    if kind == 12:
        return rng.choice((1e16, 1.5e17, 1e-7, 1e-5, -0.0, 5e-324, 1.7976931348623157e308))
    return rng.choice((0, 0.0, "", "日本", "\u2028"))


def _random_value(rng: random.Random, depth: int) -> object:
    kind = rng.randrange(6 if depth < 4 else 2)
    if kind < 2:
        return _random_scalar(rng)
    items = [_random_value(rng, depth + 1) for _ in range(rng.randint(0, 5))]
    if kind == 2:
        return items
    if kind == 3:
        return tuple(items)
    if kind == 4:
        return _List(items)
    mapping = {_random_str(rng): value for value in items}
    return _Dict(mapping) if rng.random() < 0.3 else mapping


def test_matches_meteorjson_on_a_seeded_random_corpus() -> None:
    meteorjson = _meteorjson()
    rng = random.Random(6819)  # noqa: S311 -- reproducible test data

    for _ in range(300_000):
        value = _random_float(rng)
        assert dumps(value) == _orjson_bytes(meteorjson, value), repr(value)
    for _ in range(30_000):
        value = _random_value(rng, 0)
        assert dumps(value) == _orjson_bytes(meteorjson, value), repr(value)
    for value, _expected in _GOLDEN:
        assert dumps(value) == _orjson_bytes(meteorjson, value), repr(value)


def test_meteorjson_refuses_every_refused_value() -> None:
    meteorjson = _meteorjson()
    accepted = []
    for value in _REFUSED:
        try:
            meteorjson.dumps(value, option=meteorjson.OPT_SORT_KEYS)
        except TypeError:
            continue
        accepted.append(type(value).__name__)
    assert accepted == []


def test_meteorjson_accepts_the_depth_limit() -> None:
    meteorjson = _meteorjson()
    for value in (_nested(254), _nested_objects(254), [{"k": _nested(252)}]):
        assert dumps(value) == meteorjson.dumps(value, option=meteorjson.OPT_SORT_KEYS)
