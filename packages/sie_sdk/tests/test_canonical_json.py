"""The canonical JSON encoder reproduces orjson ``OPT_SORT_KEYS`` bytes.

The golden vectors run everywhere. The corpus test compares against meteorjson,
the maintained orjson fork, where it is installed.
"""

from __future__ import annotations

import datetime
import enum
import hashlib
import random
import struct
from collections import OrderedDict

import pytest
from sie_sdk.canonical_json import dumps


class _Color(enum.Enum):
    RED = "red"
    TWO = 2


class _Level(enum.IntEnum):
    HIGH = 3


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
    # Enums by value, dates and times in ISO 8601.
    ([_Color.RED, _Color.TWO, _Level.HIGH], b'["red",2,3]'),
    (
        [
            datetime.date(2026, 1, 2),
            datetime.datetime(2026, 1, 2, 3, 4, 5),  # noqa: DTZ001 -- naive datetimes are part of the contract
            datetime.datetime(2026, 1, 2, 3, 4, 5, 600, tzinfo=datetime.timezone.utc),
            datetime.datetime(2026, 1, 2, tzinfo=datetime.timezone(datetime.timedelta(hours=-5, minutes=-30))),
            datetime.time(1, 2, 3, 4),
        ],
        b'["2026-01-02","2026-01-02T03:04:05","2026-01-02T03:04:05.000600+00:00",'
        b'"2026-01-02T00:00:00-05:30","01:02:03.000004"]',
    ),
]

# SHA-256 of the bundle configuration hash input shape, as the worker, the
# config service and the gateway hash it.
_HASH_ITEMS = [
    {
        "sie_id": "org/model",
        "revision": "r1",
        "profiles": [
            {
                "name": "default",
                "config": {
                    "adapter_path": "sie_server.adapters.flash:Adapter",
                    "max_batch_tokens": 16384,
                    "compute_precision": "float16",
                    "adapter_options": {"runtime": {"temperature": 1e-06, "scale": 2.5e-05, "label": "naïve"}},
                },
            }
        ],
    }
]
_HASH_ITEMS_SHA256 = "eb0dea354076c4fd38dab1f2fbbd5031c12f7e836499f3f23ec572b7e39255b7"


@pytest.mark.parametrize(("value", "expected"), _GOLDEN)
def test_golden_vectors(value: object, expected: bytes) -> None:
    assert dumps(value) == expected


def test_golden_bundle_configuration_hash() -> None:
    assert hashlib.sha256(dumps(_HASH_ITEMS)).hexdigest() == _HASH_ITEMS_SHA256


class _FloatSubclass(float):
    pass


def _nested(depth: int) -> list[object]:
    root: list[object] = []
    current = root
    for _ in range(depth - 1):
        child: list[object] = []
        current.append(child)
        current = child
    return root


@pytest.mark.parametrize(
    "value",
    [
        b"bytes",
        {1},
        {1: "int key"},
        "\ud800",
        2**64,
        -(2**63) - 1,
        _FloatSubclass(1.5),
        datetime.timedelta(seconds=1),
        _nested(255),
    ],
)
def test_unsupported_values_raise_type_error(value: object) -> None:
    with pytest.raises(TypeError):
        dumps(value)


def test_nesting_up_to_the_depth_limit_is_accepted() -> None:
    assert dumps(_nested(254)).startswith(b"[[")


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


def _random_value(rng: random.Random, depth: int) -> object:
    kind = rng.randrange(8 if depth < 4 else 6)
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
        offset = rng.choice((None, datetime.timezone.utc, datetime.timezone(datetime.timedelta(hours=5, minutes=30))))
        return datetime.datetime(2000, 1, 1, tzinfo=offset) + datetime.timedelta(microseconds=rng.randrange(10**15))
    if kind == 6:
        return [_random_value(rng, depth + 1) for _ in range(rng.randint(0, 5))]
    return {_random_str(rng): _random_value(rng, depth + 1) for _ in range(rng.randint(0, 5))}


def test_matches_meteorjson_on_a_seeded_random_corpus() -> None:
    meteorjson = pytest.importorskip("meteorjson")
    rng = random.Random(6819)  # noqa: S311 -- reproducible test data

    for _ in range(300_000):
        value = _random_float(rng)
        assert dumps(value) == meteorjson.dumps(value, option=meteorjson.OPT_SORT_KEYS), repr(value)
    for _ in range(20_000):
        value = _random_value(rng, 0)
        assert dumps(value) == meteorjson.dumps(value, option=meteorjson.OPT_SORT_KEYS), repr(value)
    for value, _expected in _GOLDEN:
        assert dumps(value) == meteorjson.dumps(value, option=meteorjson.OPT_SORT_KEYS), repr(value)
