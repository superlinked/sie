"""sie-config's stdlib JSON accepts and refuses exactly what meteorjson does.

Every parity test runs both parsers on the same document. meteorjson is a
dependency of sie-config while its bundle hash writer still uses it, so these
tests fail rather than skip without it.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import enum
import json
import logging
import math
import random
import time
import tracemalloc
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import meteorjson
import pytest
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from sie_config import config_api, json_codec
from sie_config.config_api import router as config_router
from sie_config.config_store import ConfigStore
from sie_config.model_registry import ModelRegistry

_DEPTH_LIMIT = 1024


def _outcome(parse: object, document: bytes | str) -> tuple[str, str]:
    try:
        value = parse(document)  # type: ignore[operator]
    except json.JSONDecodeError:
        return ("refused", "")
    return ("accepted", repr(value))


def _meteorjson_outcome(document: bytes | str) -> tuple[str, str]:
    try:
        value = meteorjson.loads(document)
    except meteorjson.JSONDecodeError:
        return ("refused", "")
    return ("accepted", repr(value))


def _assert_parity(document: bytes | str) -> None:
    assert _outcome(json_codec.loads, document) == _meteorjson_outcome(document), document[:80]


# Each case pins what meteorjson does today; the comment says which way.
_PARITY_CASES: list[bytes | str] = [
    # Integers: 64-bit signed and unsigned stay int, beyond that a float.
    b"9223372036854775807",
    b"9223372036854775808",
    b"18446744073709551615",
    b"18446744073709551616",
    b"-9223372036854775808",
    b"-9223372036854775809",
    b"99999999999999999999",
    b"100000000000000000000",
    b"-0",
    b"1" + b"0" * 308,
    # Refused: a number that overflows a double.
    b"1" + b"0" * 309,
    b"-1" + b"0" * 309,
    b"1" + b"0" * 5000,
    b"1e308",
    b"1e309",
    b"-1e400",
    b"1e-400",
    b"1E2",
    b"-0.0",
    # Refused: non-finite constants.
    b"NaN",
    b"Infinity",
    b"-Infinity",
    b"[1,NaN]",
    b'{"a":Infinity}',
    # Surrogates: an escaped pair is accepted, a lone or reversed one refused.
    b'"\\ud83d\\ude00"',
    b'"\\ud800"',
    b'"\\udc00"',
    b'"\\ud800\\ud800"',
    b'"\\ude00\\ud83d"',
    b'"\\ud83dx"',
    b'{"\\ud800":1}',
    b'["ok",["\\udfff"]]',
    b'"\\\\ud800"',
    "\ud800",
    '"\ud800"',
    '"caf\xe9"',
    # Byte order mark and invalid UTF-8: refused.
    b"\xef\xbb\xbf{}",
    "\ufeff{}",
    b'"\xc3"',
    b"\xff",
    b'"\xed\xa0\x80"',
    # Refused: UTF-16 and UTF-32, which json.loads detects and decodes.
    "[1]".encode("utf-16"),
    "[1]".encode("utf-16-le"),
    "[1]".encode("utf-32"),
    # Control characters: refused raw inside a string, DEL accepted.
    b'"a\x01b"',
    b'"a\x1fb"',
    b'"a\x7fb"',
    b'"\\u0001"',
    # Grammar.
    b" \t\n\r1 \t\n\r",
    b"1\x0c",
    b"\x00",
    b"",
    b" ",
    b"01",
    b"1.",
    b".5",
    b"+1",
    b"-",
    b"1e",
    b'"\\x"',
    b'"\\u12"',
    b"[1 2]",
    b"[1,]",
    b'{"a":1,}',
    b'{"a" 1}',
    b"{1:2}",
    b"{'a':1}",
    b"tru",
    b"true false",
    b'{"a":1,"a":2}',
    # Duplicate members: an unpaired surrogate escape is refused even in the
    # member that the last duplicate replaces, valid duplicates are accepted.
    b'{"a":"\\ud800","a":"x"}',
    b'{"\\udc00":1,"a":2}',
    b'{"a":["\\ud800"],"a":1}',
    b'{"a":{"b":"\\udfff","b":1}}',
    b'[{"a":"\\ud800","a":1}]',
    b'{"a":"\\ud83d\\ude00","a":"x"}',
    b'{"a":"\\u00e9","a":"x"}',
    b'"\\/"',
    b'"\xe2\x80\xa8"',
]


@pytest.mark.parametrize("document", _PARITY_CASES)
def test_accepts_and_refuses_what_meteorjson_does(document: bytes | str) -> None:
    _assert_parity(document)


@pytest.mark.parametrize("container", ["array", "object", "mixed"])
def test_depth_limit_matches_meteorjson(container: str) -> None:
    def nested(depth: int) -> bytes:
        if container == "array":
            return b"[" * depth + b"]" * depth
        if container == "object":
            return b'{"a":' * (depth - 1) + b"{}" + b"}" * (depth - 1)
        pairs = depth // 2
        return b'[{"a":' * pairs + (b"[]" if depth % 2 else b"1") + b"}]" * pairs

    for depth in (_DEPTH_LIMIT - 1, _DEPTH_LIMIT, _DEPTH_LIMIT + 1):
        _assert_parity(nested(depth))
    assert json_codec.loads(nested(_DEPTH_LIMIT)) is not None
    with pytest.raises(json.JSONDecodeError):
        json_codec.loads(nested(_DEPTH_LIMIT + 1))


def test_brackets_inside_strings_do_not_count_toward_depth() -> None:
    document = b'["' + b"[{" * 2000 + b'\\"[",' + b"[" * 3 + b"]" * 3 + b"]"
    _assert_parity(document)
    assert json_codec.loads(document)[0].startswith("[{")


@pytest.mark.parametrize("opening", [b"[", b'{"a":', b'[{"a":'])
def test_a_hundred_thousand_deep_document_is_refused_before_parsing(
    monkeypatch: pytest.MonkeyPatch, opening: bytes
) -> None:
    document = opening * 100_000
    _assert_parity(document)

    class _NeverCalled:
        def decode(self, _text: str) -> object:
            raise AssertionError("the depth pre-scan must refuse this before the parser runs")

    monkeypatch.setattr(json_codec, "_DECODER", _NeverCalled())
    with pytest.raises(json.JSONDecodeError, match="depth limit exceeded"):
        json_codec.loads(document)


def _escaped_quote_body(size: int) -> bytes:
    """An unterminated string of escaped quotes, then one bracket past the depth limit."""
    return b'"' + b'\\"' * ((size - 1 - 1025) // 2) + b"[" * 1025


def _fastest_refusal_seconds(document: bytes) -> float:
    timings = []
    for _ in range(3):
        started = time.perf_counter()
        with pytest.raises(json.JSONDecodeError):
            json_codec.loads(document)
        timings.append(time.perf_counter() - started)
    return min(timings)


def test_depth_pre_scan_is_linear_on_an_unterminated_string_of_escaped_quotes() -> None:
    # A backtracking string pattern is quadratic here: 4x the bytes took about
    # 10x the time at 16 KB, and minutes at 1 MiB. Linear is 4x.
    small, large = _escaped_quote_body(256 << 10), _escaped_quote_body(1 << 20)
    assert len(large) <= 1 << 20
    _assert_parity(large)
    ratio = _fastest_refusal_seconds(large) / _fastest_refusal_seconds(small)
    assert ratio < 8, ratio


def test_recursion_error_from_the_parser_becomes_a_decode_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Exploding:
        def decode(self, _text: str) -> object:
            raise RecursionError

    monkeypatch.setattr(json_codec, "_DECODER", _Exploding())
    with pytest.raises(json.JSONDecodeError, match="recursion limit reached while parsing"):
        json_codec.loads(b"[1]")


def test_accepts_bytes_like_and_str_input() -> None:
    for document in (b'{"a":[1]}', bytearray(b'{"a":[1]}'), memoryview(b'{"a":[1]}'), '{"a":[1]}'):
        assert json_codec.loads(document) == {"a": [1]}


# Fragments that push a valid document toward each refusal and boundary.
_FRAGMENTS = [
    "NaN",
    "Infinity",
    "-",
    "1e400",
    "18446744073709551616",
    "\\ud800",
    "\\udc00",
    "\\ud83d\\ude00",
    "\\u00e9",
    "\\",
    '"',
    ",",
    "]",
    "}",
    "[",
    "{",
    ":",
    "\x01",
    "\x7f",
    "\ufeff",
    "\u2028",
    "0",
    "01",
    ".",
    "e",
    " ",
]


def _random_document(rng: random.Random, depth: int = 0) -> object:
    kind = rng.randrange(8 if depth < 4 else 5)
    if kind == 0:
        return rng.choice((None, True, False))
    if kind == 1:
        return rng.choice((rng.randint(-(2**70), 2**70), rng.randint(-1000, 1000)))
    if kind == 2:
        return rng.choice((rng.uniform(-1e6, 1e6), 10 ** rng.uniform(-320, 308), -0.0))
    if kind in (3, 4):
        return "".join(chr(rng.choice((rng.randrange(0x20, 0x7F), rng.randrange(0xA0, 0xD800)))) for _ in range(5))
    if kind == 5:
        return [_random_document(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return {str(rng.random())[:5]: _random_document(rng, depth + 1) for _ in range(rng.randint(0, 4))}


def test_parity_with_meteorjson_on_seeded_mutated_documents() -> None:
    rng = random.Random(6819)  # noqa: S311 -- reproducible test data
    refused = accepted = 0
    for _ in range(20_000):
        text = json.dumps(_random_document(rng), ensure_ascii=rng.random() < 0.5)
        for _ in range(rng.randint(0, 3)):
            position = rng.randint(0, len(text))
            action = rng.randrange(3)
            if action == 0:
                text = text[:position] + rng.choice(_FRAGMENTS) + text[position:]
            elif action == 1:
                text = text[:position] + text[position + 1 :]
            else:
                text = text[:position] + rng.choice(_FRAGMENTS) + text[position + 1 :]
        document = text.encode("utf-8", "surrogatepass") if rng.random() < 0.9 else text
        outcome = _meteorjson_outcome(document)
        assert _outcome(json_codec.loads, document) == outcome, document
        if outcome[0] == "refused":
            refused += 1
        else:
            accepted += 1
    assert refused > 5_000
    assert accepted > 5_000


class _Kind(enum.Enum):
    A = "a"


@dataclasses.dataclass
class _Point:
    x: int
    label: str


def test_dumps_writes_the_same_values_as_meteorjson() -> None:
    value = {
        "text": 'caf\xe9 \u65e5\u672c \U0001f389 \u2028 \x01 "quoted" \\',
        "ints": [0, -1, 2**63 - 1, 2**64 - 1],
        "floats": [0.1, -0.0, 1e-7, 1e16, 2.5e-5],
        "nested": {"b": [1, {"c": None}], "a": True},
        "enum": _Kind.A,
        "date": datetime.date(2026, 1, 2),
        "datetime": datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.UTC),
        "uuid": uuid.UUID(int=1),
        "dataclass": _Point(1, "p"),
    }
    encoded = json_codec.dumps(value)
    assert json.loads(encoded) == json.loads(meteorjson.dumps(value))
    assert "caf\xe9".encode() in encoded
    assert json_codec.dumps({"b": 1, "a": {"d": 2, "c": 3}}, sort_keys=True) == b'{"a":{"c":3,"d":2},"b":1}'


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, {"a": [1, math.nan]}])
def test_dumps_refuses_non_finite_floats(value: object) -> None:
    with pytest.raises(ValueError, match="Out of range float values"):
        json_codec.dumps(value)


def test_dumps_uses_the_default_only_for_unknown_types() -> None:
    assert json_codec.dumps({"a": object.__new__(_Opaque)}, default=str) == b'{"a":"opaque"}'
    with pytest.raises(TypeError):
        json_codec.dumps(_Opaque())


class _Opaque:
    def __str__(self) -> str:
        return "opaque"


@pytest.mark.parametrize("value", [{1: "a", "1": "b"}, {(1,): 1}, [{"ok": {2.5: 1}}], {_Kind.A: 1}])
def test_dumps_refuses_keys_that_are_not_str(value: object) -> None:
    with pytest.raises(TypeError, match="Dict key must be str"):
        json_codec.dumps(value)
    with pytest.raises(TypeError):
        meteorjson.dumps(value)


def test_dumps_refuses_non_str_keys_inside_converted_values() -> None:
    @dataclasses.dataclass
    class _Holder:
        mapping: dict

    with pytest.raises(TypeError, match="Dict key must be str"):
        json_codec.dumps(_Holder({1: "a"}))


def test_first_non_finite_names_the_path() -> None:
    config = {"profiles": {"default": {"adapter_options": {"runtime": {"scales": [1.0, math.inf]}}}}}
    assert json_codec.first_non_finite(config) == "profiles.default.adapter_options.runtime.scales[1]"
    assert json_codec.first_non_finite(math.nan) == "<root>"
    assert json_codec.first_non_finite({"a": [1.0, {"b": "nan"}], "c": 1e308}) is None


_ADAPTER = "sie_server.adapters.bert_flash:BertFlashAdapter"


def _model_yaml(sie_id: str, runtime_value: str) -> str:
    return (
        f"sie_id: {sie_id}\n"
        "profiles:\n"
        "  default:\n"
        f"    adapter_path: {_ADAPTER}\n"
        "    max_batch_tokens: 8192\n"
        "    adapter_options:\n"
        "      runtime:\n"
        f"        temperature: {runtime_value}\n"
    )


@pytest.fixture(autouse=True)
def _no_auth_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Requests here carry no token, so an auth token or production env in the environment would answer 401 or 403."""
    for name in ("SIE_ADMIN_TOKEN", "SIE_CONFIG_READ_TOKEN", "SIE_AUTH_TOKEN", "SIE_ENV", "SIE_DEPLOYMENT_ENV"):
        monkeypatch.delenv(name, raising=False)


def _client(tmp_path: Path, filesystem_models: dict[str, str] | None = None) -> TestClient:
    bundles_dir = tmp_path / "bundles"
    models_dir = tmp_path / "models"
    bundles_dir.mkdir()
    models_dir.mkdir()
    (bundles_dir / "default.yaml").write_text(
        yaml.dump({"name": "default", "priority": 10, "adapters": ["sie_server.adapters.bert_flash"]})
    )
    for name, text in (filesystem_models or {}).items():
        (models_dir / f"{name}.yaml").write_text(text)
    app = FastAPI()
    app.include_router(config_router)
    app.state.model_registry = ModelRegistry(bundles_dir, models_dir)
    app.state.nats_publisher = None
    app.state.config_store = ConfigStore(str(tmp_path / "store"))
    return TestClient(app)


@pytest.mark.parametrize(
    "body",
    [
        # Deeper than the limit and within the 16 KiB resolve cap.
        b"[" * 10_000,
        b'{"model":' * 1_500,
        b'{"model":NaN}',
        b'{"model":"\\ud800"}',
        b'\xef\xbb\xbf{"model":"x"}',
        b'{"model":1e400}',
        b'{"model":"\xff"}',
    ],
    ids=["deep_array", "deep_object", "nan", "lone_surrogate", "bom", "overflow", "invalid_utf8"],
)
def test_resolve_answers_400_for_a_refused_body(tmp_path: Path, body: bytes) -> None:
    response = _client(tmp_path).post("/v1/configs/resolve", content=body)

    assert response.status_code == 400
    assert response.json()["detail"]["error"] == "parse_error"


def test_resolve_parses_the_depth_limit_and_refuses_one_more(tmp_path: Path) -> None:
    client = _client(tmp_path, {"org__model": _model_yaml("org/model", "0.5")})

    def body(depth: int) -> bytes:
        # The outer object is one level, the padding array the rest.
        return b'{"model":"org/model","pad":' + b"[" * (depth - 1) + b"]" * (depth - 1) + b"}"

    accepted = client.post("/v1/configs/resolve", content=body(_DEPTH_LIMIT))
    refused = client.post("/v1/configs/resolve", content=body(_DEPTH_LIMIT + 1))

    assert accepted.status_code == 200
    assert accepted.json()["model"] == "org/model"
    assert refused.status_code == 400
    assert refused.json()["detail"]["error"] == "parse_error"


def test_resolve_refuses_a_surrogate_in_a_replaced_duplicate_member(tmp_path: Path) -> None:
    client = _client(tmp_path, {"org__model": _model_yaml("org/model", "0.5")})

    response = client.post("/v1/configs/resolve", content=b'{"model":"\\ud800","model":"org/model"}')

    assert response.status_code == 400
    assert response.json()["detail"]["error"] == "parse_error"


def test_resolve_refuses_a_body_over_the_limit_with_413(tmp_path: Path) -> None:
    body = b'{"model":"' + b"a" * (1 << 20) + b'"}'

    response = _client(tmp_path).post("/v1/configs/resolve", content=body)

    assert response.status_code == 413
    assert response.json()["detail"]["error"] == "payload_too_large"


@pytest.mark.parametrize("value", [".nan", ".inf", "-.inf", ".NaN"])
@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_refuses_a_non_finite_yaml_value_with_422_naming_the_field(
    tmp_path: Path, method: str, value: str
) -> None:
    client = _client(tmp_path)
    body = _model_yaml("org/model", value)
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 422
    details = response.json()["detail"]["details"]
    assert details[0]["field"] == "profiles.default.adapter_options.runtime.temperature"
    assert client.get("/v1/configs/models/org/model").status_code == 404


def test_put_replaces_a_stored_config_that_holds_nan(tmp_path: Path) -> None:
    client = _client(tmp_path, {"org__model": _model_yaml("org/model", ".nan")})

    response = client.put("/v1/configs/models/org/model", content=_model_yaml("org/model", "0.5"))

    assert response.status_code == 200
    assert response.json()["replaced"] is True


def test_export_writes_null_for_a_filesystem_config_that_holds_nan(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    counted: list[None] = []
    monkeypatch.setattr(config_api.sie_metrics, "record_export_non_finite", lambda: counted.append(None))
    bad = _model_yaml("org/bad", ".nan").replace("temperature: .nan", "temperature: .nan\n        scale: -.inf")
    client = _client(tmp_path, {"org__bad": bad, "org__good": _model_yaml("org/good", "0.5")})

    with caplog.at_level(logging.WARNING, logger="sie_config.config_api"):
        response = client.get("/v1/configs/export")

    assert response.status_code == 200
    models = {model["model_id"]: model for model in response.json()["models"]}
    assert set(models) == {"org/bad", "org/good"}
    runtime = models["org/bad"]["model_config"]["profiles"]["default"]["adapter_options"]["runtime"]
    assert runtime == {"temperature": None, "scale": None}
    assert b'"temperature":null' in response.content
    warnings = [record for record in caplog.records if "org/bad" in record.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert len(counted) == 1


def test_export_writes_null_for_a_stored_config_that_holds_nan(tmp_path: Path) -> None:
    client = _client(tmp_path, {"org__model": _model_yaml("org/model", "0.5")})
    store = ConfigStore(str(tmp_path / "store"))
    store.write_model("org/model", _model_yaml("org/model", ".inf"))
    client.app.state.model_registry.restore_model_config(store.load_all_models()["org/model"].config)

    response = client.get("/v1/configs/export")

    assert response.status_code == 200
    (model,) = response.json()["models"]
    assert model["model_config"]["profiles"]["default"]["adapter_options"]["runtime"]["temperature"] is None
    assert "temperature: .inf" in model["raw_yaml"]


@pytest.mark.parametrize(
    ("key", "path"),
    [("1", "profiles.default.adapter_options.runtime.1"), ("true", "profiles.default.adapter_options.runtime.True")],
)
@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_refuses_a_non_string_yaml_key_with_422_naming_the_path(
    tmp_path: Path, method: str, key: str, path: str
) -> None:
    client = _client(tmp_path)
    body = _model_yaml("org/model", "0.5").replace("temperature: 0.5", f"{key}: 0.5")
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 422
    assert response.json()["detail"]["details"][0]["field"] == path


def test_first_non_str_key_names_the_path() -> None:
    assert json_codec.first_non_str_key({"a": [{"b": {2: "x"}}]}) == "a[0].b.2"
    assert json_codec.first_non_str_key({None: 1}) == "None"
    assert json_codec.first_non_str_key({"a": {"b": 1}}) is None


def test_non_finite_as_null_copies_with_none() -> None:
    value = {"a": [1.0, math.nan, (math.inf,)], "b": "nan"}
    assert json_codec.non_finite_as_null(value) == {"a": [1.0, None, [None]], "b": "nan"}
    assert math.isnan(value["a"][1])


def _chunks(total: int, size: int = 64 << 10) -> Iterator[bytes]:
    sent = 0
    while sent < total:
        chunk = b"a" * min(size, total - sent)
        sent += len(chunk)
        yield chunk


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1/configs/resolve"),
        ("POST", "/v1/configs/models"),
        ("PUT", "/v1/configs/models/org/model"),
        ("PUT", "/v1/configs/aliases/my-alias"),
    ],
)
def test_a_chunked_body_over_the_limit_gets_413(tmp_path: Path, method: str, path: str) -> None:
    response = _client(tmp_path).request(method, path, content=_chunks((1 << 20) + 1))

    assert response.status_code == 413
    assert response.json()["detail"]["error"] == "payload_too_large"


def _request(chunks: list[bytes], headers: list[tuple[bytes, bytes]]) -> tuple[Request, list[int]]:
    """A request whose body arrives in ``chunks``, counting each receive."""
    received: list[int] = []

    async def receive() -> dict[str, object]:
        index = len(received)
        received.append(index)
        if index < len(chunks):
            return {"type": "http.request", "body": chunks[index], "more_body": index + 1 < len(chunks)}
        return {"type": "http.disconnect"}

    scope = {"type": "http", "method": "POST", "path": "/", "headers": headers, "query_string": b""}
    return Request(scope, receive), received


def test_capped_read_refuses_a_declared_length_over_the_limit_before_reading() -> None:
    request, received = _request([b"x" * 10], [(b"content-length", b"2000000")])

    with pytest.raises(HTTPException) as refused:
        asyncio.run(config_api._read_capped_body(request, 1 << 20, "too large"))

    assert refused.value.status_code == 413
    assert received == []


def test_capped_read_stops_when_a_body_outgrows_a_false_content_length() -> None:
    chunks = [b"x" * (256 << 10)] * 8
    request, received = _request(chunks, [(b"content-length", b"10")])

    with pytest.raises(HTTPException) as refused:
        asyncio.run(config_api._read_capped_body(request, 1 << 20, "too large"))

    assert refused.value.status_code == 413
    assert len(received) == 5


@pytest.mark.parametrize("declared", [b"0" * 5000 + b"2000000", b"9" * 5000])
def test_capped_read_refuses_a_declared_length_longer_than_int_parses(declared: bytes) -> None:
    request, received = _request([b"x" * 10], [(b"content-length", declared)])

    with pytest.raises(HTTPException) as refused:
        asyncio.run(config_api._read_capped_body(request, 1 << 20, "too large"))

    assert refused.value.status_code == 413
    assert received == []


def test_capped_read_reads_a_zero_padded_declared_length_within_the_limit() -> None:
    request, _received = _request([b'{"model":"x"}'], [(b"content-length", b"0" * 5000 + b"13")])

    assert asyncio.run(config_api._read_capped_body(request, 1 << 20, "too large")) == b'{"model":"x"}'


def test_capped_read_returns_a_body_within_the_limit() -> None:
    request, _received = _request([b'{"model":', b'"x"}'], [])

    assert asyncio.run(config_api._read_capped_body(request, 1 << 20, "too large")) == b'{"model":"x"}'


_LONG_KEYS = [f"{depth:04d}" + "k" * 996 for depth in range(20)]


def _long_path_above_a_wide_list(width: int, last: object = 0.0) -> dict[str, Any]:
    value: Any = [0.0] * (width - 1) + [last]
    for key in reversed(_LONG_KEYS):
        value = {key: value}
    return value


@pytest.mark.parametrize("walker", ["first_non_finite", "first_non_str_key", "first_unsupported_value"])
def test_path_walkers_do_not_copy_the_path_into_every_node(walker: str) -> None:
    # 20 keys of 1000 characters above 2000 elements: a walker that copies the
    # 20 KB path into each pending element holds about 40 MB at once.
    config = _long_path_above_a_wide_list(2000)
    # Measure from a reset peak, and leave a session started outside the test
    # (PYTHONTRACEMALLOC) running with its history.
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _peak = tracemalloc.get_traced_memory()
        assert getattr(json_codec, walker)(config) is None
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert peak - before < 2 << 20


def test_path_walkers_render_the_path_of_a_hit_below_a_long_path() -> None:
    expected = ".".join(_LONG_KEYS) + "[1999]"

    assert json_codec.first_non_finite(_long_path_above_a_wide_list(2000, math.inf)) == expected
    assert json_codec.first_unsupported_value(_long_path_above_a_wide_list(2000, b"x")) == expected
    assert json_codec.first_non_str_key(_long_path_above_a_wide_list(2000, {3: 1})) == expected + ".3"


def test_first_unsupported_value_names_the_path() -> None:
    assert json_codec.first_unsupported_value({"a": [1, {"b": {1, 2}}]}) == "a[1].b"
    assert json_codec.first_unsupported_value({"a": "\ud800"}) == "a"
    assert json_codec.first_unsupported_value({"a": {"\udc00": 1}}) == "a.\\udc00"
    assert json_codec.first_unsupported_value(datetime.time(12, 30)) == "<root>"
    assert (
        json_codec.first_unsupported_value(
            {"a": [datetime.date(2024, 1, 1), datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)]}
        )
        is None
    )
    assert json_codec.first_unsupported_value({"a": [1, 2.5, True, None, "x", {"b": []}]}) is None


@pytest.mark.parametrize(
    "runtime_line",
    [
        "temperature: !!binary aGk=",
        "temperature: !!set {a: null}",
        'temperature: "\\uD800"',
        '"\\uDC00": 1',
    ],
    ids=["binary", "set", "lone_surrogate", "lone_surrogate_key"],
)
@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_refuses_a_yaml_value_json_cannot_carry_and_export_still_works(
    tmp_path: Path, method: str, runtime_line: str
) -> None:
    client = _client(tmp_path, {"org__good": _model_yaml("org/good", "0.5")})
    body = _model_yaml("org/model", "0.5").replace("temperature: 0.5", runtime_line)
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 422
    assert response.json()["detail"]["error"] == "validation_error"
    assert response.json()["detail"]["details"][0]["field"].startswith("profiles.default.adapter_options.runtime")
    assert client.get("/v1/configs/models/org/model").status_code == 404
    assert client.get("/v1/configs/export").status_code == 200


@pytest.mark.parametrize(
    ("value", "exported"),
    [("2024-01-01", "2024-01-01"), ("2024-01-01 12:30:00", "2024-01-01T12:30:00")],
    ids=["date", "datetime"],
)
@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_accepts_a_yaml_date_and_export_writes_it_in_iso_8601(
    tmp_path: Path, method: str, value: str, exported: str
) -> None:
    client = _client(tmp_path)
    body = _model_yaml("org/model", "0.5").replace(
        "        temperature: 0.5", f"        temperature: 0.5\n        released: {value}"
    )
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code in {200, 201}, response.text
    models = {model["model_id"]: model for model in client.get("/v1/configs/export").json()["models"]}
    runtime = models["org/model"]["model_config"]["profiles"]["default"]["adapter_options"]["runtime"]
    assert runtime["released"] == exported


@pytest.mark.parametrize(
    ("text", "path"),
    [
        ("loop: &a {x: *a}", "loop.x"),
        ("loop: &a [1, *a]", "loop[1]"),
        ("p: &p {q: &q {r: *p}}", "p.q.r"),
        ("d: &d {t: 1}\na: *d\nb: [*d, *d]", None),
    ],
    ids=["self_mapping", "self_list", "mutual", "shared_not_cyclic"],
)
def test_first_cycle_names_where_a_container_holds_itself(text: str, path: str | None) -> None:
    assert json_codec.first_cycle(yaml.safe_load(text)) == path


def test_first_node_count_past_counts_each_mapping_list_scalar_and_key() -> None:
    # The root, key a, the list, two scalars, key b, the empty mapping: 7 nodes.
    config = {"a": [1, "x"], "b": {}}

    assert json_codec.first_node_count_past(config, 7) is None
    assert json_codec.first_node_count_past(config, 6) == "<root>"


def test_first_node_count_past_counts_a_shared_container_at_each_use() -> None:
    shared = [0] * 1_000
    config = {"runtime": {"a": shared, "b": [shared] * 300}}

    assert json_codec.first_node_count_past(config, 250_000) == "runtime.b"
    assert json_codec.first_node_count_past(config, 302_306) is None


def test_first_node_count_past_answers_at_once_for_an_alias_chain() -> None:
    level: list[Any] = [0] * 10
    for _ in range(200):
        level = [level] * 10
    started = time.monotonic()

    # Level k holds (10 ** (k + 2) - 1) / 9 nodes, so level 5, 195 lists below x, is the first past the cap.
    assert json_codec.first_node_count_past({"x": level}, 250_000) == "x" + "[0]" * 195
    assert time.monotonic() - started < 1


def test_first_expansion_past_counts_every_alias_in_full() -> None:
    leaf = ["ab"]  # 1 for the list, 1 + 2 for the string
    value = {"k": [leaf, leaf, leaf]}  # 1, plus 1 + 1 for the key, plus 1 + 3 * 4

    assert json_codec.first_expansion_past(value, 16) is None
    assert json_codec.first_expansion_past(value, 15) == "<root>"
    assert json_codec.first_expansion_past(value, 12) == "k"
    assert json_codec.first_expansion_past(value, 3) == "k[0]"

    cyclic: list[object] = []
    cyclic.append(cyclic)
    assert json_codec.first_cycle(cyclic) == "[0]"
    assert json_codec.first_expansion_past(cyclic, 10**6) == "[0]"


def test_first_expansion_past_sizes_each_shared_container_once() -> None:
    # 200 levels of ten aliases of the level below expand to about 10**200
    # nodes. Sizing each list once by id answers at once.
    level: list[object] = [0] * 10
    for _ in range(200):
        level = [level] * 10

    assert json_codec.first_expansion_past(level, 10**250) is None
    # The top level is about 1.1 * 10**201 and the one below it about 1.1 * 10**200.
    assert json_codec.first_expansion_past(level, 10**201) == "<root>"
    # The deepest level past 10**150 is the 149th above the zeros, 51 below the top.
    assert json_codec.first_expansion_past(level, 10**150) == "[0]" * 51
    assert json_codec.first_cycle(level) is None


def _alias_bomb_lines(bomb_size: int, levels: int | None = None) -> str:
    """Runtime lines with anchors ``l0``.. (each ten aliases of the one before) and a ``bomb`` list.

    ``l0`` holds ten empty strings, so level ``k`` is 1 + 10 * level ``k-1`` in size:
    11, 111, 1111 and so on. The ``bomb`` list holds aliases of the largest
    levels that fit, then empty strings, so its expanded size is exactly ``bomb_size``.
    """
    sizes = [11]
    while (levels is None and sizes[-1] * 10 + 1 <= bomb_size) or (levels is not None and len(sizes) < levels):
        sizes.append(sizes[-1] * 10 + 1)
    lines = ["        l0: &l0 [" + ", ".join(["''"] * 10) + "]"]
    lines += [f"        l{k}: &l{k} [" + ", ".join([f"*l{k - 1}"] * 10) + "]" for k in range(1, len(sizes))]
    if levels is None:
        items: list[str] = []
        remaining = bomb_size - 1
        for k in reversed(range(len(sizes))):
            count, remaining = divmod(remaining, sizes[k])
            items += [f"*l{k}"] * count
        items += ["''"] * remaining
        lines.append("        bomb: [" + ", ".join(items) + "]")
    return "\n".join(lines)


@pytest.mark.parametrize(
    ("runtime_lines", "field"),
    [
        (
            _alias_bomb_lines(config_api._MAX_EXPANDED_CONFIG_SIZE + 1),
            "profiles.default.adapter_options.runtime.bomb",
        ),
        # At the cap the bomb fits, and its parent, which also holds the anchors, does not.
        (_alias_bomb_lines(config_api._MAX_EXPANDED_CONFIG_SIZE), "profiles.default.adapter_options.runtime"),
        # Level 6 is 11,111,111, the first level past the cap.
        (_alias_bomb_lines(0, levels=30), "profiles.default.adapter_options.runtime.l6"),
    ],
    ids=["just_over_the_cap", "at_the_cap", "thirty_levels"],
)
@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_refuses_an_alias_bomb_and_stores_nothing(
    tmp_path: Path, method: str, runtime_lines: str, field: str
) -> None:
    client = _client(tmp_path)
    body = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime_lines)
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 422, response.text
    assert response.json()["detail"]["details"][0]["field"] == field
    assert "once its aliases are written out" in response.json()["detail"]["details"][0]["message"]
    store = client.app.state.config_store
    assert store.list_models() == []
    assert store.read_epoch() == 0
    assert client.get("/v1/configs/export").status_code == 200


@pytest.mark.parametrize(
    ("runtime_lines", "message"),
    [
        # 110 uses of a 20,000-character string: about 2.2 million in size, in 112 nodes.
        (
            "        s: &s " + "x" * 20_000 + "\n        big: [" + ", ".join(["*s"] * 109) + "]",
            "is larger than 4194304 once its aliases are written out",
        ),
        # 131 uses of a list of 1,000 empty strings: about 131,000 nodes, and as much in size.
        (
            "        a: &a [" + ", ".join(["''"] * 1_000) + "]\n        b: [" + ", ".join(["*a"] * 130) + "]",
            "holds more than 249000 YAML nodes once its aliases are written out",
        ),
    ],
    ids=["size", "nodes"],
)
@pytest.mark.parametrize("store", [True, False], ids=["config_store", "no_config_store"])
def test_an_append_is_refused_when_the_merged_model_passes_a_cap(
    tmp_path: Path, store: bool, runtime_lines: str, message: str
) -> None:
    """Each profile fits the caps, so each POST alone is accepted, but the model they make together does not."""
    client = _client(tmp_path)
    if not store:
        client.app.state.config_store = None
    profile = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime_lines)

    first = client.post("/v1/configs/models", content=profile)
    second = client.post("/v1/configs/models", content=profile.replace("  default:", "  second:"))

    assert first.status_code == 201, first.text
    assert second.status_code == 422, second.text
    detail = second.json()["detail"]["details"][0]
    assert detail["field"] == "profiles"
    assert message in detail["message"]
    assert client.app.state.model_registry.get_full_config("org/model")["profiles"].keys() == {"default"}
    if store:
        assert yaml.safe_load(client.get("/v1/configs/models/org/model").text)["profiles"].keys() == {"default"}
        assert client.app.state.config_store.read_epoch() == 1


@pytest.mark.parametrize(
    ("runtime_line", "field"),
    [
        ("loop: &a {x: *a}", "loop.x"),
        ("loop: &a [1, *a]", "loop[1]"),
        ("p: &p {q: &q {r: *p}}", "p.q.r"),
    ],
    ids=["self_mapping", "self_list", "mutual"],
)
@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_refuses_a_cyclic_config_and_stores_nothing(
    tmp_path: Path, method: str, runtime_line: str, field: str
) -> None:
    """A cyclic config was stored, the epoch bumped, and the write then answered 500.

    Every later export, and every PUT of that model, answered 500 too. Now
    nothing is stored and the epoch does not move.
    """
    client = _client(tmp_path)
    body = _model_yaml("org/model", "0.5").replace("temperature: 0.5", runtime_line)
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]["details"][0]
    assert detail["field"] == f"profiles.default.adapter_options.runtime.{field}"
    assert "holds a mapping or list that contains it" in detail["message"]
    assert client.get("/v1/configs/models/org/model").status_code == 404
    store = client.app.state.config_store
    assert store.list_models() == []
    assert store.read_epoch() == 0
    assert client.get("/v1/configs/export").status_code == 200
    replaced = client.put("/v1/configs/models/org/model", content=_model_yaml("org/model", "0.5"))
    assert replaced.status_code in {200, 201}, replaced.text


@pytest.mark.parametrize(
    ("value", "path"),
    [
        (2**64 - 1, None),
        (2**64, "<root>"),
        (-(2**63), None),
        (-(2**63) - 1, "<root>"),
        (True, None),
        (10**5000, "<root>"),
    ],
    ids=["max_u64", "u64_plus_one", "min_i64", "i64_minus_one", "bool", "past_the_str_digit_limit"],
)
def test_first_unsupported_value_refuses_integers_outside_what_meteorjson_wrote(value: int, path: str | None) -> None:
    assert json_codec.first_unsupported_value(value) == path


def test_first_expansion_past_counts_the_digits_of_each_integer() -> None:
    # 2**64 - 1 writes 20 digits: one for the node, one for a sign, 20 digits.
    value = [2**64 - 1] * 10

    assert json_codec.first_expansion_past(value, 221) is None
    assert json_codec.first_expansion_past(value, 220) == "<root>"


_RUNTIME_N = "profiles.default.adapter_options.runtime.n"


@pytest.mark.parametrize(
    ("runtime_lines", "field", "message"),
    [
        ("        n: 18446744073709551616", _RUNTIME_N, "is not a value JSON can carry"),
        ("        n: -9223372036854775809", _RUNTIME_N, "is not a value JSON can carry"),
        ("        n: 0x10000000000000000", _RUNTIME_N, "is not a value JSON can carry"),
        (
            "        n: &n 18446744073709551616\n        m: [" + ",".join(["*n"] * 1_000) + "]",
            _RUNTIME_N,
            "is not a value JSON can carry",
        ),
        # The review's body, with 1,000 aliases instead of 340,000.
        (
            "        n: &n " + "1" * 4_300 + "\n        m: [" + ",".join(["*n"] * 1_000) + "]",
            None,
            "An integer of more than 64 digits is out of range (line 8, column 12)",
        ),
        ("        n: 0x" + "f" * 4_000, None, "An integer of more than 64 digits is out of range"),
        ("        n: " + "1" * 4_301, None, "An integer of more than 64 digits is out of range"),
        ("        n: 1" + ":1" * 100, None, "An integer of more than 64 base-60 parts is out of range"),
        ("        n: 1" + ":1" * 100_000, None, "An integer of more than 64 base-60 parts is out of range"),
        ('        n: !!int "1:' + "9" * 65 + '"', None, "An integer of more than 64 digits is out of range"),
        (
            '        n: !!int "1:' + "\uff10" * 10 + "9" * 65 + '"',
            None,
            "An integer of more than 64 digits is out of range",
        ),
    ],
    ids=[
        "u64_plus_one",
        "i64_minus_one",
        "hex_u64_plus_one",
        "aliased_out_of_range",
        "aliased_4300_digits",
        "hex_past_the_str_digit_limit",
        "decimal_past_the_int_digit_limit",
        "base_60",
        "base_60_of_100000_parts",
        "base_60_part_of_65_digits",
        "base_60_part_of_65_digits_after_fullwidth_zeros",
    ],
)
@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_refuses_an_integer_outside_what_meteorjson_wrote(
    tmp_path: Path, method: str, runtime_lines: str, field: str | None, message: str
) -> None:
    client = _client(tmp_path)
    body = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime_lines)
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]["details"][0]
    assert detail.get("field") == field
    assert message in detail["message"]
    assert client.app.state.config_store.list_models() == []
    assert client.get("/v1/configs/export").status_code == 200


@pytest.mark.parametrize("node", ["!!int [1]", "!!int {a: 1}"], ids=["sequence", "mapping"])
@pytest.mark.parametrize("method", ["POST", "PUT", "PUT alias"])
def test_write_answers_400_for_a_sequence_or_mapping_tagged_int(tmp_path: Path, method: str, node: str) -> None:
    client = _client(tmp_path)
    if method == "PUT alias":
        response = client.put("/v1/configs/aliases/short", content=f"target: {node}")
    else:
        body = _model_yaml("org/model", "0.5").replace("temperature: 0.5", f"n: {node}")
        if method == "POST":
            response = client.post("/v1/configs/models", content=body)
        else:
            response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 400, response.text
    assert response.json()["detail"]["error"] == "parse_error"


_EVENT_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _yaml_nodes(text: str) -> int:
    """The YAML nodes a parser reads from ``text``: each mapping, list and scalar, keys included."""
    events = yaml.parse(text, Loader=_EVENT_LOADER)
    return sum(isinstance(event, yaml.ScalarEvent | yaml.CollectionStartEvent) for event in events)


def _assert_written_without_aliases(text: str) -> None:
    for event in yaml.parse(text, Loader=_EVENT_LOADER):
        assert not isinstance(event, yaml.AliasEvent)
        assert getattr(event, "anchor", None) is None


_MANY_ZEROS = "        x: [" + ", ".join(["0"] * 300_000) + "]"
_ALIASED_LIST = "        a: &a [" + ", ".join(["0"] * 1_000) + "]\n        b: [" + ", ".join(["*a"] * 300) + "]"
_MERGED_MAPPING = (
    "        m: &m {"
    + ", ".join(f"k{i}: 0" for i in range(1_000))
    + "}\n"
    + "".join(f"        n{i}: {{<<: *m}}\n" for i in range(300))
).rstrip("\n")


@pytest.mark.parametrize(
    ("runtime_lines", "field"),
    [
        (_MANY_ZEROS, "profiles.default.adapter_options.runtime.x"),
        (_ALIASED_LIST, "profiles.default.adapter_options.runtime.b"),
        (_MERGED_MAPPING, "profiles.default.adapter_options.runtime"),
    ],
    ids=["list", "aliases", "merges"],
)
@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_refuses_a_config_of_more_yaml_nodes_than_the_gateway_reads(
    tmp_path: Path, method: str, runtime_lines: str, field: str
) -> None:
    """serde_saphyr refuses YAML of more than 250,000 nodes, so such a config failed the gateway's export parse."""
    client = _client(tmp_path)
    body = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime_lines)
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]["details"][0]
    assert detail["field"] == field
    assert "holds more than 249000 YAML nodes once its aliases are written out" in detail["message"]
    assert client.app.state.config_store.list_models() == []


def test_write_accepts_a_config_of_exactly_the_node_cap(tmp_path: Path) -> None:
    client = _client(tmp_path)
    base = _yaml_nodes(_model_yaml("org/model", "[]"))

    def body(items: int) -> str:
        return _model_yaml("org/model", "[" + ", ".join(["0"] * items) + "]")

    refused = client.post("/v1/configs/models", content=body(249_000 - base + 1))
    accepted = client.post("/v1/configs/models", content=body(249_000 - base))

    assert refused.status_code == 422, refused.text
    assert accepted.status_code == 201, accepted.text
    stored = client.app.state.config_store.read_model("org/model")
    assert _yaml_nodes(stored) == 249_000
    [exported] = client.get("/v1/configs/export").json()["models"]
    assert _yaml_nodes(exported["raw_yaml"]) == 249_000


@pytest.mark.parametrize("store", [True, False], ids=["config_store", "no_config_store"])
def test_put_counts_the_sie_id_it_adds_toward_the_node_cap(tmp_path: Path, store: bool) -> None:
    """A PUT body without sie_id gains sie_id: <id>, two nodes, before it is stored and published."""
    client = _client(tmp_path)
    if not store:
        client.app.state.config_store = None

    def body(items: int) -> str:
        return _model_yaml("org/model", "[" + ", ".join(["0"] * items) + "]").removeprefix("sie_id: org/model\n")

    base = _yaml_nodes(body(0))
    refused = client.put("/v1/configs/models/org/model", content=body(249_000 - base))
    accepted = client.put("/v1/configs/models/org/model", content=body(249_000 - base - 2))

    assert refused.status_code == 422, refused.text
    detail = refused.json()["detail"]["details"][0]
    assert detail["field"] == "<root>"
    assert "holds more than 249000 YAML nodes once its aliases are written out" in detail["message"]
    assert accepted.status_code in (200, 201), accepted.text
    [exported] = client.get("/v1/configs/export").json()["models"]
    assert _yaml_nodes(exported["raw_yaml"]) == 249_000
    if store:
        assert _yaml_nodes(client.app.state.config_store.read_model("org/model")) == 249_000


def test_the_stored_config_dumper_writes_only_what_safe_dump_writes() -> None:
    """yaml.Dumper wrote !!python/tuple and !!python/object tags, which no reader of the stored YAML accepts."""
    assert config_api._dump_stored_config({"x": (1, 2)}) == "x:\n- 1\n- 2\n"
    with pytest.raises(yaml.representer.RepresenterError):
        config_api._dump_stored_config({"x": object()})


_ONE_ANCHOR_150_ALIASES = "        a: &a [1]\n        b: [" + ", ".join(["*a"] * 150) + "]"
_60000_ALIASES = "        a: &a [1]\n        b: [" + ", ".join(["*a"] * 60_000) + "]"
_MERGES_SHARING_A_LIST = "        m: &m {k: [1]}\n" + "".join(f"        n{i}: {{<<: *m}}\n" for i in range(150)).rstrip(
    "\n"
)


@pytest.mark.parametrize(
    "runtime_lines",
    [_ONE_ANCHOR_150_ALIASES, _60000_ALIASES, _MERGES_SHARING_A_LIST],
    ids=["one_anchor_150_aliases", "60000_aliases", "merges_sharing_a_list"],
)
@pytest.mark.parametrize(
    ("method", "store"),
    [("POST", True), ("PUT", True), ("POST", False)],
    ids=["post", "put", "post_without_config_store"],
)
def test_a_value_shared_through_aliases_is_written_in_full_at_each_use(
    tmp_path: Path, method: str, store: bool, runtime_lines: str
) -> None:
    """PyYAML wrote a shared value as an anchor and an alias per use.

    serde_saphyr refuses 100 or more aliases of one anchor and more than 50,000 in all.
    """
    client = _client(tmp_path)
    if not store:
        client.app.state.config_store = None
    body = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime_lines)
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code in (200, 201), response.text
    written = [client.get("/v1/configs/export").json()["models"][0]["raw_yaml"]]
    if store:
        written.append(client.app.state.config_store.read_model("org/model"))
    for text in written:
        _assert_written_without_aliases(text)
        assert yaml.safe_load(text) == yaml.safe_load(body)


def test_a_long_key_is_written_in_explicit_form() -> None:
    """PyYAML escapes a character it does not print as up to ten characters.

    serde_saphyr reads a simple key of at most 1,024 characters.
    """
    for key, explicit in [("\U0010ffff" * 100, False), ("\U0010ffff" * 101, True), ("a" * 121, True)]:
        text = config_api._dump_stored_config({key: 1})

        assert text.startswith("? ") is explicit
        assert yaml.safe_load(text) == {key: 1}
        if not explicit:
            assert len(text.splitlines()[0]) <= 1_024


@pytest.mark.parametrize(
    ("node", "column"),
    [
        ('!!int ""', 12),
        ("!!int 0x", 12),
        ("!!int 1e3", 12),
        ('!!float ""', 12),
        ("!!float abc", 12),
        ("!!bool maybe", 12),
        ("!!timestamp x", 12),
        ("!!timestamp 2020-13-01", 12),
        ("[1, !!float abc]", 16),
        # Whitespace before the zeros passes the digit guard; int() then refuses more than 4,300 digits.
        pytest.param('!!int " ' + "0" * 5_000 + '1"', 12, id="space_and_5000_zeros"),
        # A base-60 part's leading zeros pass the digit guard; int() then refuses more than 4,300 digits.
        pytest.param('!!int "1:' + "0" * 5_000 + '1"', 12, id="base_60_part_of_5000_zeros"),
    ],
)
@pytest.mark.parametrize("method", ["POST", "PUT", "PUT alias"])
def test_write_answers_400_for_a_tagged_scalar_its_tag_cannot_convert(
    tmp_path: Path, method: str, node: str, column: int
) -> None:
    """PyYAML's int, float, bool and timestamp constructors raise on text their tag cannot read.

    They raise IndexError, ValueError, KeyError or AttributeError, which answered 500.
    """
    client = _client(tmp_path)
    if method == "PUT alias":
        response = client.put("/v1/configs/aliases/short", content=f"target: {node}")
        where = f"line 1, column {column - 3}"
    else:
        body = _model_yaml("org/model", "0.5").replace("temperature: 0.5", f"n: {node}")
        if method == "POST":
            response = client.post("/v1/configs/models", content=body)
        else:
            response = client.put("/v1/configs/models/org/model", content=body)
        where = f"line 8, column {column}"

    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert detail["error"] == "parse_error"
    assert "cannot be read as" in detail["message"]
    assert where in detail["message"]
    assert client.app.state.config_store.list_models() == []


@pytest.mark.parametrize("text", ['x: !!int "++1"', 'x: !!binary "!"', "x: !!null x", "x: !!float 1_e3"])
def test_the_request_loader_reads_a_loosely_tagged_scalar_as_safe_load_does(text: str) -> None:
    assert config_api._load_request_yaml(text) == yaml.safe_load(text)


@pytest.mark.parametrize(
    "value",
    [
        "18446744073709551615",
        "-9223372036854775808",
        "0xffffffffffffffff",
        "1_000",
        # Leading zeros: YAML reads these as octal, hex and binary 1, -255 and -1.
        "0" * 67 + "1",
        "-0x" + "0" * 100 + "ff",
        "-0b" + "0" * 5_000 + "1",
        # Whitespace before the zeros: YAML reads these as decimal 1.
        '!!int " ' + "0" * 64 + '1"',
        '!!int "+ ' + "0" * 64 + '1"',
        # Base 60 converts each part alone, so padded parts load: 1 * 60 + 1.
        '!!int "1:' + "0" * 64 + '1"',
        '!!int "1:' + ":".join(["0" * 64 + "1"] * 10) + '"',
        # int() reads a sign before a part's zeros: 1 * 60 + 1 and 1 * 60 - 1.
        '!!int "1:+' + "0" * 64 + '1"',
        '!!int "1:-' + "0" * 64 + '1"',
        # int() reads any Unicode decimal digit, so fullwidth and Arabic-Indic
        # zeros pad as ASCII ones do: 1, 1 * 60 + 1 and 1 * 60 + 1.
        '!!int "' + "\uff10" * 64 + '1"',
        '!!int "1:' + "\uff10" * 64 + '1"',
        '!!int "1:' + "\u0660" * 64 + '1"',
    ],
)
@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_accepts_an_integer_in_range_and_export_writes_it(tmp_path: Path, method: str, value: str) -> None:
    client = _client(tmp_path)
    body = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", f"        n: {value}")
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code in {200, 201}, response.text
    models = {model["model_id"]: model for model in client.get("/v1/configs/export").json()["models"]}
    runtime = models["org/model"]["model_config"]["profiles"]["default"]["adapter_options"]["runtime"]
    assert type(runtime["n"]) is int
    assert runtime["n"] == yaml.safe_load(f"n: {value}")["n"]


def _merge_chain_lines(levels: int, indent: str) -> str:
    """Anchors ``l0``.. where each mapping merges ten aliases of the one before.

    PyYAML copies the merged keys into each mapping, so level ``k`` holds
    2 * 10**k keys while it loads, though it builds a mapping of two keys.
    """
    lines = [f"{indent}l0: &l0 {{a: 1, b: 2}}"]
    lines += [f"{indent}l{k}: &l{k} {{<<: [" + ", ".join([f"*l{k - 1}"] * 10) + "]}" for k in range(1, levels + 1)]
    return "\n".join(lines)


@pytest.mark.parametrize("levels", [7, 12])
@pytest.mark.parametrize("method", ["POST", "PUT", "PUT alias"])
def test_write_refuses_a_merge_chain_before_it_grows(tmp_path: Path, method: str, levels: int) -> None:
    """Level 7 copies 20 million keys and level 12 two trillion, unless refused."""
    client = _client(tmp_path)
    if method == "PUT alias":
        body = "target: org/model\n" + _merge_chain_lines(levels, "")
        response = client.put("/v1/configs/aliases/short", content=body)
    else:
        body = _model_yaml("org/model", "0.5").replace(
            "        temperature: 0.5", _merge_chain_lines(levels, "        ")
        )
        if method == "POST":
            response = client.post("/v1/configs/models", content=body)
        else:
            response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 422, response.text
    assert (
        "'<<' merges make mappings hold more than 4194304 keys while loading"
        in response.json()["detail"]["details"][0]["message"]
    )
    store = client.app.state.config_store
    assert store.list_models() == []
    assert store.read_aliases() == {}
    assert store.read_epoch() == 0


def _nested(levels: int, inner: object = 0) -> object:
    for _ in range(levels):
        inner = [inner]
    return inner


def test_first_deeper_than_counts_an_alias_at_the_depth_where_it_is_used() -> None:
    assert json_codec.first_deeper_than(_nested(64), 64) is None
    assert json_codec.first_deeper_than(_nested(65), 64) == "[0]" * 64

    # The anchor is met first at depth 2 and fits there. Used 30 levels lower, it does not.
    anchor = _nested(40)
    value = {"shallow": anchor, "deep": _nested(30, anchor)}
    assert json_codec.first_deeper_than(value, 64) == "deep" + "[0]" * 30

    cyclic: list[object] = []
    cyclic.append(cyclic)
    assert json_codec.first_deeper_than(cyclic, 64) == "[0]"


def _nested_yaml(levels: int) -> str:
    return "[" * levels + "]" * levels


# The runtime mapping is at depth 5, so a list nested 59 levels in it reaches depth 64.
@pytest.mark.parametrize(
    ("runtime_lines", "field"),
    [
        (f"        x: {_nested_yaml(60)}", "profiles.default.adapter_options.runtime.x" + "[0]" * 59),
        (f"        x: {_nested_yaml(300)}", "profiles.default.adapter_options.runtime.x" + "[0]" * 59),
        # The anchor reaches depth 35 where it is defined, and depth 75 where it is used.
        (
            f"        a: &a {_nested_yaml(30)}\n        x: " + "[" * 40 + "*a" + "]" * 40,
            "profiles.default.adapter_options.runtime.x" + "[0]" * 40,
        ),
    ],
    ids=["one_past_the_cap", "three_hundred_levels", "anchor_used_deeper"],
)
@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_refuses_a_config_nested_past_the_cap_and_stores_nothing(
    tmp_path: Path, method: str, runtime_lines: str, field: str
) -> None:
    """At 300 levels the config was stored, the epoch moved, and the write then answered 500.

    The bundle config hash writer refuses past 255 levels, so every later
    export answered 500 too.
    """
    client = _client(tmp_path)
    body = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime_lines)
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]["details"][0]
    assert detail["field"] == field
    assert "nests deeper than 64 levels" in detail["message"]
    store = client.app.state.config_store
    assert store.list_models() == []
    assert store.read_epoch() == 0
    assert client.get("/v1/configs/export").status_code == 200


@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_accepts_a_config_nested_to_the_cap(tmp_path: Path, method: str) -> None:
    client = _client(tmp_path)
    body = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", f"        x: {_nested_yaml(59)}")
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code in {200, 201}, response.text
    models = {model["model_id"]: model for model in client.get("/v1/configs/export").json()["models"]}
    runtime = models["org/model"]["model_config"]["profiles"]["default"]["adapter_options"]["runtime"]
    assert runtime["x"] == yaml.safe_load(_nested_yaml(59))


@pytest.mark.parametrize("method", ["POST", "PUT", "PUT alias"])
def test_write_answers_400_for_yaml_nested_too_deeply_to_load(tmp_path: Path, method: str) -> None:
    client = _client(tmp_path)
    if method == "PUT alias":
        response = client.put("/v1/configs/aliases/short", content=f"target: {_nested_yaml(1_000)}")
    else:
        body = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", f"        x: {_nested_yaml(1_000)}")
        if method == "POST":
            response = client.post("/v1/configs/models", content=body)
        else:
            response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == {"error": "parse_error", "message": "Invalid YAML: nested too deeply to load"}


def test_an_append_to_a_filesystem_model_counts_the_profiles_the_registry_keeps(tmp_path: Path) -> None:
    """With a store, the stored YAML of a filesystem model holds only the appended profiles, and the registry
    also keeps the filesystem ones, so the model the registry takes is checked before anything is written.
    """
    # 180 uses of a 20,000-character string: about 3.6 million in size.
    runtime = "        s: &s " + "x" * 20_000 + "\n        big: [" + ", ".join(["*s"] * 179) + "]"
    filesystem = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime)
    client = _client(tmp_path, {"org__model": filesystem})
    second = _model_yaml("org/model", "x" * 700_000).replace("  default:", "  second:")

    response = client.post("/v1/configs/models", content=second)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]["details"][0]
    assert detail["field"] == "profiles"
    assert "is larger than 4194304 once its aliases are written out" in detail["message"]
    assert client.app.state.config_store.list_models() == []
    assert client.app.state.config_store.read_epoch() == 0
    assert client.app.state.model_registry.get_full_config("org/model")["profiles"].keys() == {"default"}


def test_the_registry_checks_the_appended_model_again_as_it_takes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check before the write and the registry's merge read the registry at two moments.

    The registry checks the model again under its own lock, whatever changed it in between.
    """
    client = _client(tmp_path)
    client.app.state.config_store = None
    registry = client.app.state.model_registry
    runtime = "        s: &s " + "x" * 20_000 + "\n        big: [" + ", ".join(["*s"] * 179) + "]"
    first = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime)
    second = _model_yaml("org/model", "x" * 700_000).replace("  default:", "  second:")
    assert client.post("/v1/configs/models", content=first).status_code == 201
    monkeypatch.setattr(registry, "appended_full_config", lambda config, created_profiles: None)

    response = client.post("/v1/configs/models", content=second)

    assert response.status_code == 422, response.text
    assert response.json()["detail"]["details"][0]["field"] == "profiles"
    assert registry.get_full_config("org/model")["profiles"].keys() == {"default"}


def test_an_unchanged_replay_to_a_model_already_past_the_cap_is_accepted(tmp_path: Path) -> None:
    """A filesystem model may pass the expansion cap; a replay that changes nothing is skipped as before."""
    runtime = "        s: &s " + "x" * 20_000 + "\n        big: [" + ", ".join(["*s"] * 249) + "]"
    big = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime)
    small = _model_yaml("org/model", "0.5").replace("  default:", "  small:").removeprefix("sie_id: org/model\n")
    client = _client(tmp_path, {"org__model": big + small.removeprefix("profiles:\n")})
    client.app.state.config_store = None
    replay = "sie_id: org/model\n" + small
    growth = replay.replace("  small:", "  third:")

    replayed = client.post("/v1/configs/models", content=replay)
    grown = client.post("/v1/configs/models", content=growth)
    with_metadata = client.post("/v1/configs/models", content="hf_id: org/model\n" + replay)

    assert replayed.status_code == 200, replayed.text
    assert replayed.json()["existing_profiles_skipped"] == ["small"]
    for refused in (grown, with_metadata):
        assert refused.status_code == 422, refused.text
        assert "once its aliases are written out" in refused.json()["detail"]["details"][0]["message"]
    full = client.app.state.model_registry.get_full_config("org/model")
    assert full["profiles"].keys() == {"default", "small"}
    assert "hf_id" not in full


@pytest.mark.parametrize("new_profile", [True, False], ids=["new_profile", "repeated_profile"])
@pytest.mark.parametrize("store", [True, False], ids=["config_store", "no_config_store"])
def test_an_append_is_refused_when_the_metadata_it_adds_takes_the_model_past_the_cap(
    tmp_path: Path, store: bool, new_profile: bool
) -> None:
    """The registry adds an appended top-level field the model lacks, such as hf_id, so the check includes it.

    That holds when the append repeats the model's profile, adds no profile, and adds only the field.
    """
    client = _client(tmp_path)
    if not store:
        client.app.state.config_store = None
    # 180 uses of a 20,000-character string: about 3.6 million in size.
    runtime = "        s: &s " + "x" * 20_000 + "\n        big: [" + ", ".join(["*s"] * 179) + "]"
    first = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime)
    if new_profile:
        second = _model_yaml("org/model", "0.5").replace("  default:", "  second:")
        second = second.replace("profiles:", "hf_id: " + "h" * 700_000 + "\nprofiles:")
    else:
        # Each body is about 4 million in size, within the cap; the model
        # holding both fields is about 4.4 million.
        second = first.replace("profiles:", "hf_id: " + "h" * 400_000 + "\nprofiles:")
        first = first.replace("profiles:", "description: " + "d" * 400_000 + "\nprofiles:")

    assert client.post("/v1/configs/models", content=first).status_code == 201
    response = client.post("/v1/configs/models", content=second)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]["details"][0]
    assert detail["field"] == "<root>"
    assert "is larger than 4194304 once its aliases are written out" in detail["message"]
    assert "hf_id" not in client.app.state.model_registry.get_full_config("org/model")


def test_intake_stops_at_the_first_check_that_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A later check walks the config again, and an aliased string once per use, after the refusal is known."""
    later = []
    for name in ("first_non_finite", "first_non_str_key", "first_unsupported_value"):
        monkeypatch.setattr(json_codec, name, lambda value, name=name: later.append(name))
    client = _client(tmp_path)
    runtime = "        s: &s " + "x" * 400_000 + "\n        big: [" + ", ".join(["*s"] * 100_000) + "]"
    body = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime)

    response = client.post("/v1/configs/models", content=body)

    assert response.status_code == 422, response.text
    assert response.json()["detail"]["details"][0]["field"] == "profiles.default.adapter_options.runtime.big"
    assert later == []


@pytest.mark.parametrize(
    "text",
    [
        "outer: &a {<<: [&b {<<: *a}, {k: 1}]}\ninner: *b",
        "b: &b {k: 1}\nx: &a {<<: *a, <<: *b}",
        "b: &b {k: 1}\nx: &a {<<: *b, <<: *a}",
        "x: &a {<<: &b {<<: *a}}\ny: *b",
        "a: &a {k: 1, j: 1}\nb: &b {k: 2}\nc: {<<: [*b, *a], j: 3}",
        "a: &a {k: 1}\nb: &b {<<: *a, j: 2}\nc: {<<: *b, i: 3}\nd: *b",
    ],
    ids=[
        "merge_source_merging_its_merger",
        "self_merge_before_another",
        "self_merge_after_another",
        "mutual",
        "list_precedence",
        "chain",
    ],
)
def test_the_request_loader_merges_as_safe_load_does(text: str) -> None:
    assert config_api._load_request_yaml(text) == yaml.safe_load(text)


def test_the_request_loader_counts_a_mapping_merging_itself_many_times() -> None:
    # 2,100 keys merged 2,100 times: 4.41 million copies, for a two-key mapping on each side.
    keys = ", ".join(f"k{i}: 1" for i in range(2_100))
    text = f"a: &a {{{keys}, <<: [" + ", ".join(["*a"] * 2_100) + "]}"

    with pytest.raises(HTTPException) as refusal:
        config_api._load_request_yaml(text)

    assert refusal.value.status_code == 422
    assert "'<<' merges make mappings hold more than 4194304 keys" in str(refusal.value.detail)


@pytest.mark.parametrize(
    "merge",
    ["&a {<<: *a}", "&a {<<: &b {<<: *a}}", "&a {k: 1, <<: *a}", "&a {<<: [*a, *a], k: 1}"],
    ids=["self", "mutual", "self_with_a_key", "self_twice"],
)
@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_loads_a_self_merge_as_pyyaml_does(tmp_path: Path, method: str, merge: str) -> None:
    client = _client(tmp_path)
    body = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", f"        x: {merge}")
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code in {200, 201}, response.text
    models = {model["model_id"]: model for model in client.get("/v1/configs/export").json()["models"]}
    runtime = models["org/model"]["model_config"]["profiles"]["default"]["adapter_options"]["runtime"]
    assert runtime["x"] == yaml.safe_load(f"x: {merge}")["x"]


@pytest.mark.parametrize(
    "body",
    ["<<: &a {target: org/model, <<: *a}", "<<: &a {<<: &b {target: org/model, <<: *a}}"],
    ids=["self", "mutual"],
)
def test_alias_put_loads_a_self_merge_as_pyyaml_does(tmp_path: Path, body: str) -> None:
    assert yaml.safe_load(body) == {"target": "org/model"}
    client = _client(tmp_path, {"org__model": _model_yaml("org/model", "0.5")})

    response = client.put("/v1/configs/aliases/short", content=body)

    assert response.status_code == 200, response.text
    assert client.app.state.config_store.read_aliases() == {"short": "org/model"}


@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_accepts_an_anchor_reused_through_aliases(tmp_path: Path, method: str) -> None:
    client = _client(tmp_path)
    runtime_lines = (
        "        defaults: &d {temperature: 0.5, top_p: 0.9}\n"
        "        a: *d\n"
        "        b: [*d, *d]\n"
        "        c: {<<: *d, top_p: 0.8}"
    )
    body = _model_yaml("org/model", "0.5").replace("        temperature: 0.5", runtime_lines)
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code in {200, 201}, response.text
    models = {model["model_id"]: model for model in client.get("/v1/configs/export").json()["models"]}
    runtime = models["org/model"]["model_config"]["profiles"]["default"]["adapter_options"]["runtime"]
    defaults = {"temperature": 0.5, "top_p": 0.9}
    assert runtime["a"] == defaults
    assert runtime["b"] == [defaults, defaults]
    assert runtime["c"] == {"temperature": 0.5, "top_p": 0.8}


@pytest.mark.parametrize(
    "fields",
    [
        "priority: .nan\nadapters: [sie_server.adapters.bert_flash]",
        "priority: .inf\nadapters: [sie_server.adapters.bert_flash]",
        "priority: -.inf\nadapters: [sie_server.adapters.bert_flash]",
        "priority: high\nadapters: [sie_server.adapters.bert_flash]",
        "priority: null\nadapters: [sie_server.adapters.bert_flash]",
        "name: .nan\npriority: 5\nadapters: [sie_server.adapters.bert_flash]",
        "name: 5\nadapters: [sie_server.adapters.bert_flash]",
        "adapters: [.nan]",
        "adapters: [.inf, sie_server.adapters.bert_flash]",
        "adapters: [[.nan]]",
        "adapters: .nan",
        "engine: candle\nadapters: [.nan]",
    ],
    ids=[
        "nan_priority",
        "inf_priority",
        "negative_inf_priority",
        "string_priority",
        "null_priority",
        "nan_name",
        "integer_name",
        "nan_adapter",
        "inf_adapter",
        "nested_nan_adapter",
        "nan_adapters",
        "candle_nan_adapter",
    ],
)
def test_a_bundle_the_bundle_hashes_cannot_write_is_skipped(tmp_path: Path, fields: str) -> None:
    """The bundles hash sorts names and adapters and refuses NaN and infinities.

    A bundle it could not write loaded, and /v1/configs/epoch then answered 500.
    """
    client = _client(tmp_path)
    (tmp_path / "bundles" / "bad.yaml").write_text(f"{fields}\n")
    registry = client.app.state.model_registry

    registry.reload()

    assert registry.list_bundles() == ["default"]
    response = client.get("/v1/configs/epoch")
    assert response.status_code == 200, response.text
    assert response.json()["bundles_hash"]
    assert client.get("/v1/configs/bundles").status_code == 200


@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_write_refuses_invalid_utf8_with_400(tmp_path: Path, method: str) -> None:
    client = _client(tmp_path)
    body = _model_yaml("org/model", "0.5").encode() + b"# \xff\n"
    if method == "POST":
        response = client.post("/v1/configs/models", content=body)
    else:
        response = client.put("/v1/configs/models/org/model", content=body)

    assert response.status_code == 400
    assert response.json()["detail"]["error"] == "parse_error"


def test_resolve_caps_its_body_at_16_kib(tmp_path: Path) -> None:
    client = _client(tmp_path)

    def body(size: int) -> bytes:
        return b'{"model":"' + b"a" * (size - len(b'{"model":""}')) + b'"}'

    within = client.post("/v1/configs/resolve", content=body(16 << 10))
    over = client.post("/v1/configs/resolve", content=body((16 << 10) + 1))

    assert within.status_code == 404
    assert over.status_code == 413
    assert over.json()["detail"]["error"] == "payload_too_large"


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (b"[]", "parse_error"),
        (b"1", "parse_error"),
        (b"null", "parse_error"),
        (b'"org/model"', "parse_error"),
        (b'{"model":1}', "invalid_model_spec"),
        (b'{"model":["org/model"]}', "invalid_model_spec"),
        (b'{"model":"org/model","bundle":1}', "invalid_model_spec"),
    ],
)
def test_resolve_answers_400_for_a_body_of_the_wrong_shape(tmp_path: Path, body: bytes, error: str) -> None:
    client = _client(tmp_path, {"org__model": _model_yaml("org/model", "0.5")})

    response = client.post("/v1/configs/resolve", content=body)

    assert response.status_code == 400
    assert response.json()["detail"]["error"] == error
