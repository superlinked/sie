"""Retry classification, timeouts and partial batches through the real clients.

Both clients talk to a local HTTP server that replays scripted responses, so
every decision below runs through the production transport, classification and
retry code. The response table is shared with the TypeScript SDK through
``packages/wire-fixtures/retry_classification.json``.
"""

from __future__ import annotations

import ast
import asyncio
import functools
import gc
import json
import math
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import aiohttp
import httpx
import msgpack
import numpy as np
import pytest
from sie_sdk import (
    IncompleteBatchError,
    InputTooLongError,
    LoraLoadingError,
    ModelLoadFailedError,
    ModelLoadingError,
    ProvisioningError,
    RateLimitError,
    ResourceExhaustedError,
    ServerError,
    SIEAsyncClient,
    SIEClient,
    SIEConnectionError,
    SIEError,
)
from sie_sdk.client import _shared as shared_module
from sie_sdk.client import async_ as async_module
from sie_sdk.client import sync as sync_module
from sie_sdk.client._shared import (
    DEFAULT_CONNECT_TIMEOUT_S,
    DEFAULT_LEASE_RENEWAL_INTERVAL_S,
    DEFAULT_PROVISION_TIMEOUT_S,
    DEFAULT_READ_TIMEOUT_S,
    LORA_LOADING_MAX_RETRIES,
    MODAL_CONTINUATION_MAX_HOPS,
    get_retry_after,
    resolve_timeouts,
)

_FIXTURE: dict[str, Any] = json.loads(
    (Path(__file__).parents[3] / "wire-fixtures" / "retry_classification.json").read_text()
)
_RESPONSE_CASES: list[dict[str, Any]] = _FIXTURE["responses"]
_RETRY_AFTER_CASES: list[dict[str, Any]] = _FIXTURE["retry_after"]
_OPERATIONS = ("encode", "generate", "chat_completions")
_INFERENCE_OPERATIONS = ("encode", "score", "extract", "generate", "chat_completions", "responses", "stream_generate")
# The calls that may be resent after the server has seen them.
_IDEMPOTENT_OPERATIONS = ("encode", "score", "extract")
# The calls whose servers answer a cold LoRA with 503 LORA_LOADING.
_LORA_OPERATIONS = ("encode", "score", "extract")
_MSGPACK_HEADERS = {"Content-Type": "application/msgpack"}
_JSON_HEADERS = {"Content-Type": "application/json"}


@dataclass
class _Reply:
    status: int
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)
    delay_s: float = 0.0
    # (seconds, callback): send the body one byte at a time, waiting this long
    # and calling the callback before each byte.
    trickle: tuple[float, Callable[[], None]] | None = None


class _StubServer:
    """Threaded HTTP server that replays scripted replies and records request paths and credentials."""

    def __init__(self) -> None:
        self.replies: list[_Reply] = []
        self.paths: list[str] = []
        self.authorizations: list[str | None] = []
        self.methods: list[str] = []
        # Called with each request's method before it is answered.
        self.on_request: Callable[[str], None] | None = None
        self._lock = threading.Lock()
        self._release = threading.Event()
        stub = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:
                self.do_POST()

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                reply = stub._next(self.command, self.path, self.headers.get("Authorization"))
                if reply.delay_s:
                    stub._release.wait(reply.delay_s)
                try:
                    self.send_response(reply.status)
                    for name, value in reply.headers.items():
                        self.send_header(name, value)
                    self.send_header("Content-Length", str(len(reply.body)))
                    self.end_headers()
                    if reply.trickle is None:
                        self.wfile.write(reply.body)
                    else:
                        interval_s, before_byte = reply.trickle
                        self.wfile.flush()
                        for byte in reply.body:
                            if stub._release.wait(interval_s):
                                return
                            before_byte()
                            self.wfile.write(bytes([byte]))
                            self.wfile.flush()
                except OSError:
                    self.close_connection = True

            def log_message(self, format: str, *args: Any) -> None:
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host!s}:{port}"

    def _next(self, method: str, path: str, authorization: str | None) -> _Reply:
        with self._lock:
            if self.on_request is not None:
                self.on_request(method)
            self.methods.append(method)
            self.paths.append(path)
            self.authorizations.append(authorization)
            if len(self.replies) > 1:
                return self.replies.pop(0)
            return self.replies[0]

    def close(self) -> None:
        self._release.set()
        self._server.shutdown()
        self._server.server_close()


class _NoSleepTime:
    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    @staticmethod
    def sleep(_seconds: float) -> None:
        return None


class _NoSleepAsyncio:
    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    @staticmethod
    async def sleep(_delay: float, result: Any = None) -> Any:
        return result


@pytest.fixture
def stub() -> Iterator[_StubServer]:
    server = _StubServer()
    try:
        yield server
    finally:
        server.close()


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sync_module, "time", _NoSleepTime())
    monkeypatch.setattr(async_module, "asyncio", _NoSleepAsyncio())


def _encode_ok(ids: list[str] | None = None) -> _Reply:
    items = [{"id": item_id, "dense": {"dims": 4, "values": np.zeros(4, dtype=np.float32)}} for item_id in ids or ["a"]]
    return _Reply(200, msgpack.packb({"model": "m", "items": items}, use_bin_type=True), dict(_MSGPACK_HEADERS))


def _json_ok(operation: str) -> _Reply:
    payloads = {
        "generate": {"model": "m", "text": "ok"},
        "chat_completions": {"id": "chat-1", "object": "chat.completion", "model": "m", "choices": []},
        "responses": {"id": "resp-1", "object": "response", "model": "m", "output": []},
    }
    return _Reply(200, json.dumps(payloads[operation]).encode(), dict(_JSON_HEADERS))


def _success(operation: str) -> _Reply:
    if operation == "encode":
        return _encode_ok()
    if operation == "score":
        scores = {"model": "m", "scores": [{"item_id": "a", "score": 0.5, "rank": 0}]}
        return _Reply(200, msgpack.packb(scores, use_bin_type=True), dict(_MSGPACK_HEADERS))
    if operation == "extract":
        extracted = {"model": "m", "items": [{"id": "a", "entities": []}]}
        return _Reply(200, msgpack.packb(extracted, use_bin_type=True), dict(_MSGPACK_HEADERS))
    if operation == "stream_generate":
        return _sse_reply()
    return _json_ok(operation)


def _fixture_reply(case: dict[str, Any]) -> _Reply:
    return _Reply(case["status"], json.dumps(case["body"]).encode(), {**_JSON_HEADERS, **case["headers"]})


def _operation_class(operation: str) -> str:
    return "idempotent" if operation in _IDEMPOTENT_OPERATIONS else "generation"


def _call_sync(client: SIEClient, operation: str, **kwargs: Any) -> Any:
    if operation == "encode":
        return client.encode("m", {"id": "a", "text": "hi"}, **kwargs)
    if operation == "score":
        return client.score("m", {"text": "q"}, [{"id": "a", "text": "hi"}], **kwargs)
    if operation == "extract":
        return client.extract("m", {"id": "a", "text": "hi"}, labels=["person"], **kwargs)
    if operation == "generate":
        return client.generate("m", "hi", max_new_tokens=4, **kwargs)
    if operation == "responses":
        return client.responses("m", "hi", **kwargs)
    if operation == "stream_generate":
        return list(client.stream_generate("m", "hi", max_new_tokens=4, **kwargs))
    return client.chat_completions("m", [{"role": "user", "content": "hi"}], **kwargs)


async def _call_async(client: SIEAsyncClient, operation: str, **kwargs: Any) -> Any:
    if operation == "encode":
        return await client.encode("m", {"id": "a", "text": "hi"}, **kwargs)
    if operation == "score":
        return await client.score("m", {"text": "q"}, [{"id": "a", "text": "hi"}], **kwargs)
    if operation == "extract":
        return await client.extract("m", {"id": "a", "text": "hi"}, labels=["person"], **kwargs)
    if operation == "generate":
        return await client.generate("m", "hi", max_new_tokens=4, **kwargs)
    if operation == "responses":
        return await client.responses("m", "hi", **kwargs)
    if operation == "stream_generate":
        return [chunk async for chunk in client.stream_generate("m", "hi", max_new_tokens=4, **kwargs)]
    return await client.chat_completions("m", [{"role": "user", "content": "hi"}], **kwargs)


@pytest.mark.usefixtures("no_sleep")
@pytest.mark.parametrize("operation", _INFERENCE_OPERATIONS)
@pytest.mark.parametrize("case", _RESPONSE_CASES, ids=[case["name"] for case in _RESPONSE_CASES])
def test_sync_client_follows_shared_retry_table(stub: _StubServer, case: dict[str, Any], operation: str) -> None:
    stub.replies = [_fixture_reply(case), _success(operation)]
    client = SIEClient(stub.url)
    try:
        if case[_operation_class(operation)] == "retry":
            _call_sync(client, operation)
            assert len(stub.paths) == 2
            assert client.last_retry_count == 1
        else:
            with pytest.raises(SIEError):
                _call_sync(client, operation)
            assert len(stub.paths) == 1
            assert client.last_retry_count == 0
    finally:
        client.close()


@pytest.mark.usefixtures("no_sleep")
@pytest.mark.parametrize("operation", _INFERENCE_OPERATIONS)
@pytest.mark.parametrize("case", _RESPONSE_CASES, ids=[case["name"] for case in _RESPONSE_CASES])
async def test_async_client_follows_shared_retry_table(stub: _StubServer, case: dict[str, Any], operation: str) -> None:
    stub.replies = [_fixture_reply(case), _success(operation)]
    async with SIEAsyncClient(stub.url) as client:
        if case[_operation_class(operation)] == "retry":
            await _call_async(client, operation)
            assert len(stub.paths) == 2
            assert client.last_retry_count == 1
        else:
            with pytest.raises(SIEError):
                await _call_async(client, operation)
            assert len(stub.paths) == 1
            assert client.last_retry_count == 0


def _lora_loading(retry_after: str = "1", headers: dict[str, str] | None = None) -> _Reply:
    body = {"detail": {"code": "LORA_LOADING", "message": "The selected LoRA is loading; retry the request"}}
    return _Reply(503, json.dumps(body).encode(), {**_JSON_HEADERS, "Retry-After": retry_after, **(headers or {})})


class _RecordedWaits:
    """Stands in for ``time`` and ``asyncio`` in the clients, and records each wait instead of waiting."""

    def __init__(self, module: Any, waits: list[float]) -> None:
        self._module = module
        self._waits = waits

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)

    def sleep(self, seconds: float) -> Any:
        self._waits.append(seconds)
        return None if self._module is time else asyncio.sleep(0)


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr(sync_module, "time", _RecordedWaits(time, recorded))
    monkeypatch.setattr(async_module, "asyncio", _RecordedWaits(asyncio, recorded))
    return recorded


_NO_WAIT_HINTS = ("0", "0.001", "Wed, 21 Oct 2015 07:28:00 GMT")
_HINTED_CASES = [case for case in _RESPONSE_CASES if "Retry-After" in case["headers"] and case["idempotent"] == "retry"]


def _hinted(hint: str) -> list[tuple[str, _Reply, str]]:
    replies = [
        (operation, _fixture_reply({**case, "headers": {**case["headers"], "Retry-After": hint}}), case["name"])
        for case in _HINTED_CASES
        for operation in _INFERENCE_OPERATIONS
        if case[_operation_class(operation)] == "retry"
    ]
    return [*replies, *((operation, _lora_loading(hint), "lora_loading") for operation in _LORA_OPERATIONS)]


@pytest.mark.parametrize("hint", _NO_WAIT_HINTS)
def test_sync_client_waits_a_short_time_when_the_server_asks_for_none(
    stub: _StubServer, waits: list[float], hint: str
) -> None:
    client = SIEClient(stub.url)
    try:
        for operation, refusal, name in _hinted(hint):
            waits.clear()
            stub.replies = [refusal, _success(operation)]
            _call_sync(client, operation)
            assert len(waits) == 1, (name, operation)
            assert 0.075 <= waits[0] <= 0.1, (name, operation, waits)
    finally:
        client.close()


@pytest.mark.parametrize("hint", _NO_WAIT_HINTS)
async def test_async_client_waits_a_short_time_when_the_server_asks_for_none(
    stub: _StubServer, waits: list[float], hint: str
) -> None:
    async with SIEAsyncClient(stub.url) as client:
        for operation, refusal, name in _hinted(hint):
            waits.clear()
            stub.replies = [refusal, _success(operation)]
            await _call_async(client, operation)
            assert len(waits) == 1, (name, operation)
            assert 0.075 <= waits[0] <= 0.1, (name, operation, waits)


@pytest.mark.parametrize("hint", _NO_WAIT_HINTS)
async def test_submit_waits_a_short_time_when_the_server_asks_for_none(
    stub: _StubServer, waits: list[float], hint: str
) -> None:
    case = next(case for case in _HINTED_CASES if case["submit"] == "retry")
    refusal = _fixture_reply({**case, "headers": {**case["headers"], "Retry-After": hint}})
    accepted = _Reply(202, json.dumps({"id": "job-1", "status": "queued"}).encode(), dict(_JSON_HEADERS))
    stub.replies = [refusal, accepted]
    client = SIEClient(stub.url)
    try:
        client.jobs.submit(source=["a"], model="m")
    finally:
        client.close()
    stub.replies = [refusal, accepted]
    async with SIEAsyncClient(stub.url) as async_client:
        await async_client.jobs.submit(source=["a"], model="m")
    assert len(waits) == 2
    assert all(0.075 <= wait <= 0.1 for wait in waits), waits


def test_a_hint_of_a_tenth_of_a_second_or_more_is_kept(stub: _StubServer, waits: list[float]) -> None:
    client = SIEClient(stub.url)
    try:
        for operation, refusal, name in _hinted("0.25"):
            waits.clear()
            stub.replies = [refusal, _success(operation)]
            _call_sync(client, operation)
            assert waits == [0.25], (name, operation)
    finally:
        client.close()


def test_the_error_keeps_the_hint_the_server_sent(stub: _StubServer) -> None:
    case = next(case for case in _RESPONSE_CASES if case["name"] == "rate_limit")
    stub.replies = [_fixture_reply({**case, "headers": {"Retry-After": "0"}})]
    client = SIEClient(stub.url)
    try:
        with pytest.raises(RateLimitError) as raised:
            client.encode("m", {"id": "a", "text": "hi"}, provision_timeout_s=0.05)
    finally:
        client.close()
    assert raised.value.retry_after == 0


_NOT_RETRIED_ERRORS: dict[str, type[SIEError]] = {
    "provisioning": ProvisioningError,
    "model_loading": ModelLoadingError,
    "resource_exhausted": ResourceExhaustedError,
    "queue_full": ServerError,
    "rate_limit": RateLimitError,
    "gateway_timeout": ServerError,
}


@pytest.mark.parametrize("value", ["false", " False "])
@pytest.mark.parametrize("operation", _INFERENCE_OPERATIONS)
@pytest.mark.parametrize(("name", "error"), _NOT_RETRIED_ERRORS.items())
async def test_a_response_that_must_not_be_retried_raises_its_typed_error_at_once(
    stub: _StubServer, waits: list[float], name: str, error: type[SIEError], operation: str, value: str
) -> None:
    [case] = [case for case in _RESPONSE_CASES if case["name"] == name]
    reply = _fixture_reply({**case, "headers": {**case["headers"], "X-Should-Retry": value}})
    stub.replies = [reply, _success(operation), reply, _success(operation)]
    with SIEClient(stub.url) as client, pytest.raises(error):
        _call_sync(client, operation)
    assert len(stub.paths) == 1
    stub.replies = [reply, _success(operation)]
    async with SIEAsyncClient(stub.url) as async_client:
        with pytest.raises(error):
            await _call_async(async_client, operation)
    assert len(stub.paths) == 2
    assert waits == []


@pytest.mark.parametrize("operation", _LORA_OPERATIONS)
def test_a_loading_lora_that_must_not_be_retried_raises_lora_loading_error_at_once(
    stub: _StubServer, waits: list[float], operation: str
) -> None:
    stub.replies = [_lora_loading(headers={"X-Should-Retry": "false"}), _success(operation)]
    with SIEClient(stub.url) as client, pytest.raises(LoraLoadingError, match="the server says not to retry") as caught:
        _call_sync(client, operation)
    assert caught.value.model == "m"
    assert len(stub.paths) == 1
    assert waits == []


@pytest.mark.parametrize("operation", ["generate", "chat_completions", "responses", "stream_generate"])
def test_a_generation_timeout_that_must_not_be_retried_keeps_its_warning(stub: _StubServer, operation: str) -> None:
    stub.replies = [_Reply(504, b"{}", {**_JSON_HEADERS, "X-Should-Retry": "false"})]
    with SIEClient(stub.url) as client, pytest.raises(ServerError, match="could double-bill"):
        _call_sync(client, operation)
    assert len(stub.paths) == 1


class _StopInSecondRound:
    """A stop event of the lease renewal that waits for nothing and ends the second round before it starts."""

    def __init__(self) -> None:
        self.rounds = 0

    def is_set(self) -> bool:
        return self.rounds == 2

    def set(self) -> None:
        self.rounds = 2

    def wait(self, timeout: float) -> bool:
        self.rounds += timeout == DEFAULT_LEASE_RENEWAL_INTERVAL_S
        return self.is_set()


@pytest.mark.parametrize(("value", "posts"), [("false", 1), ("true", 5)])
@pytest.mark.parametrize("legacy", [False, True])
async def test_a_refused_lease_renewal_that_must_not_be_retried_is_sent_once(
    stub: _StubServer, monkeypatch: pytest.MonkeyPatch, legacy: bool, value: str, posts: int
) -> None:
    stub.replies = [_Reply(503, b"{}", {**_JSON_HEADERS, "X-Should-Retry": value})]
    stop: Any = _StopInSecondRound()
    with SIEClient(stub.url) as client:
        if legacy:
            client._pool_spec = {"name": "p", "gpus": {"l4": 1}}
            client._lease_renewal_stop = stop
            client._lease_renewal_loop()
            client._pool_spec = None
        else:
            client._pool_lease_renewal_loop("p", stop)
    assert stub.paths == ["/v1/pools/p/renew"] * posts

    stub.paths.clear()
    stop = _StopInSecondRound()

    class _Clock(_NoSleepAsyncio):
        @staticmethod
        async def sleep(delay: float, result: Any = None) -> Any:
            if stop.wait(delay):
                raise asyncio.CancelledError
            return result

    monkeypatch.setattr(async_module, "asyncio", _Clock())
    async with SIEAsyncClient(stub.url) as async_client:
        if legacy:
            async_client._pool_spec = {"name": "p", "gpus": {"l4": 1}}
            await async_client._lease_renewal_loop()
            async_client._pool_spec = None
        else:
            await async_client._pool_lease_renewal_loop("p")
    assert stub.paths == ["/v1/pools/p/renew"] * posts


@pytest.mark.usefixtures("no_sleep")
@pytest.mark.parametrize("operation", _LORA_OPERATIONS)
def test_sync_lora_loading_is_retried(stub: _StubServer, operation: str) -> None:
    stub.replies = [_lora_loading(), _success(operation)]
    client = SIEClient(stub.url)
    try:
        _call_sync(client, operation, options={"lora": "adapter-a"})
        assert client.last_retry_count == 1
    finally:
        client.close()
    assert len(stub.paths) == 2


@pytest.mark.usefixtures("no_sleep")
@pytest.mark.parametrize("operation", _LORA_OPERATIONS)
async def test_async_lora_loading_is_retried(stub: _StubServer, operation: str) -> None:
    stub.replies = [_lora_loading(), _success(operation)]
    async with SIEAsyncClient(stub.url) as client:
        await _call_async(client, operation, options={"lora": "adapter-a"})
        assert client.last_retry_count == 1
    assert len(stub.paths) == 2


@pytest.mark.usefixtures("no_sleep")
@pytest.mark.parametrize("operation", _LORA_OPERATIONS)
def test_sync_lora_loading_budget_raises_lora_loading_error(stub: _StubServer, operation: str) -> None:
    stub.replies = [_lora_loading()]
    client = SIEClient(stub.url)
    try:
        with pytest.raises(LoraLoadingError) as excinfo:
            _call_sync(client, operation, options={"lora": "adapter-a"})
    finally:
        client.close()
    assert (excinfo.value.lora, excinfo.value.model) == ("adapter-a", "m")
    assert len(stub.paths) == LORA_LOADING_MAX_RETRIES + 1


@pytest.mark.usefixtures("no_sleep")
@pytest.mark.parametrize("operation", _LORA_OPERATIONS)
async def test_async_lora_loading_budget_raises_lora_loading_error(stub: _StubServer, operation: str) -> None:
    stub.replies = [_lora_loading()]
    async with SIEAsyncClient(stub.url) as client:
        with pytest.raises(LoraLoadingError) as excinfo:
            await _call_async(client, operation, options={"lora": "adapter-a"})
    assert (excinfo.value.lora, excinfo.value.model) == ("adapter-a", "m")
    assert len(stub.paths) == LORA_LOADING_MAX_RETRIES + 1


_LORA_FINAL_HEADERS = {"X-SIE-Request-ID": "req-final"}


@pytest.mark.parametrize("operation", _LORA_OPERATIONS)
def test_sync_lora_loading_wait_stops_at_the_provision_budget(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_lora_loading("300", {"X-SIE-Request-ID": "req-first"}), _lora_loading("300", _LORA_FINAL_HEADERS)]
    client = SIEClient(stub.url)
    try:
        with pytest.raises(ProvisioningError) as excinfo:
            _call_sync(client, operation, options={"lora": "adapter-a"}, provision_timeout_s=30.0)
    finally:
        client.close()
    assert excinfo.value.request == {"id": "req-final"}
    assert len(stub.paths) == 2
    assert budget_clock.now == 30.0


@pytest.mark.parametrize("operation", _LORA_OPERATIONS)
async def test_async_lora_loading_wait_stops_at_the_provision_budget(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_lora_loading("300", {"X-SIE-Request-ID": "req-first"}), _lora_loading("300", _LORA_FINAL_HEADERS)]
    async with SIEAsyncClient(stub.url) as client:
        with pytest.raises(ProvisioningError) as excinfo:
            await _call_async(client, operation, options={"lora": "adapter-a"}, provision_timeout_s=30.0)
    assert excinfo.value.request == {"id": "req-final"}
    assert len(stub.paths) == 2
    assert budget_clock.now == 30.0


@pytest.mark.parametrize("operation", _LORA_OPERATIONS)
def test_sync_lora_loading_budget_end_at_the_retry_limit_raises_provisioning_error(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_lora_loading("1")] * LORA_LOADING_MAX_RETRIES + [_lora_loading("1", _LORA_FINAL_HEADERS)]
    client = SIEClient(stub.url)
    try:
        with pytest.raises(ProvisioningError) as excinfo:
            _call_sync(
                client, operation, options={"lora": "adapter-a"}, provision_timeout_s=float(LORA_LOADING_MAX_RETRIES)
            )
    finally:
        client.close()
    assert excinfo.value.request == {"id": "req-final"}
    assert len(stub.paths) == LORA_LOADING_MAX_RETRIES + 1
    assert budget_clock.now == LORA_LOADING_MAX_RETRIES


@pytest.mark.parametrize("operation", _LORA_OPERATIONS)
async def test_async_lora_loading_budget_end_at_the_retry_limit_raises_provisioning_error(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_lora_loading("1")] * LORA_LOADING_MAX_RETRIES + [_lora_loading("1", _LORA_FINAL_HEADERS)]
    async with SIEAsyncClient(stub.url) as client:
        with pytest.raises(ProvisioningError) as excinfo:
            await _call_async(
                client, operation, options={"lora": "adapter-a"}, provision_timeout_s=float(LORA_LOADING_MAX_RETRIES)
            )
    assert excinfo.value.request == {"id": "req-final"}
    assert len(stub.paths) == LORA_LOADING_MAX_RETRIES + 1
    assert budget_clock.now == LORA_LOADING_MAX_RETRIES


@pytest.mark.parametrize("case", _RETRY_AFTER_CASES, ids=[repr(case["header"]) for case in _RETRY_AFTER_CASES])
def test_retry_after_parsing_matches_shared_table(case: dict[str, Any]) -> None:
    parsed = get_retry_after(httpx.Response(503, headers={"Retry-After": case["header"]}))
    if case["seconds"] == "future":
        assert parsed is not None
        assert parsed > 0
    else:
        assert parsed == case["seconds"]


def test_read_timeout_is_not_resent_by_sync_client(stub: _StubServer) -> None:
    stub.replies = [_Reply(**{**_encode_ok().__dict__, "delay_s": 2.0})]
    client = SIEClient(stub.url, read_timeout_s=0.2)
    try:
        with pytest.raises(SIEConnectionError, match="Not retried"):
            client.encode("m", {"text": "hi"}, provision_timeout_s=10.0)
    finally:
        client.close()
    assert stub.paths == ["/v1/encode/m"]


async def test_read_timeout_is_not_resent_by_async_client(stub: _StubServer) -> None:
    stub.replies = [_Reply(**{**_encode_ok().__dict__, "delay_s": 2.0})]
    async with SIEAsyncClient(stub.url, read_timeout_s=0.2) as client:
        with pytest.raises(SIEConnectionError, match="Not retried"):
            await client.encode("m", {"text": "hi"}, provision_timeout_s=10.0)
    assert stub.paths == ["/v1/encode/m"]


@pytest.mark.parametrize("operation", ["generate", "chat_completions", "responses"])
def test_sync_generation_read_timeout_is_per_call(stub: _StubServer, operation: str) -> None:
    slow = _Reply(**{**_json_ok(operation).__dict__, "delay_s": 0.6})
    stub.replies = [slow, slow]
    client = SIEClient(stub.url, read_timeout_s=0.2)
    try:
        assert _call_sync(client, operation, read_timeout_s=5.0)["model"] == "m"
        with pytest.raises(SIEConnectionError):
            _call_sync(client, operation)
    finally:
        client.close()
    assert len(stub.paths) == 2


@pytest.mark.parametrize("operation", ["generate", "chat_completions", "responses"])
async def test_async_generation_read_timeout_is_per_call(stub: _StubServer, operation: str) -> None:
    slow = _Reply(**{**_json_ok(operation).__dict__, "delay_s": 0.6})
    stub.replies = [slow, slow]
    async with SIEAsyncClient(stub.url, read_timeout_s=0.2) as client:
        assert (await _call_async(client, operation, read_timeout_s=5.0))["model"] == "m"
        with pytest.raises(SIEConnectionError):
            await _call_async(client, operation)
    assert len(stub.paths) == 2


@pytest.mark.usefixtures("no_sleep")
@pytest.mark.parametrize(
    ("error", "attempts"),
    [(httpx.ConnectTimeout, 2), (httpx.PoolTimeout, 2), (httpx.ReadTimeout, 1)],
    ids=["connect_timeout", "pool_timeout", "read_timeout"],
)
@pytest.mark.parametrize("operation", _OPERATIONS)
def test_sync_transport_timeouts_retry_only_before_send(
    monkeypatch: pytest.MonkeyPatch, operation: str, error: type[httpx.TimeoutException], attempts: int
) -> None:
    seen: list[str] = []
    success = _success(operation)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if len(seen) == 1:
            raise error("timed out", request=request)
        return httpx.Response(success.status, content=success.body, headers=success.headers)

    monkeypatch.setattr(
        sync_module.httpx, "Client", functools.partial(httpx.Client, transport=httpx.MockTransport(handler))
    )
    client = SIEClient("http://sie.test")
    try:
        if attempts == 2:
            _call_sync(client, operation)
            assert client.last_retry_count == 1
        else:
            with pytest.raises(SIEConnectionError):
                _call_sync(client, operation)
    finally:
        client.close()
    assert len(seen) == attempts


# aiohttp 3.10 added ConnectionTimeoutError, so a connect timeout can be told
# from a read timeout and retried. aiohttp 3.9, which the SDK still supports,
# reports both as ServerTimeoutError, which the client never retries.
_AIOHTTP_NAMES_CONNECT_TIMEOUTS = hasattr(aiohttp, "ConnectionTimeoutError")


class _FirstConnectTimesOut(aiohttp.TCPConnector):
    attempts = 0

    async def connect(self, req: Any, traces: Any, timeout: Any) -> Any:
        type(self).attempts += 1
        if type(self).attempts == 1:
            # aiohttp turns only `asyncio.TimeoutError` into a connect timeout; on
            # Python 3.10 that is not the builtin `TimeoutError`.
            raise asyncio.TimeoutError
        return await super().connect(req, traces, timeout)


@pytest.mark.usefixtures("no_sleep")
@pytest.mark.parametrize("operation", _OPERATIONS)
async def test_async_connect_timeout_is_retried(
    monkeypatch: pytest.MonkeyPatch, stub: _StubServer, operation: str
) -> None:
    monkeypatch.setattr(_FirstConnectTimesOut, "attempts", 0)
    monkeypatch.setattr(async_module.aiohttp, "TCPConnector", _FirstConnectTimesOut)
    stub.replies = [_success(operation)]
    async with SIEAsyncClient(stub.url) as client:
        if _AIOHTTP_NAMES_CONNECT_TIMEOUTS:
            await _call_async(client, operation)
            assert client.last_retry_count == 1
        else:
            with pytest.raises(SIEConnectionError):
                await _call_async(client, operation)
            assert client.last_retry_count == 0
    if _AIOHTTP_NAMES_CONNECT_TIMEOUTS:
        assert _FirstConnectTimesOut.attempts == 2
        assert len(stub.paths) == 1
    else:
        assert _FirstConnectTimesOut.attempts == 1
        assert stub.paths == []


def test_timeout_resolution_keeps_timeout_s_meaning() -> None:
    assert resolve_timeouts(None, None, None) == (DEFAULT_CONNECT_TIMEOUT_S, DEFAULT_READ_TIMEOUT_S)
    assert resolve_timeouts(30.0, None, None) == (30.0, 30.0)
    assert resolve_timeouts(30.0, 5.0, None) == (5.0, 30.0)
    assert resolve_timeouts(None, None, 600.0) == (DEFAULT_CONNECT_TIMEOUT_S, 600.0)
    assert DEFAULT_READ_TIMEOUT_S > 120.0


def test_sync_incomplete_batch_keeps_returned_results(stub: _StubServer) -> None:
    stub.replies = [_encode_ok(["b"])]
    client = SIEClient(stub.url)
    try:
        with pytest.raises(IncompleteBatchError) as excinfo:
            client.encode("m", [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}])
    finally:
        client.close()
    error = excinfo.value
    assert error.missing_ids == ["a"]
    assert [result["id"] for result in error.results] == ["b"]
    assert error.results[0]["dense"].shape == (4,)
    assert error.results[0]["model"] == "m"


async def test_async_incomplete_batch_keeps_returned_results(stub: _StubServer) -> None:
    extract_body = {
        "model": "m",
        "items": [{"id": "b", "entities": [], "error": {"code": "INPUT_TOO_LONG", "message": "too long"}}],
    }
    stub.replies = [_Reply(200, msgpack.packb(extract_body, use_bin_type=True), dict(_MSGPACK_HEADERS))]
    async with SIEAsyncClient(stub.url) as client:
        with pytest.raises(IncompleteBatchError) as excinfo:
            await client.extract("m", [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}], labels=["person"])
    error = excinfo.value
    assert error.missing_ids == ["a"]
    assert error.results == [
        {
            "entities": [],
            "relations": [],
            "classifications": [],
            "objects": [],
            "id": "b",
            "error": {"code": "INPUT_TOO_LONG", "message": "too long"},
            "model": "m",
        }
    ]


@pytest.mark.usefixtures("no_sleep")
async def test_async_retry_count_is_scoped_to_the_calling_task(stub: _StubServer) -> None:
    loading = _fixture_reply(next(case for case in _RESPONSE_CASES if case["name"] == "model_loading"))
    async with SIEAsyncClient(stub.url) as client:
        stub.replies = [loading, _encode_ok()]
        await client.encode("m", {"id": "a", "text": "hi"})
        assert client.last_retry_count == 1

        stub.replies = [_encode_ok()]
        await client.encode("m", {"id": "a", "text": "hi"})
        assert client.last_retry_count == 0

        async def retried_in_task() -> int:
            await client.encode("m", {"id": "a", "text": "hi"})
            return client.last_retry_count

        stub.replies = [loading, _encode_ok()]
        assert await asyncio.create_task(retried_in_task()) == 1
        assert client.last_retry_count == 0


class _WaitInterrupted(BaseException):
    """Raised from a patched sleep, as a cancellation or Ctrl-C would be."""


class _InterruptedSleepTime:
    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    @staticmethod
    def sleep(_seconds: float) -> None:
        raise _WaitInterrupted


class _InterruptedSleepAsyncio:
    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    @staticmethod
    async def sleep(_delay: float, result: Any = None) -> Any:
        raise _WaitInterrupted


# A RESOURCE_EXHAUSTED wait counts as a retry once it has finished. Every other
# wait counts when it starts.
_INTERRUPTED_WAIT_RETRY_COUNTS = [("resource_exhausted", 0), ("model_loading", 1)]


@pytest.mark.parametrize(("case_name", "retry_count"), _INTERRUPTED_WAIT_RETRY_COUNTS)
@pytest.mark.parametrize("operation", ["encode", "score", "extract", "generate"])
def test_sync_interrupted_wait_is_counted_as_before(
    stub: _StubServer, monkeypatch: pytest.MonkeyPatch, operation: str, case_name: str, retry_count: int
) -> None:
    monkeypatch.setattr(sync_module, "time", _InterruptedSleepTime())
    stub.replies = [_fixture_reply(next(case for case in _RESPONSE_CASES if case["name"] == case_name))]
    client = SIEClient(stub.url)
    try:
        with pytest.raises(_WaitInterrupted):
            _call_sync(client, operation)
        assert client.last_retry_count == retry_count
    finally:
        client.close()


@pytest.mark.parametrize(("case_name", "retry_count"), _INTERRUPTED_WAIT_RETRY_COUNTS)
@pytest.mark.parametrize("operation", ["encode", "score", "extract", "generate"])
async def test_async_interrupted_wait_is_counted_as_before(
    stub: _StubServer, monkeypatch: pytest.MonkeyPatch, operation: str, case_name: str, retry_count: int
) -> None:
    monkeypatch.setattr(async_module, "asyncio", _InterruptedSleepAsyncio())
    stub.replies = [_fixture_reply(next(case for case in _RESPONSE_CASES if case["name"] == case_name))]
    async with SIEAsyncClient(stub.url) as client:
        with pytest.raises(_WaitInterrupted):
            await _call_async(client, operation)
        assert client.last_retry_count == retry_count


@pytest.mark.parametrize("operation", ["encode", "score", "extract", "generate"])
@pytest.mark.usefixtures("no_sleep")
def test_sync_finished_resource_exhausted_wait_counts_once(stub: _StubServer, operation: str) -> None:
    exhausted = _fixture_reply(next(case for case in _RESPONSE_CASES if case["name"] == "resource_exhausted"))
    stub.replies = [exhausted, _success(operation)]
    client = SIEClient(stub.url)
    try:
        _call_sync(client, operation)
        assert client.last_retry_count == 1
    finally:
        client.close()


_REVISION = "a" * 64
_REVISION_OPERATIONS = ("encode", "score", "extract", "generate", "responses", "chat_completions")


def _with_revision(reply: _Reply) -> _Reply:
    return _Reply(reply.status, reply.body, {**reply.headers, "X-SIE-Model-Revision": _REVISION})


@pytest.mark.parametrize("operation", _REVISION_OPERATIONS)
def test_sync_model_revision_follows_the_latest_call(stub: _StubServer, operation: str) -> None:
    with SIEClient(stub.url) as client:
        stub.replies = [_with_revision(_success(operation))]
        _call_sync(client, operation)
        assert client.last_model_revision == _REVISION

        stub.replies = [_success(operation)]
        _call_sync(client, operation)
        assert client.last_model_revision is None


@pytest.mark.parametrize("operation", _REVISION_OPERATIONS)
async def test_async_model_revision_follows_the_latest_call(stub: _StubServer, operation: str) -> None:
    async with SIEAsyncClient(stub.url) as client:
        assert client.last_model_revision is None
        stub.replies = [_with_revision(_success(operation))]
        await _call_async(client, operation)
        assert client.last_model_revision == _REVISION

        stub.replies = [_success(operation)]
        await _call_async(client, operation)
        assert client.last_model_revision is None


def test_sync_failed_call_clears_the_model_revision(stub: _StubServer) -> None:
    with SIEClient(stub.url) as client:
        stub.replies = [_with_revision(_encode_ok())]
        client.encode("m", {"id": "a", "text": "hi"})
        stub.replies = [_coded(400, "INVALID_INPUT")]
        with pytest.raises(SIEError):
            client.encode("m", {"id": "a", "text": "hi"})
        assert client.last_model_revision is None


async def test_async_failed_call_clears_the_model_revision(stub: _StubServer) -> None:
    async with SIEAsyncClient(stub.url) as client:
        stub.replies = [_with_revision(_encode_ok())]
        await client.encode("m", {"id": "a", "text": "hi"})
        stub.replies = [_coded(400, "INVALID_INPUT")]
        with pytest.raises(SIEError):
            await client.encode("m", {"id": "a", "text": "hi"})
        assert client.last_model_revision is None


async def test_async_stream_clears_the_model_revision(stub: _StubServer) -> None:
    async with SIEAsyncClient(stub.url) as client:
        stub.replies = [_with_revision(_encode_ok())]
        await client.encode("m", {"id": "a", "text": "hi"})
        assert client.last_model_revision == _REVISION

        stub.replies = [_sse_reply()]
        await _call_async(client, "stream_generate")
        assert client.last_model_revision is None


async def test_async_model_revision_is_scoped_to_the_calling_task(stub: _StubServer) -> None:
    async with SIEAsyncClient(stub.url) as client:

        async def revision_in_task() -> str | None:
            await client.encode("m", {"id": "a", "text": "hi"})
            return client.last_model_revision

        stub.replies = [_with_revision(_encode_ok())]
        assert await asyncio.create_task(revision_in_task()) == _REVISION
        assert client.last_model_revision is None


async def test_async_call_state_never_reaches_another_client(
    stub: _StubServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Python may give a new object the id of a collected one. Every client
    # here gets the same id, so state keyed by id would leak between them.
    monkeypatch.setattr(async_module, "id", lambda _obj: 1, raising=False)
    async with SIEAsyncClient(stub.url) as first:
        stub.replies = [_with_revision(_encode_ok())]
        await first.encode("m", {"id": "a", "text": "hi"})
        first._record_retry()
        assert first.last_model_revision == _REVISION
        async with SIEAsyncClient(stub.url) as second:
            assert second.last_model_revision is None
            assert second.last_retry_count == 0


async def test_async_call_state_is_released_with_its_client(stub: _StubServer) -> None:
    def entries() -> int:
        counts = async_module._LAST_RETRY_COUNTS.get()
        revisions = async_module._LAST_MODEL_REVISIONS.get()
        return len(counts or {}) + len(revisions or {})

    before = entries()
    client = SIEAsyncClient(stub.url)
    stub.replies = [_with_revision(_encode_ok())]
    await client.encode("m", {"id": "a", "text": "hi"})
    assert entries() == before + 2
    await client.close()
    del client
    gc.collect()
    assert entries() == before


_NOT_FOUND = _Reply(404, b'{"detail": {"code": "NOT_FOUND", "message": "no such job"}}', {})


def test_sync_failed_job_read_clears_the_previous_call_state(stub: _StubServer) -> None:
    with SIEClient(stub.url) as client:
        stub.replies = [_with_revision(_encode_ok())]
        client.encode("m", {"id": "a", "text": "hi"})
        client._record_retry()
        stub.replies = [_NOT_FOUND]
        with pytest.raises(SIEError):
            client.jobs.get("job-1")
        assert client.last_model_revision is None
        assert client.last_retry_count == 0


async def test_async_failed_job_read_clears_the_previous_call_state(stub: _StubServer) -> None:
    async with SIEAsyncClient(stub.url) as client:
        stub.replies = [_with_revision(_encode_ok())]
        await client.encode("m", {"id": "a", "text": "hi"})
        client._record_retry()
        stub.replies = [_NOT_FOUND]
        with pytest.raises(SIEError):
            await client.jobs.get("job-1")
        assert client.last_model_revision is None
        assert client.last_retry_count == 0


def test_sync_call_rejected_before_sending_clears_the_previous_call_state(stub: _StubServer) -> None:
    with SIEClient(stub.url) as client:
        stub.replies = [_with_revision(_encode_ok())]
        client.encode("m", {"id": "a", "text": "hi"})
        with pytest.raises(ValueError, match="traceparent"):
            client.encode("m", {"id": "a", "text": "hi"}, traceparent="not-a-traceparent")
        assert client.last_model_revision is None


async def test_async_call_rejected_before_sending_clears_the_previous_call_state(stub: _StubServer) -> None:
    async with SIEAsyncClient(stub.url) as client:
        stub.replies = [_with_revision(_encode_ok())]
        await client.encode("m", {"id": "a", "text": "hi"})
        with pytest.raises(ValueError, match="traceparent"):
            await client.encode("m", {"id": "a", "text": "hi"}, traceparent="not-a-traceparent")
        assert client.last_model_revision is None


# Every public call of the clients and their jobs, files and batches
# namespaces clears the previous call's retry count and model revision first,
# before any validation or request, so neither describes a later call.
_CALL_STATE_CLASSES = {
    "sync.py": ("SIEClient", "_SyncJobs", "_SyncFiles", "_SyncBatches"),
    "async_.py": ("SIEAsyncClient", "_AsyncJobs", "_AsyncFiles", "_AsyncBatches"),
}
_NOT_A_CALL = {"close"}


def _calls_without_reset_first(source: str, classes: tuple[str, ...]) -> list[str]:
    missing: list[str] = []
    for node in ast.parse(source).body:
        if not isinstance(node, ast.ClassDef) or node.name not in classes:
            continue
        for method in node.body:
            if not isinstance(method, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if method.name.startswith("_") or method.name in _NOT_A_CALL:
                continue
            decorators = {ast.unparse(decorator) for decorator in method.decorator_list}
            if decorators & {"property", "overload", "staticmethod", "classmethod"}:
                continue
            body = method.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                body = body[1:]
            first = ast.unparse(body[0]) if body else ""
            if first not in ("self._reset_retry_count()", "self._c._reset_retry_count()"):
                missing.append(f"{node.name}.{method.name}")
    return missing


@pytest.mark.parametrize("module", list(_CALL_STATE_CLASSES))
def test_every_public_call_clears_the_previous_call_state_first(module: str) -> None:
    source = (Path(sync_module.__file__).parent / module).read_text()
    assert _calls_without_reset_first(source, _CALL_STATE_CLASSES[module]) == []


def test_reset_sweep_flags_a_call_that_validates_first() -> None:
    planted = (
        "class SIEClient:\n"
        "    def encode(self, x):\n"
        '        """Doc."""\n'
        "        check(x)\n"
        "        self._reset_retry_count()\n"
        "    def score(self, x):\n"
        "        self._reset_retry_count()\n"
        "    @property\n"
        "    def last_retry_count(self):\n"
        "        return 0\n"
        "class _SyncJobs:\n"
        "    def get(self, job_id):\n"
        "        return self._c._request_json(job_id)\n"
    )
    assert _calls_without_reset_first(planted, ("SIEClient", "_SyncJobs")) == ["SIEClient.encode", "_SyncJobs.get"]


def _sse_reply() -> _Reply:
    chunk = {"request_id": "r", "seq": 0, "text_delta": "ok", "done": True}
    return _Reply(200, f"data: {json.dumps(chunk)}\n\n".encode(), {"Content-Type": "text/event-stream"})


def _backpressure_reply() -> _Reply:
    return _fixture_reply(
        next(case for case in _RESPONSE_CASES if case["name"] == "openai_transport_failure_backpressure")
    )


@pytest.mark.usefixtures("no_sleep")
def test_sync_stream_retries_queue_backpressure_before_opening(stub: _StubServer) -> None:
    stub.replies = [_backpressure_reply(), _sse_reply()]
    client = SIEClient(stub.url)
    try:
        chunks = list(client.stream_generate("m", "hi", max_new_tokens=4))
        assert client.last_retry_count == 1
    finally:
        client.close()
    assert [chunk["text_delta"] for chunk in chunks] == ["ok"]
    assert len(stub.paths) == 2


@pytest.mark.usefixtures("no_sleep")
async def test_async_stream_retries_queue_backpressure_before_opening(stub: _StubServer) -> None:
    stub.replies = [_backpressure_reply(), _sse_reply()]
    async with SIEAsyncClient(stub.url) as client:
        chunks = [chunk async for chunk in client.stream_generate("m", "hi", max_new_tokens=4)]
        assert client.last_retry_count == 1
    assert [chunk["text_delta"] for chunk in chunks] == ["ok"]
    assert len(stub.paths) == 2


class _BudgetClock:
    """Monotonic clock that advances only when a client sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class _BudgetClockAsyncio:
    def __init__(self, clock: _BudgetClock) -> None:
        self._clock = clock

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    async def sleep(self, seconds: float, result: Any = None) -> Any:
        self._clock.sleep(seconds)
        return result


class _EarlyWakingClock(_BudgetClock):
    """Budget clock whose sleeps end 15.625 ms early, as a real timer may."""

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds - 0.015625, 0.0)


def _install_clock(monkeypatch: pytest.MonkeyPatch, clock: _BudgetClock) -> _BudgetClock:
    monkeypatch.setattr(sync_module, "time", clock)
    monkeypatch.setattr(async_module, "time", clock)
    monkeypatch.setattr(shared_module, "time", clock)
    monkeypatch.setattr(async_module, "asyncio", _BudgetClockAsyncio(clock))
    return clock


@pytest.fixture
def budget_clock(monkeypatch: pytest.MonkeyPatch) -> _BudgetClock:
    return _install_clock(monkeypatch, _BudgetClock())


@pytest.fixture
def early_waking_clock(monkeypatch: pytest.MonkeyPatch) -> _BudgetClock:
    return _install_clock(monkeypatch, _EarlyWakingClock())


_REFUSAL_HEADERS = {
    "Retry-After": "900",
    "X-SIE-Request-ID": "req-final",
    "X-SIE-Served-By": "local",
    "X-SIE-Fallback-Reason": "provisioning",
    "X-SIE-Fallback-Error": "QUEUE_FULL",
}
_REFUSAL_METADATA = {
    "id": "req-final",
    "served_by": "local",
    "fallback_reason": "provisioning",
    "fallback_error": "QUEUE_FULL",
}
_CAPACITY_WAIT_CASES = [
    (operation, code)
    for operation in ("encode", "score", "extract", "generate", "chat_completions", "responses", "stream_generate")
    for code in ("PROVISIONING", "MODEL_LOADING")
]


def _capacity_refusal(code: str) -> _Reply:
    body = {"detail": {"code": code, "message": "Capacity for model 'm' is starting."}}
    return _Reply(503, json.dumps(body).encode(), {**_JSON_HEADERS, **_REFUSAL_HEADERS})


def _assert_final_refusal(error: SIEError, code: str) -> None:
    assert isinstance(error, ProvisioningError if code == "PROVISIONING" else ModelLoadingError)
    assert error.request == _REFUSAL_METADATA


@pytest.mark.parametrize(("operation", "code"), _CAPACITY_WAIT_CASES)
def test_sync_final_attempt_follows_the_wait_that_ends_the_budget(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str, code: str
) -> None:
    stub.replies = [_capacity_refusal(code), _success(operation)]
    client = SIEClient(stub.url)
    try:
        _call_sync(client, operation)
        assert client.last_retry_count == 1
    finally:
        client.close()
    assert len(stub.paths) == 2
    assert budget_clock.now == DEFAULT_PROVISION_TIMEOUT_S


@pytest.mark.parametrize(("operation", "code"), _CAPACITY_WAIT_CASES)
async def test_async_final_attempt_follows_the_wait_that_ends_the_budget(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str, code: str
) -> None:
    stub.replies = [_capacity_refusal(code), _success(operation)]
    async with SIEAsyncClient(stub.url) as client:
        await _call_async(client, operation)
        assert client.last_retry_count == 1
    assert len(stub.paths) == 2
    assert budget_clock.now == DEFAULT_PROVISION_TIMEOUT_S


@pytest.mark.parametrize(("operation", "code"), _CAPACITY_WAIT_CASES)
def test_sync_refusal_of_the_final_attempt_is_raised_with_its_metadata(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str, code: str
) -> None:
    stub.replies = [_capacity_refusal(code)]
    client = SIEClient(stub.url)
    try:
        with pytest.raises(SIEError) as excinfo:
            _call_sync(client, operation)
    finally:
        client.close()
    _assert_final_refusal(excinfo.value, code)
    assert len(stub.paths) == 2
    assert budget_clock.now == DEFAULT_PROVISION_TIMEOUT_S


@pytest.mark.parametrize(("operation", "code"), _CAPACITY_WAIT_CASES)
async def test_async_refusal_of_the_final_attempt_is_raised_with_its_metadata(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str, code: str
) -> None:
    stub.replies = [_capacity_refusal(code)]
    async with SIEAsyncClient(stub.url) as client:
        with pytest.raises(SIEError) as excinfo:
            await _call_async(client, operation)
    _assert_final_refusal(excinfo.value, code)
    assert len(stub.paths) == 2
    assert budget_clock.now == DEFAULT_PROVISION_TIMEOUT_S


_FRESH_KEY = "sk-sie-just-created"
_KEY_STATE_UNAVAILABLE = next(case for case in _RESPONSE_CASES if case["name"] == "key_state_unavailable")
_KEY_STATE_RETRY_AFTER_S = float(_KEY_STATE_UNAVAILABLE["headers"]["Retry-After"])


@pytest.mark.parametrize("operation", _INFERENCE_OPERATIONS)
def test_sync_fresh_key_first_request_waits_out_key_state_unavailable(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_fixture_reply(_KEY_STATE_UNAVAILABLE), _success(operation)]
    client = SIEClient(stub.url, api_key=_FRESH_KEY)
    try:
        _call_sync(client, operation, provision_timeout_s=30.0)
        assert client.last_retry_count == 1
    finally:
        client.close()
    assert stub.authorizations == [f"Bearer {_FRESH_KEY}"] * 2
    assert budget_clock.now == _KEY_STATE_RETRY_AFTER_S


@pytest.mark.parametrize("operation", _INFERENCE_OPERATIONS)
async def test_async_fresh_key_first_request_waits_out_key_state_unavailable(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_fixture_reply(_KEY_STATE_UNAVAILABLE), _success(operation)]
    async with SIEAsyncClient(stub.url, api_key=_FRESH_KEY) as client:
        await _call_async(client, operation, provision_timeout_s=30.0)
        assert client.last_retry_count == 1
    assert stub.authorizations == [f"Bearer {_FRESH_KEY}"] * 2
    assert budget_clock.now == _KEY_STATE_RETRY_AFTER_S


@pytest.mark.parametrize("operation", _INFERENCE_OPERATIONS)
def test_sync_key_state_unavailable_is_raised_when_its_wait_would_end_the_budget(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_fixture_reply(_KEY_STATE_UNAVAILABLE), _success(operation)]
    client = SIEClient(stub.url, api_key=_FRESH_KEY)
    try:
        with pytest.raises(ServerError) as excinfo:
            _call_sync(client, operation, provision_timeout_s=_KEY_STATE_RETRY_AFTER_S)
    finally:
        client.close()
    assert excinfo.value.status_code == 503
    assert excinfo.value.code == "KEY_STATE_UNAVAILABLE"
    assert len(stub.paths) == 1
    assert budget_clock.now == 0.0


@pytest.mark.parametrize("operation", _INFERENCE_OPERATIONS)
async def test_async_key_state_unavailable_is_raised_when_its_wait_would_end_the_budget(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_fixture_reply(_KEY_STATE_UNAVAILABLE), _success(operation)]
    async with SIEAsyncClient(stub.url, api_key=_FRESH_KEY) as client:
        with pytest.raises(ServerError) as excinfo:
            await _call_async(client, operation, provision_timeout_s=_KEY_STATE_RETRY_AFTER_S)
    assert excinfo.value.status_code == 503
    assert excinfo.value.code == "KEY_STATE_UNAVAILABLE"
    assert len(stub.paths) == 1
    assert budget_clock.now == 0.0


_UPSTREAM_RATE_CAP = next(case for case in _RESPONSE_CASES if case["name"] == "upstream_rate_cap")
_UPSTREAM_RATE_CAP_RETRY_AFTER_S = float(_UPSTREAM_RATE_CAP["headers"]["Retry-After"])
_GENERATION_OPERATIONS = ("generate", "chat_completions", "responses", "stream_generate")


@pytest.mark.parametrize("operation", _GENERATION_OPERATIONS)
def test_sync_upstream_rate_cap_is_retried_after_its_wait(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_fixture_reply(_UPSTREAM_RATE_CAP), _success(operation)]
    client = SIEClient(stub.url)
    try:
        _call_sync(client, operation, provision_timeout_s=30.0)
        assert client.last_retry_count == 1
    finally:
        client.close()
    assert len(stub.paths) == 2
    assert budget_clock.now == _UPSTREAM_RATE_CAP_RETRY_AFTER_S


@pytest.mark.parametrize("operation", _GENERATION_OPERATIONS)
async def test_async_upstream_rate_cap_is_retried_after_its_wait(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_fixture_reply(_UPSTREAM_RATE_CAP), _success(operation)]
    async with SIEAsyncClient(stub.url) as client:
        await _call_async(client, operation, provision_timeout_s=30.0)
        assert client.last_retry_count == 1
    assert len(stub.paths) == 2
    assert budget_clock.now == _UPSTREAM_RATE_CAP_RETRY_AFTER_S


# Every response rung of the idempotent ladder shared by encode, score and
# extract, with the wait it takes. The budget clock advances only when a
# client sleeps, so `slept` is the exact total wait.
_LADDER_OPERATIONS = ("encode", "score", "extract")
_LADDER_BUDGET_S = 60.0


def _coded(status: int, code: str, retry_after: str | None = None) -> _Reply:
    headers = {**_JSON_HEADERS, **({"Retry-After": retry_after} if retry_after is not None else {})}
    return _Reply(status, json.dumps({"detail": {"code": code, "message": code}}).encode(), headers)


def _fixture_case(name: str) -> _Reply:
    return _fixture_reply(next(case for case in _RESPONSE_CASES if case["name"] == name))


@dataclass(frozen=True)
class _Rung:
    replies: tuple[_Reply, ...]
    raises: type[SIEError] | None
    requests: int
    slept: float
    retries: int
    kwargs: tuple[tuple[str, Any], ...] = ()


_LORA = (("options", {"lora": "adapter-a"}),)
_LADDER_RUNGS: dict[str, _Rung] = {
    "provisioning_then_success": _Rung((_coded(503, "PROVISIONING", "7"), None), None, 2, 7.0, 1),
    "provisioning_without_waiting": _Rung(
        (_coded(503, "PROVISIONING", "7"),), ProvisioningError, 1, 0.0, 0, (("wait_for_capacity", False),)
    ),
    "provisioning_wait_ends_budget": _Rung((_coded(503, "PROVISIONING", "300"),), ProvisioningError, 2, 60.0, 1),
    "lora_loading_then_success": _Rung((_coded(503, "LORA_LOADING", "2"), None), None, 2, 2.0, 1, _LORA),
    "lora_loading_default_wait": _Rung((_coded(503, "LORA_LOADING"), None), None, 2, 1.0, 1, _LORA),
    "lora_loading_wait_ends_budget": _Rung((_coded(503, "LORA_LOADING", "300"),), ProvisioningError, 2, 60.0, 1, _LORA),
    "model_loading_then_success": _Rung((_coded(503, "MODEL_LOADING", "3"), None), None, 2, 3.0, 1),
    "model_loading_default_wait": _Rung((_coded(503, "MODEL_LOADING"), None), None, 2, 5.0, 1),
    "model_loading_without_waiting": _Rung(
        (_coded(503, "MODEL_LOADING", "3"), None), ModelLoadingError, 1, 0.0, 0, (("wait_for_capacity", False),)
    ),
    "model_loading_wait_ends_budget": _Rung((_coded(503, "MODEL_LOADING", "300"),), ModelLoadingError, 2, 60.0, 1),
    "resource_exhausted_then_success": _Rung((_coded(503, "RESOURCE_EXHAUSTED", "2"), None), None, 2, 2.0, 1),
    "resource_exhausted_retries_spent": _Rung(
        (_coded(503, "RESOURCE_EXHAUSTED", "2"),), ResourceExhaustedError, 2, 2.0, 1, (("max_oom_retries", 1),)
    ),
    "resource_exhausted_wait_ends_budget": _Rung(
        (_coded(503, "RESOURCE_EXHAUSTED", "90"),), ResourceExhaustedError, 2, 20.0, 1, (("provision_timeout_s", 20.0),)
    ),
    "rate_limit_then_success": _Rung((_coded(429, "RATE_LIMIT", "4"), None), None, 2, 4.0, 1),
    "rate_limit_wait_ends_budget": _Rung((_coded(429, "RATE_LIMIT", "90"),), RateLimitError, 1, 0.0, 0),
    "queue_full_then_success": _Rung((_coded(503, "QUEUE_FULL", "5"), None), None, 2, 5.0, 1),
    "gateway_timeout_then_success": _Rung((_coded(504, "GATEWAY_TIMEOUT", "5"), None), None, 2, 5.0, 1),
    "gateway_timeout_default_wait": _Rung((_coded(504, "GATEWAY_TIMEOUT"), None), None, 2, 5.0, 1),
    "gateway_timeout_without_waiting": _Rung(
        (_coded(504, "GATEWAY_TIMEOUT", "5"),), ServerError, 1, 0.0, 0, (("wait_for_capacity", False),)
    ),
    "gateway_timeout_wait_ends_budget": _Rung((_coded(504, "GATEWAY_TIMEOUT", "300"),), ProvisioningError, 1, 60.0, 1),
    "model_load_failed": _Rung((_fixture_case("model_load_failed"),), ModelLoadFailedError, 1, 0.0, 0),
    "internal_error": _Rung((_fixture_case("internal_error"),), ServerError, 1, 0.0, 0),
    "input_too_long": _Rung((_fixture_case("input_too_long"),), InputTooLongError, 1, 0.0, 0),
    "budget_spent_before_send": _Rung((None,), ProvisioningError, 0, 0.0, 0, (("provision_timeout_s", 0.0),)),
}


def _rung_replies(rung: _Rung, operation: str) -> list[_Reply]:
    return [_success(operation) if reply is None else reply for reply in rung.replies]


def _assert_rung(
    rung: _Rung, stub: _StubServer, clock: _BudgetClock, retries: int, error: BaseException | None
) -> None:
    if rung.raises is None:
        assert error is None
    else:
        assert type(error) is rung.raises
    assert (len(stub.paths), clock.now, retries) == (rung.requests, rung.slept, rung.retries)


@pytest.mark.parametrize("operation", _LADDER_OPERATIONS)
@pytest.mark.parametrize("name", list(_LADDER_RUNGS))
def test_sync_idempotent_ladder_rungs(stub: _StubServer, budget_clock: _BudgetClock, name: str, operation: str) -> None:
    rung = _LADDER_RUNGS[name]
    stub.replies = _rung_replies(rung, operation)
    kwargs = {"provision_timeout_s": _LADDER_BUDGET_S, **dict(rung.kwargs)}
    client = SIEClient(stub.url)
    error: BaseException | None = None
    try:
        _call_sync(client, operation, **kwargs)
    except SIEError as raised:
        error = raised
    finally:
        client.close()
    _assert_rung(rung, stub, budget_clock, client.last_retry_count, error)


@pytest.mark.parametrize("operation", _LADDER_OPERATIONS)
@pytest.mark.parametrize("name", list(_LADDER_RUNGS))
async def test_async_idempotent_ladder_rungs(
    stub: _StubServer, budget_clock: _BudgetClock, name: str, operation: str
) -> None:
    rung = _LADDER_RUNGS[name]
    stub.replies = _rung_replies(rung, operation)
    kwargs = {"provision_timeout_s": _LADDER_BUDGET_S, **dict(rung.kwargs)}
    error: BaseException | None = None
    async with SIEAsyncClient(stub.url) as client:
        try:
            await _call_async(client, operation, **kwargs)
        except SIEError as raised:
            error = raised
        retries = client.last_retry_count
    _assert_rung(rung, stub, budget_clock, retries, error)


# Every response rung of the buffered generate ladder. Generation is not
# idempotent, so a 504 is terminal. A model-loading wait that would pass the end
# of the budget is clamped to it, and one final attempt follows, as in the
# other ladders.
_GENERATE_RUNGS: dict[str, _Rung] = {
    "provisioning_then_success": _Rung((_coded(503, "PROVISIONING", "7"), None), None, 2, 7.0, 1),
    "provisioning_without_waiting": _Rung(
        (_coded(503, "PROVISIONING", "7"),), ProvisioningError, 1, 0.0, 0, (("wait_for_capacity", False),)
    ),
    "provisioning_wait_ends_budget": _Rung((_coded(503, "PROVISIONING", "300"),), ProvisioningError, 2, 60.0, 1),
    "model_loading_then_success": _Rung((_coded(503, "MODEL_LOADING", "3"), None), None, 2, 3.0, 1),
    "model_loading_default_wait": _Rung((_coded(503, "MODEL_LOADING"), None), None, 2, 5.0, 1),
    "model_loading_without_waiting": _Rung(
        (_coded(503, "MODEL_LOADING", "3"), None), ModelLoadingError, 1, 0.0, 0, (("wait_for_capacity", False),)
    ),
    "model_loading_wait_ends_budget": _Rung((_coded(503, "MODEL_LOADING", "300"),), ModelLoadingError, 2, 60.0, 1),
    # A wait exactly as long as the remaining budget also ends it.
    "model_loading_wait_equals_budget": _Rung((_coded(503, "MODEL_LOADING", "60"),), ModelLoadingError, 2, 60.0, 1),
    "lora_loading_is_terminal": _Rung((_coded(503, "LORA_LOADING", "2"),), ServerError, 1, 0.0, 0),
    "resource_exhausted_then_success": _Rung((_coded(503, "RESOURCE_EXHAUSTED", "2"), None), None, 2, 2.0, 1),
    "resource_exhausted_retries_spent": _Rung(
        (_coded(503, "RESOURCE_EXHAUSTED", "2"),), ResourceExhaustedError, 2, 2.0, 1, (("max_oom_retries", 1),)
    ),
    "resource_exhausted_wait_ends_budget": _Rung(
        (_coded(503, "RESOURCE_EXHAUSTED", "90"),), ResourceExhaustedError, 2, 20.0, 1, (("provision_timeout_s", 20.0),)
    ),
    "rate_limit_then_success": _Rung((_coded(429, "RATE_LIMIT", "4"), None), None, 2, 4.0, 1),
    "rate_limit_wait_ends_budget": _Rung((_coded(429, "RATE_LIMIT", "90"),), RateLimitError, 1, 0.0, 0),
    "queue_full_then_success": _Rung((_coded(503, "QUEUE_FULL", "5"), None), None, 2, 5.0, 1),
    "gateway_timeout_is_terminal": _Rung((_coded(504, "GATEWAY_TIMEOUT", "5"),), ServerError, 1, 0.0, 0),
    "model_load_failed": _Rung((_fixture_case("model_load_failed"),), ModelLoadFailedError, 1, 0.0, 0),
    "internal_error": _Rung((_fixture_case("internal_error"),), ServerError, 1, 0.0, 0),
    "input_too_long": _Rung((_fixture_case("input_too_long"),), InputTooLongError, 1, 0.0, 0),
    "budget_spent_before_send": _Rung((None,), ProvisioningError, 0, 0.0, 0, (("provision_timeout_s", 0.0),)),
}


@pytest.mark.parametrize("name", list(_GENERATE_RUNGS))
def test_sync_generate_ladder_rungs(stub: _StubServer, budget_clock: _BudgetClock, name: str) -> None:
    rung = _GENERATE_RUNGS[name]
    stub.replies = _rung_replies(rung, "generate")
    kwargs = {"provision_timeout_s": _LADDER_BUDGET_S, **dict(rung.kwargs)}
    client = SIEClient(stub.url)
    error: BaseException | None = None
    try:
        _call_sync(client, "generate", **kwargs)
    except SIEError as raised:
        error = raised
    finally:
        client.close()
    _assert_rung(rung, stub, budget_clock, client.last_retry_count, error)


@pytest.mark.parametrize("name", list(_GENERATE_RUNGS))
async def test_async_generate_ladder_rungs(stub: _StubServer, budget_clock: _BudgetClock, name: str) -> None:
    rung = _GENERATE_RUNGS[name]
    stub.replies = _rung_replies(rung, "generate")
    kwargs = {"provision_timeout_s": _LADDER_BUDGET_S, **dict(rung.kwargs)}
    error: BaseException | None = None
    async with SIEAsyncClient(stub.url) as client:
        try:
            await _call_async(client, "generate", **kwargs)
        except SIEError as raised:
            error = raised
        retries = client.last_retry_count
    _assert_rung(rung, stub, budget_clock, retries, error)


# The messages that say why generate stopped, for the rungs that share an
# error type with another stop.
_GENERATE_MESSAGES: dict[str, tuple[tuple[_Reply, ...], type[SIEError], str]] = {
    "gateway_timeout": (
        (_coded(504, "GATEWAY_TIMEOUT", "5"),),
        ServerError,
        "Not retried because generation is non-idempotent",
    ),
    "model_loading_after_capacity_wait": (
        (_coded(503, "PROVISIONING", "300"), _coded(503, "MODEL_LOADING", "3")),
        ModelLoadingError,
        r"Model loading timeout after 60\.0s",
    ),
    "model_loading_wait_ends_budget": (
        (_coded(503, "MODEL_LOADING", "300"),),
        ModelLoadingError,
        r"Model loading timeout after 60\.0s",
    ),
}


@pytest.mark.parametrize("name", list(_GENERATE_MESSAGES))
def test_sync_generate_stop_messages(stub: _StubServer, budget_clock: _BudgetClock, name: str) -> None:
    replies, raises, match = _GENERATE_MESSAGES[name]
    stub.replies = list(replies)
    client = SIEClient(stub.url)
    try:
        with pytest.raises(raises, match=match):
            _call_sync(client, "generate", provision_timeout_s=_LADDER_BUDGET_S)
    finally:
        client.close()


@pytest.mark.parametrize("name", list(_GENERATE_MESSAGES))
async def test_async_generate_stop_messages(stub: _StubServer, budget_clock: _BudgetClock, name: str) -> None:
    replies, raises, match = _GENERATE_MESSAGES[name]
    stub.replies = list(replies)
    async with SIEAsyncClient(stub.url) as client:
        with pytest.raises(raises, match=match):
            await _call_async(client, "generate", provision_timeout_s=_LADDER_BUDGET_S)


# The last wait leaves next to nothing of the budget, and the refusals arrive
# later than an attempt capped at that rest would allow.
_REFUSED_TO_THE_END: dict[str, tuple[_Reply, type[SIEError]]] = {
    "rate_limit": (replace(_coded(429, "RATE_LIMIT", "5"), delay_s=0.1), RateLimitError),
    "rate_limit_without_retry_after": (replace(_coded(429, "RATE_LIMIT"), delay_s=0.1), RateLimitError),
    "queue_full": (replace(_coded(503, "QUEUE_FULL", "5"), delay_s=0.1), ServerError),
    "queue_full_without_retry_after": (replace(_coded(503, "QUEUE_FULL"), delay_s=0.1), ServerError),
}


@pytest.mark.parametrize("operation", ["encode", "score", "extract", "generate"])
@pytest.mark.parametrize("name", list(_REFUSED_TO_THE_END))
@pytest.mark.usefixtures("budget_clock")
async def test_the_budget_ends_with_the_last_refusal(
    stub: _StubServer, monkeypatch: pytest.MonkeyPatch, name: str, operation: str
) -> None:
    monkeypatch.setattr(shared_module, "apply_jitter", lambda delay, **_kwargs: delay * 0.9999)
    refusal, raises = _REFUSED_TO_THE_END[name]
    stub.replies = [refusal]
    with SIEClient(stub.url) as client, pytest.raises(raises) as sync_error:
        await asyncio.to_thread(_call_sync, client, operation, provision_timeout_s=5.0625)
    async with SIEAsyncClient(stub.url) as async_client:
        with pytest.raises(raises) as async_error:
            await _call_async(async_client, operation, provision_timeout_s=5.0625)
    assert type(sync_error.value) is type(async_error.value) is raises


# MODEL_LOADING and RESOURCE_EXHAUSTED through every ladder: without capacity
# waiting, with a wait longer than the budget, and with a final wait just
# under and just over 50 ms. Budgets are exact binary fractions so the
# clock sums are exact.
# encode, score and extract run the idempotent ladder, generate the buffered
# generation ladder, and the rest the stream ladder. One rule holds in all three.
_CAPACITY_OPERATIONS = ("encode", "score", "extract", "generate", "responses", "chat_completions", "stream_generate")
_NO_WAIT = (("wait_for_capacity", False),)
_BUDGET_20 = (("provision_timeout_s", 20.0),)
_BUDGET_31_MS_LEFT = (("provision_timeout_s", 60.03125),)
_BUDGET_63_MS_LEFT = (("provision_timeout_s", 60.0625),)
_PROVISION_60 = _coded(503, "PROVISIONING", "60")
# The budget clock moves only when a client sleeps, but the server answers in
# real time. These replies take longer than the 62.5 ms a capped attempt would
# allow, so a rung passes only if the attempt is not capped (see
# `uncapped_attempts`).
_SLOW_MODEL_LOADING = replace(_coded(503, "MODEL_LOADING", "3"), delay_s=0.1)
_SLOW_RESOURCE_EXHAUSTED = replace(_coded(503, "RESOURCE_EXHAUSTED", "2"), delay_s=0.1)
_ML = ModelLoadingError
_RE = ResourceExhaustedError


_CAPACITY_RUNGS: dict[str, _Rung] = {
    "model_loading_without_waiting": _Rung((_coded(503, "MODEL_LOADING", "3"), None), _ML, 1, 0.0, 0, _NO_WAIT),
    "resource_exhausted_without_waiting": _Rung(
        (_coded(503, "RESOURCE_EXHAUSTED", "2"), None), _RE, 1, 0.0, 0, _NO_WAIT
    ),
    "model_loading_wait_passes_budget": _Rung((_coded(503, "MODEL_LOADING", "300"), None), None, 2, 60.0, 1),
    "resource_exhausted_wait_passes_budget": _Rung(
        (_coded(503, "RESOURCE_EXHAUSTED", "90"), None), None, 2, 20.0, 1, _BUDGET_20
    ),
    "model_loading_final_wait_within_50ms": _Rung(
        (_PROVISION_60, _SLOW_MODEL_LOADING, None), _ML, 2, 60.0, 1, _BUDGET_31_MS_LEFT
    ),
    "model_loading_final_wait_over_50ms": _Rung(
        (_PROVISION_60, _SLOW_MODEL_LOADING, None), None, 3, 60.0625, 2, _BUDGET_63_MS_LEFT
    ),
    "resource_exhausted_final_wait_within_50ms": _Rung(
        (_PROVISION_60, _SLOW_RESOURCE_EXHAUSTED, None), _RE, 2, 60.0, 1, _BUDGET_31_MS_LEFT
    ),
    "resource_exhausted_final_wait_over_50ms": _Rung(
        (_PROVISION_60, _SLOW_RESOURCE_EXHAUSTED, None), None, 3, 60.0625, 2, _BUDGET_63_MS_LEFT
    ),
}


@pytest.fixture
def uncapped_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each attempt with the client's own timeouts.

    A client caps an attempt's socket timeouts at the remaining budget. On the
    budget clock that remainder is a few milliseconds of real time, which a
    busy machine can miss. These rungs test the capacity decision, and
    `test_timeout.py` tests the cap.
    """
    for module in (sync_module, async_module):
        monkeypatch.setattr(module, "attempt_timeout_cap", lambda _remaining, **_kwargs: math.inf)


@pytest.mark.parametrize("operation", _CAPACITY_OPERATIONS)
@pytest.mark.parametrize("name", list(_CAPACITY_RUNGS))
@pytest.mark.usefixtures("uncapped_attempts")
def test_sync_capacity_rule(stub: _StubServer, budget_clock: _BudgetClock, name: str, operation: str) -> None:
    rung = _CAPACITY_RUNGS[name]
    stub.replies = _rung_replies(rung, operation)
    kwargs = {"provision_timeout_s": _LADDER_BUDGET_S, **dict(rung.kwargs)}
    client = SIEClient(stub.url)
    error: BaseException | None = None
    try:
        _call_sync(client, operation, **kwargs)
    except SIEError as raised:
        error = raised
    finally:
        client.close()
    _assert_rung(rung, stub, budget_clock, client.last_retry_count, error)


@pytest.mark.parametrize("operation", _CAPACITY_OPERATIONS)
@pytest.mark.parametrize("name", list(_CAPACITY_RUNGS))
@pytest.mark.usefixtures("uncapped_attempts")
async def test_async_capacity_rule(stub: _StubServer, budget_clock: _BudgetClock, name: str, operation: str) -> None:
    rung = _CAPACITY_RUNGS[name]
    stub.replies = _rung_replies(rung, operation)
    kwargs = {"provision_timeout_s": _LADDER_BUDGET_S, **dict(rung.kwargs)}
    error: BaseException | None = None
    async with SIEAsyncClient(stub.url) as client:
        try:
            await _call_async(client, operation, **kwargs)
        except SIEError as raised:
            error = raised
        retries = client.last_retry_count
    _assert_rung(rung, stub, budget_clock, retries, error)


# A capacity wait that reaches the end of the budget is followed by one final
# POST. If the server accepts it and answers with a continuation, the result is
# fetched with GET, never by sending the POST again, and never dropped.
_CONTINUATION = _Reply(303, b"", {"Location": "/v1/result?__modal_attempt_token=t1"})
_BUDGET_ENDING_WAITS = {
    "model_loading": _coded(503, "MODEL_LOADING", "300"),
    "resource_exhausted": _coded(503, "RESOURCE_EXHAUSTED", "90"),
    "provisioning": _coded(503, "PROVISIONING", "300"),
}
_CONTINUED_OPERATIONS = ("encode", "score", "extract", "generate", "responses", "chat_completions")
_FINAL_ATTEMPT_BUDGET_S = 20.0


@pytest.mark.parametrize("operation", _CONTINUED_OPERATIONS)
@pytest.mark.parametrize("wait", list(_BUDGET_ENDING_WAITS))
def test_sync_final_attempt_follows_its_continuation(
    stub: _StubServer, budget_clock: _BudgetClock, wait: str, operation: str
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS[wait], _CONTINUATION, _success(operation)]
    with SIEClient(stub.url) as client:
        _call_sync(client, operation, provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
        retries = client.last_retry_count
    assert stub.methods == ["POST", "POST", "GET"]
    assert stub.paths[2] == "/v1/result?__modal_attempt_token=t1"
    assert (budget_clock.now, retries) == (_FINAL_ATTEMPT_BUDGET_S, 1)


@pytest.mark.parametrize("operation", _CONTINUED_OPERATIONS)
@pytest.mark.parametrize("wait", list(_BUDGET_ENDING_WAITS))
async def test_async_final_attempt_follows_its_continuation(
    stub: _StubServer, budget_clock: _BudgetClock, wait: str, operation: str
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS[wait], _CONTINUATION, _success(operation)]
    async with SIEAsyncClient(stub.url) as client:
        await _call_async(client, operation, provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
        retries = client.last_retry_count
    assert stub.methods == ["POST", "POST", "GET"]
    assert stub.paths[2] == "/v1/result?__modal_attempt_token=t1"
    assert (budget_clock.now, retries) == (_FINAL_ATTEMPT_BUDGET_S, 1)


def _run_sync(
    stub: _StubServer, operation: str, client_kwargs: dict[str, Any] | None = None, **kwargs: Any
) -> SIEError | None:
    with SIEClient(stub.url, **(client_kwargs or {})) as client:
        try:
            _call_sync(client, operation, **kwargs)
        except SIEError as raised:
            return raised
    return None


async def _run_async(
    stub: _StubServer, operation: str, client_kwargs: dict[str, Any] | None = None, **kwargs: Any
) -> SIEError | None:
    async with SIEAsyncClient(stub.url, **(client_kwargs or {})) as client:
        try:
            await _call_async(client, operation, **kwargs)
        except SIEError as raised:
            return raised
    return None


def _model_load_failed() -> _Reply:
    body = {"detail": {"code": "MODEL_LOAD_FAILED", "message": "gated", "error_class": "GATED", "permanent": True}}
    return _Reply(502, json.dumps(body).encode(), dict(_JSON_HEADERS))


# A response that came back through a continuation answers a request the
# server already accepted. For generate, responses and chat_completions, which
# are not idempotent, an error in it is final: the SDK raises its typed error
# and never sends the POST again, which could run the request twice.
_NON_IDEMPOTENT_CONTINUED = ("generate", "responses", "chat_completions")
_ACCEPTED_REFUSALS: dict[str, tuple[_Reply, type[SIEError]]] = {
    "provisioning": (_coded(503, "PROVISIONING", "1"), ProvisioningError),
    "queue_full": (_coded(503, "QUEUE_FULL", "1"), ServerError),
    "rate_limit": (_coded(429, "RATE_LIMIT", "1"), RateLimitError),
    "model_loading": (_coded(503, "MODEL_LOADING", "1"), ModelLoadingError),
    "resource_exhausted": (_coded(503, "RESOURCE_EXHAUSTED", "1"), ResourceExhaustedError),
    "gateway_timeout": (_coded(504, "GATEWAY_TIMEOUT", "1"), ServerError),
    "lora_loading": (_lora_loading(), ServerError),
    "model_load_failed": (_model_load_failed(), ModelLoadFailedError),
}


@pytest.mark.parametrize("operation", _NON_IDEMPOTENT_CONTINUED)
@pytest.mark.parametrize("refusal", list(_ACCEPTED_REFUSALS))
def test_sync_refusal_after_a_continuation_is_not_sent_again(
    stub: _StubServer, budget_clock: _BudgetClock, refusal: str, operation: str
) -> None:
    reply, raises = _ACCEPTED_REFUSALS[refusal]
    stub.replies = [_CONTINUATION, reply, _success(operation)]
    error = _run_sync(stub, operation, provision_timeout_s=_LADDER_BUDGET_S)
    assert type(error) is raises
    assert (stub.methods, budget_clock.now) == (["POST", "GET"], 0.0)


@pytest.mark.parametrize("operation", _NON_IDEMPOTENT_CONTINUED)
@pytest.mark.parametrize("refusal", list(_ACCEPTED_REFUSALS))
async def test_async_refusal_after_a_continuation_is_not_sent_again(
    stub: _StubServer, budget_clock: _BudgetClock, refusal: str, operation: str
) -> None:
    reply, raises = _ACCEPTED_REFUSALS[refusal]
    stub.replies = [_CONTINUATION, reply, _success(operation)]
    error = await _run_async(stub, operation, provision_timeout_s=_LADDER_BUDGET_S)
    assert type(error) is raises
    assert (stub.methods, budget_clock.now) == (["POST", "GET"], 0.0)


# encode, score and extract are idempotent, so a refusal that came back through
# a continuation follows their usual rule and the request is sent again. A
# failed model load is still raised at once.
_IDEMPOTENT_RETRIED = {
    "provisioning": _coded(503, "PROVISIONING", "1"),
    "gateway_timeout": _coded(504, "GATEWAY_TIMEOUT", "1"),
    "lora_loading": _lora_loading(),
}


@pytest.mark.parametrize("operation", _IDEMPOTENT_OPERATIONS)
@pytest.mark.parametrize("refusal", list(_IDEMPOTENT_RETRIED))
def test_sync_idempotent_call_is_sent_again_after_a_continued_refusal(
    stub: _StubServer, budget_clock: _BudgetClock, refusal: str, operation: str
) -> None:
    stub.replies = [_CONTINUATION, _IDEMPOTENT_RETRIED[refusal], _success(operation)]
    error = _run_sync(stub, operation, provision_timeout_s=_LADDER_BUDGET_S, options={"lora": "adapter-a"})
    assert error is None
    assert stub.methods == ["POST", "GET", "POST"]


@pytest.mark.parametrize("operation", _IDEMPOTENT_OPERATIONS)
@pytest.mark.parametrize("refusal", list(_IDEMPOTENT_RETRIED))
async def test_async_idempotent_call_is_sent_again_after_a_continued_refusal(
    stub: _StubServer, budget_clock: _BudgetClock, refusal: str, operation: str
) -> None:
    stub.replies = [_CONTINUATION, _IDEMPOTENT_RETRIED[refusal], _success(operation)]
    error = await _run_async(stub, operation, provision_timeout_s=_LADDER_BUDGET_S, options={"lora": "adapter-a"})
    assert error is None
    assert stub.methods == ["POST", "GET", "POST"]


@pytest.mark.parametrize("operation", _IDEMPOTENT_OPERATIONS)
def test_sync_idempotent_call_raises_a_continued_model_load_failure(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_CONTINUATION, _model_load_failed(), _success(operation)]
    error = _run_sync(stub, operation, provision_timeout_s=_LADDER_BUDGET_S)
    assert type(error) is ModelLoadFailedError
    assert stub.methods == ["POST", "GET"]


@pytest.mark.parametrize("operation", _IDEMPOTENT_OPERATIONS)
async def test_async_idempotent_call_raises_a_continued_model_load_failure(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_CONTINUATION, _model_load_failed(), _success(operation)]
    error = await _run_async(stub, operation, provision_timeout_s=_LADDER_BUDGET_S)
    assert type(error) is ModelLoadFailedError
    assert stub.methods == ["POST", "GET"]


# The error raised for a continued refusal carries what the ladder's own error
# carries: the GPU on ProvisioningError, and the retries already made on
# ResourceExhaustedError.
def test_sync_continued_refusal_keeps_gpu_and_retries(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_CONTINUATION, _coded(503, "PROVISIONING", "1")]
    error = _run_sync(stub, "generate", provision_timeout_s=_LADDER_BUDGET_S, gpu="l4")
    assert isinstance(error, ProvisioningError)
    assert error.gpu == "l4"
    stub.methods.clear()
    stub.replies = [_coded(503, "RESOURCE_EXHAUSTED", "1"), _CONTINUATION, _coded(503, "RESOURCE_EXHAUSTED", "1")]
    error = _run_sync(stub, "generate", provision_timeout_s=_LADDER_BUDGET_S)
    assert isinstance(error, ResourceExhaustedError)
    assert error.retries == 1
    assert stub.methods == ["POST", "POST", "GET"]


async def test_async_continued_refusal_keeps_gpu_and_retries(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_CONTINUATION, _coded(503, "PROVISIONING", "1")]
    error = await _run_async(stub, "generate", provision_timeout_s=_LADDER_BUDGET_S, gpu="l4")
    assert isinstance(error, ProvisioningError)
    assert error.gpu == "l4"
    stub.methods.clear()
    stub.replies = [_coded(503, "RESOURCE_EXHAUSTED", "1"), _CONTINUATION, _coded(503, "RESOURCE_EXHAUSTED", "1")]
    error = await _run_async(stub, "generate", provision_timeout_s=_LADDER_BUDGET_S)
    assert isinstance(error, ResourceExhaustedError)
    assert error.retries == 1
    assert stub.methods == ["POST", "POST", "GET"]


# extract names the model in InputTooLongError, also when the answer came back
# through a continuation.
def test_sync_continued_input_too_long_names_the_model(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_CONTINUATION, _coded(400, "INPUT_TOO_LONG")]
    error = _run_sync(stub, "extract", provision_timeout_s=_LADDER_BUDGET_S)
    assert isinstance(error, InputTooLongError)
    assert error.model == "m"


async def test_async_continued_input_too_long_names_the_model(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_CONTINUATION, _coded(400, "INPUT_TOO_LONG")]
    error = await _run_async(stub, "extract", provision_timeout_s=_LADDER_BUDGET_S)
    assert isinstance(error, InputTooLongError)
    assert error.model == "m"


# responses and chat_completions name the model in InputTooLongError too, and
# so does generate, when the answer came back through a continuation. The
# OpenAI-compatible routes carry the code only in X-SIE-Error-Code.
def _openai_input_too_long() -> _Reply:
    """The OpenAI-compatible routes' form: the SIE code only in the header."""
    body = {"error": {"code": "context_length_exceeded", "message": "too long", "type": "invalid_request_error"}}
    return _Reply(400, json.dumps(body).encode(), {**_JSON_HEADERS, "X-SIE-Error-Code": "INPUT_TOO_LONG"})


_INPUT_TOO_LONG_FORMS: dict[str, Callable[[], _Reply]] = {
    "body_code": lambda: _coded(400, "INPUT_TOO_LONG"),
    "header_code": _openai_input_too_long,
}


@pytest.mark.parametrize("operation", _NON_IDEMPOTENT_CONTINUED)
@pytest.mark.parametrize("form", list(_INPUT_TOO_LONG_FORMS))
def test_sync_continued_input_too_long_names_the_model_without_resending(
    stub: _StubServer, budget_clock: _BudgetClock, form: str, operation: str
) -> None:
    stub.replies = [_CONTINUATION, _INPUT_TOO_LONG_FORMS[form](), _success(operation)]
    error = _run_sync(stub, operation, provision_timeout_s=_LADDER_BUDGET_S)
    assert isinstance(error, InputTooLongError)
    assert error.model == "m"
    assert stub.methods == ["POST", "GET"]


@pytest.mark.parametrize("operation", _NON_IDEMPOTENT_CONTINUED)
@pytest.mark.parametrize("form", list(_INPUT_TOO_LONG_FORMS))
async def test_async_continued_input_too_long_names_the_model_without_resending(
    stub: _StubServer, budget_clock: _BudgetClock, form: str, operation: str
) -> None:
    stub.replies = [_CONTINUATION, _INPUT_TOO_LONG_FORMS[form](), _success(operation)]
    error = await _run_async(stub, operation, provision_timeout_s=_LADDER_BUDGET_S)
    assert isinstance(error, InputTooLongError)
    assert error.model == "m"
    assert stub.methods == ["POST", "GET"]


# An error on the last allowed hop is raised like one on the first.
def test_sync_refusal_on_the_last_hop_is_raised(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_CONTINUATION] * MODAL_CONTINUATION_MAX_HOPS + [
        _coded(503, "PROVISIONING", "1"),
        _success("generate"),
    ]
    error = _run_sync(stub, "generate", provision_timeout_s=_LADDER_BUDGET_S)
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST"] + ["GET"] * MODAL_CONTINUATION_MAX_HOPS


async def test_async_refusal_on_the_last_hop_is_raised(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_CONTINUATION] * MODAL_CONTINUATION_MAX_HOPS + [
        _coded(503, "PROVISIONING", "1"),
        _success("generate"),
    ]
    error = await _run_async(stub, "generate", provision_timeout_s=_LADDER_BUDGET_S)
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST"] + ["GET"] * MODAL_CONTINUATION_MAX_HOPS


# A refusal through the continuation of the final attempt, after a wait that
# ended the budget, is raised too.
def test_sync_refusal_after_the_final_attempt_continues_is_raised(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [
        _BUDGET_ENDING_WAITS["model_loading"],
        _CONTINUATION,
        _coded(503, "PROVISIONING", "1"),
        _success("generate"),
    ]
    error = _run_sync(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert type(error) is ProvisioningError
    assert (stub.methods, budget_clock.now) == (["POST", "POST", "GET"], _FINAL_ATTEMPT_BUDGET_S)


async def test_async_refusal_after_the_final_attempt_continues_is_raised(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [
        _BUDGET_ENDING_WAITS["model_loading"],
        _CONTINUATION,
        _coded(503, "PROVISIONING", "1"),
        _success("generate"),
    ]
    error = await _run_async(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert type(error) is ProvisioningError
    assert (stub.methods, budget_clock.now) == (["POST", "POST", "GET"], _FINAL_ATTEMPT_BUDGET_S)


# Once the budget is spent, continuation fetches together get one client read
# timeout, not one each. Here each fetch takes 10 s of a 40 s read timeout, so
# the fifth would start at the end of that allowance and is not sent.
_READ_TIMEOUT_S = 40.0


def _advance_on_get(clock: _BudgetClock, seconds: float) -> Callable[[str], None]:
    def advance(method: str) -> None:
        if method == "GET":
            clock.sleep(seconds)

    return advance


def test_sync_continuations_after_the_budget_share_one_read_timeout(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION]
    stub.on_request = _advance_on_get(budget_clock, 10.0)
    with SIEClient(stub.url, read_timeout_s=_READ_TIMEOUT_S) as client, pytest.raises(ProvisioningError):
        _call_sync(client, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert stub.methods == ["POST", "POST", "GET", "GET", "GET", "GET"]


async def test_async_continuations_after_the_budget_share_one_read_timeout(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION]
    stub.on_request = _advance_on_get(budget_clock, 10.0)
    async with SIEAsyncClient(stub.url, read_timeout_s=_READ_TIMEOUT_S) as client:
        with pytest.raises(ProvisioningError):
            await _call_async(client, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert stub.methods == ["POST", "POST", "GET", "GET", "GET", "GET"]


def _advance_per_request(clock: _BudgetClock, seconds: list[float]) -> Callable[[str], None]:
    """Move the budget clock by the next amount on each request, then by 0."""
    pending = list(seconds)

    def advance(_method: str) -> None:
        clock.sleep(pending.pop(0) if pending else 0.0)

    return advance


# The final attempt's result may take as long as the call's own read timeout.
# With read_timeout_s=600, a 303 after 150 s and a result fetch of 150 s more
# still return the result.
def test_sync_final_attempt_result_waits_for_the_calls_read_timeout(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_coded(503, "MODEL_LOADING", "300"), _CONTINUATION, _CONTINUATION, _success("generate")]
    stub.on_request = _advance_per_request(budget_clock, [0.0, 150.0, 150.0, 150.0])
    error = _run_sync(stub, "generate", provision_timeout_s=60.0, read_timeout_s=600.0)
    assert error is None
    assert (stub.methods, budget_clock.now) == (["POST", "POST", "GET", "GET"], 510.0)


async def test_async_final_attempt_result_waits_for_the_calls_read_timeout(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_coded(503, "MODEL_LOADING", "300"), _CONTINUATION, _CONTINUATION, _success("generate")]
    stub.on_request = _advance_per_request(budget_clock, [0.0, 150.0, 150.0, 150.0])
    error = await _run_async(stub, "generate", provision_timeout_s=60.0, read_timeout_s=600.0)
    assert error is None
    assert (stub.methods, budget_clock.now) == (["POST", "POST", "GET", "GET"], 510.0)


# The deadline is the end of the budget plus the read timeout: 20 + 40 s. The
# first fetch leaves 0.5 s of it. The second is held 1 s of real time while
# 0.6 s of budget clock pass, so the deadline ends during that fetch. That
# raises ProvisioningError, as when it ends between fetches.
def test_sync_deadline_ending_during_a_fetch_raises_provisioning_error(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [
        _BUDGET_ENDING_WAITS["model_loading"],
        _CONTINUATION,
        _CONTINUATION,
        replace(_success("generate"), delay_s=1.0),
    ]
    stub.on_request = _advance_per_request(budget_clock, [0.0, 0.0, 39.5, 0.6])
    error = _run_sync(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=_READ_TIMEOUT_S)
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST", "POST", "GET", "GET"]


async def test_async_deadline_ending_during_a_fetch_raises_provisioning_error(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [
        _BUDGET_ENDING_WAITS["model_loading"],
        _CONTINUATION,
        _CONTINUATION,
        replace(_success("generate"), delay_s=1.0),
    ]
    stub.on_request = _advance_per_request(budget_clock, [0.0, 0.0, 39.5, 0.6])
    error = await _run_async(
        stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=_READ_TIMEOUT_S
    )
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST", "POST", "GET", "GET"]


# Before any capacity wait, fetches are capped by the budget. A fetch the end
# of the budget cuts short raises ProvisioningError too.
def test_sync_budget_ending_during_a_fetch_raises_provisioning_error(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_CONTINUATION, replace(_success("generate"), delay_s=1.0)]
    stub.on_request = _advance_per_request(budget_clock, [_FINAL_ATTEMPT_BUDGET_S - 0.5, 0.6])
    error = _run_sync(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST", "GET"]


async def test_async_budget_ending_during_a_fetch_raises_provisioning_error(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_CONTINUATION, replace(_success("generate"), delay_s=1.0)]
    stub.on_request = _advance_per_request(budget_clock, [_FINAL_ATTEMPT_BUDGET_S - 0.5, 0.6])
    error = await _run_async(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST", "GET"]


# A timeout while the deadline has time left is a transport failure, not the
# deadline: here the fetch fails to connect with 0.5 s of the deadline left.
def test_sync_connect_timeout_before_the_deadline_raises_connection_error(
    stub: _StubServer, budget_clock: _BudgetClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def connect_timeout(*_args: Any, **_kwargs: Any) -> httpx.Response:
        raise httpx.ConnectTimeout("connect timed out")

    monkeypatch.setattr(httpx.Client, "get", connect_timeout)
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION]
    stub.on_request = _advance_per_request(budget_clock, [0.0, _READ_TIMEOUT_S - 0.5])
    error = _run_sync(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=_READ_TIMEOUT_S)
    assert type(error) is SIEConnectionError
    assert stub.methods == ["POST", "POST"]


async def test_async_connect_timeout_before_the_deadline_raises_connection_error(
    stub: _StubServer, budget_clock: _BudgetClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def connect_timeout(*_args: Any, **_kwargs: Any) -> Any:
        # ServerTimeoutError exists across the supported aiohttp range. Newer
        # releases raise its ConnectionTimeoutError subclass for this case.
        raise aiohttp.ServerTimeoutError("connect timed out")

    monkeypatch.setattr(aiohttp.ClientSession, "get", connect_timeout)
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION]
    stub.on_request = _advance_per_request(budget_clock, [0.0, _READ_TIMEOUT_S - 0.5])
    error = await _run_async(
        stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=_READ_TIMEOUT_S
    )
    assert type(error) is SIEConnectionError
    assert stub.methods == ["POST", "POST"]


def _record_post_timeouts(monkeypatch: pytest.MonkeyPatch) -> list[aiohttp.ClientTimeout | None]:
    """Record the aiohttp timeout each async POST is sent with."""
    recorded: list[aiohttp.ClientTimeout | None] = []
    post = aiohttp.ClientSession.post

    def record(self: aiohttp.ClientSession, url: Any, **kwargs: Any) -> Any:
        recorded.append(kwargs.get("timeout"))
        return post(self, url, **kwargs)

    monkeypatch.setattr(aiohttp.ClientSession, "post", record)
    return recorded


class _SlowSlot:
    """A concurrency slot that is slow to get once ``after`` requests were sent.

    Getting it then takes ``clock_s`` of budget clock, and the slot stays held
    elsewhere for ``hold_s`` seconds of real time.
    """

    def __init__(
        self, stub: _StubServer, clock: _BudgetClock, *, after: int, clock_s: float = 0.0, hold_s: float = 0.0
    ) -> None:
        self._stub, self._clock, self._after = stub, clock, after
        self._clock_s, self._hold_s = clock_s, hold_s

    async def acquire(self) -> bool:
        if len(self._stub.methods) == self._after:
            self._clock.sleep(self._clock_s)
            await asyncio.sleep(self._hold_s)
        return True

    def release(self) -> None:
        return None

    async def __aenter__(self) -> None:
        await self.acquire()

    async def __aexit__(self, *_exc: object) -> None:
        self.release()


# A fetch that waits for a concurrency slot checks the deadline once it has the
# slot. Here the slot frees 45 s after the final POST, past the 40 s deadline.
async def test_async_fetch_after_a_slot_wait_checks_the_deadline(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION, _success("generate")]
    async with SIEAsyncClient(stub.url, max_concurrency=1) as client:
        client._semaphore = _SlowSlot(stub, budget_clock, after=2, clock_s=45.0)  # type: ignore[assignment]
        with pytest.raises(ProvisioningError):
            await _call_async(
                client, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=_READ_TIMEOUT_S
            )
    assert stub.methods == ["POST", "POST"]


# A final POST can wait for its concurrency slot after the call measured the
# budget. Here it waits 30 s of a 35 s connect timeout and is sent at 50 s,
# and its 303 comes at 85 s. The deadline counts from that 303, so the result
# is still fetched. aiohttp's own limit for the POST, in real time, still
# leaves a whole read timeout after the slot wait.
@pytest.mark.parametrize("operation", _NON_IDEMPOTENT_CONTINUED)
async def test_async_final_post_after_a_slot_wait_still_fetches_its_result(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION, _success(operation)]
    stub.on_request = _advance_per_request(budget_clock, [0.0, 35.0])
    limits = _record_post_timeouts(monkeypatch)
    async with SIEAsyncClient(stub.url, max_concurrency=1, connect_timeout_s=35.0) as client:
        client._semaphore = _SlowSlot(stub, budget_clock, after=1, clock_s=30.0)  # type: ignore[assignment]
        await _call_async(
            client, operation, provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=_READ_TIMEOUT_S
        )
    assert (stub.methods, budget_clock.now) == (["POST", "POST", "GET"], 85.0)
    final_post = limits[-1]
    assert final_post is not None
    assert final_post.total is not None
    assert final_post.total >= _READ_TIMEOUT_S


# A slot held elsewhere is waited for only until the deadline. The final
# POST's 303 sets the deadline 40 s later, and the first fetch takes all but
# 50 ms of it. The slot for the second fetch stays held for 2 s of real time.
async def test_async_slot_wait_stops_at_the_deadline(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION, _CONTINUATION, _success("generate")]
    stub.on_request = _advance_per_request(budget_clock, [0.0, 0.0, _READ_TIMEOUT_S - 0.05])
    async with SIEAsyncClient(stub.url, max_concurrency=1) as client:
        client._semaphore = _SlowSlot(stub, budget_clock, after=3, hold_s=2.0)  # type: ignore[assignment]
        started = time.perf_counter()
        with pytest.raises(ProvisioningError):
            await _call_async(
                client, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=_READ_TIMEOUT_S
            )
        waited = time.perf_counter() - started
    assert stub.methods == ["POST", "POST", "GET"]
    assert waited < 1.0


# The server answers a request still running after 150 s with a 303 to its
# result, counted from when it received the request. The client counts its read
# timeout from when it sent the request, so that 303 reaches it a little after
# 150 s, and a result fetch that runs as long is redirected the same way. With
# the default timeouts the client must still be waiting then. These tests run
# 100 times faster: the default read timeout and the server's redirect point
# are scaled down alike, and each 303 comes 50 ms after the redirect point.
_SERVER_REDIRECT_AFTER_S = 150.0
_TIME_SCALE = 100.0
_LATE_REDIRECT = replace(_CONTINUATION, delay_s=_SERVER_REDIRECT_AFTER_S / _TIME_SCALE + 0.05)
_LONG_OPERATIONS = ("generate", "responses", "chat_completions")


@pytest.fixture
def scaled_default_read_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shared_module, "DEFAULT_READ_TIMEOUT_S", DEFAULT_READ_TIMEOUT_S / _TIME_SCALE)


def test_default_read_timeout_outlasts_the_server_redirect() -> None:
    assert DEFAULT_READ_TIMEOUT_S >= _SERVER_REDIRECT_AFTER_S + 15.0


@pytest.mark.usefixtures("scaled_default_read_timeout")
@pytest.mark.parametrize("redirects", [1, 2])
@pytest.mark.parametrize("operation", _LONG_OPERATIONS)
def test_sync_default_read_timeout_waits_for_the_server_redirect(
    stub: _StubServer, operation: str, redirects: int
) -> None:
    stub.replies = [_LATE_REDIRECT] * redirects + [_success(operation)]
    error = _run_sync(stub, operation)
    assert error is None
    assert stub.methods == ["POST"] + ["GET"] * redirects


@pytest.mark.usefixtures("scaled_default_read_timeout")
@pytest.mark.parametrize("redirects", [1, 2])
@pytest.mark.parametrize("operation", _LONG_OPERATIONS)
async def test_async_default_read_timeout_waits_for_the_server_redirect(
    stub: _StubServer, operation: str, redirects: int
) -> None:
    stub.replies = [_LATE_REDIRECT] * redirects + [_success(operation)]
    error = await _run_async(stub, operation)
    assert error is None
    assert stub.methods == ["POST"] + ["GET"] * redirects


# The final attempt's 303 comes at the server's redirect point, 150 s after its
# send, and fetching the result takes 100 s more. With the default timeouts the
# fetches get one read timeout from that 303, so the result is returned.
def test_sync_default_timeouts_fetch_the_result_after_a_late_redirect(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION, _success("generate")]
    stub.on_request = _advance_per_request(budget_clock, [0.0, _SERVER_REDIRECT_AFTER_S, 100.0])
    error = _run_sync(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert error is None
    assert (stub.methods, budget_clock.now) == (["POST", "POST", "GET"], 270.0)


async def test_async_default_timeouts_fetch_the_result_after_a_late_redirect(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION, _success("generate")]
    stub.on_request = _advance_per_request(budget_clock, [0.0, _SERVER_REDIRECT_AFTER_S, 100.0])
    error = await _run_async(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert error is None
    assert (stub.methods, budget_clock.now) == (["POST", "POST", "GET"], 270.0)


# A result that keeps redirecting cannot stretch the call. The final POST's
# 303 comes at 170 s and each fetch takes 60 s and answers 303 again. The
# fetches stop one read timeout after that first 303, at 350 s: the budget,
# the server's 150 s for the request and one read timeout for its result.
_REDIRECT_LOOP_BOUND_S = _FINAL_ATTEMPT_BUDGET_S + _SERVER_REDIRECT_AFTER_S + DEFAULT_READ_TIMEOUT_S
_REDIRECT_LOOP_FETCH_S = DEFAULT_READ_TIMEOUT_S / 3


def test_sync_repeated_redirects_stop_one_read_timeout_after_the_first(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION]
    stub.on_request = _advance_per_request(
        budget_clock, [0.0, _SERVER_REDIRECT_AFTER_S] + [_REDIRECT_LOOP_FETCH_S] * 20
    )
    error = _run_sync(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST", "POST", "GET", "GET", "GET"]
    assert budget_clock.now == _REDIRECT_LOOP_BOUND_S


async def test_async_repeated_redirects_stop_one_read_timeout_after_the_first(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION]
    stub.on_request = _advance_per_request(
        budget_clock, [0.0, _SERVER_REDIRECT_AFTER_S] + [_REDIRECT_LOOP_FETCH_S] * 20
    )
    error = await _run_async(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST", "POST", "GET", "GET", "GET"]
    assert budget_clock.now == _REDIRECT_LOOP_BOUND_S


# A final attempt sent with budget left starts the deadline only when the
# budget ends: a 3 s wait, then fetches of 7 s each against a 60 s budget and a
# 40 s read timeout. The deadline is 60 + 40 s, so fetches start at 3, 10, ...,
# 94, and the one due at 101 is not sent.
def test_sync_deadline_starts_when_the_budget_ends(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_coded(503, "MODEL_LOADING", "3"), _CONTINUATION]
    stub.on_request = _advance_on_get(budget_clock, 7.0)
    error = _run_sync(stub, "generate", provision_timeout_s=60.0, read_timeout_s=_READ_TIMEOUT_S)
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST", "POST"] + ["GET"] * 14


async def test_async_deadline_starts_when_the_budget_ends(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_coded(503, "MODEL_LOADING", "3"), _CONTINUATION]
    stub.on_request = _advance_on_get(budget_clock, 7.0)
    error = await _run_async(stub, "generate", provision_timeout_s=60.0, read_timeout_s=_READ_TIMEOUT_S)
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST", "POST"] + ["GET"] * 14


# A wait clamped to the end of the budget can wake a little early. The final
# attempt then still runs with the client's own timeouts, not the few
# milliseconds left: the success below takes 100 ms to arrive.
@pytest.mark.parametrize("operation", _CAPACITY_OPERATIONS)
@pytest.mark.parametrize("wait", list(_BUDGET_ENDING_WAITS))
def test_sync_final_attempt_after_an_early_wake_is_not_capped(
    stub: _StubServer, early_waking_clock: _BudgetClock, wait: str, operation: str
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS[wait], replace(_success(operation), delay_s=0.1)]
    with SIEClient(stub.url) as client:
        _call_sync(client, operation, provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
        retries = client.last_retry_count
    assert (len(stub.paths), early_waking_clock.now, retries) == (2, _FINAL_ATTEMPT_BUDGET_S - 0.015625, 1)


@pytest.mark.parametrize("operation", _CAPACITY_OPERATIONS)
@pytest.mark.parametrize("wait", list(_BUDGET_ENDING_WAITS))
async def test_async_final_attempt_after_an_early_wake_is_not_capped(
    stub: _StubServer, early_waking_clock: _BudgetClock, wait: str, operation: str
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS[wait], replace(_success(operation), delay_s=0.1)]
    async with SIEAsyncClient(stub.url) as client:
        await _call_async(client, operation, provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
        retries = client.last_retry_count
    assert (len(stub.paths), early_waking_clock.now, retries) == (2, _FINAL_ATTEMPT_BUDGET_S - 0.015625, 1)


_NOT_WAITING = "not waiting because wait_for_capacity is False"


def _in_band_model_loading() -> _Reply:
    chunk = {"request_id": "r", "error": {"code": "MODEL_LOADING", "message": "Model 'm' is loading"}}
    return _Reply(200, f"data: {json.dumps(chunk)}\n\n".encode(), {"Content-Type": "text/event-stream"})


def test_sync_in_band_model_loading_without_waiting_raises_at_once(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_in_band_model_loading(), _sse_reply()]
    with SIEClient(stub.url) as client, pytest.raises(ModelLoadingError, match=_NOT_WAITING):
        _call_sync(client, "stream_generate", wait_for_capacity=False, provision_timeout_s=_LADDER_BUDGET_S)
    assert (len(stub.paths), budget_clock.now) == (1, 0.0)


async def test_async_in_band_model_loading_without_waiting_raises_at_once(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_in_band_model_loading(), _sse_reply()]
    async with SIEAsyncClient(stub.url) as client:
        with pytest.raises(ModelLoadingError, match=_NOT_WAITING):
            await _call_async(client, "stream_generate", wait_for_capacity=False, provision_timeout_s=_LADDER_BUDGET_S)
    assert (len(stub.paths), budget_clock.now) == (1, 0.0)


@pytest.mark.parametrize("operation", _CAPACITY_OPERATIONS)
def test_sync_model_loading_without_waiting_carries_the_retry_hint(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_coded(503, "MODEL_LOADING", "3")]
    with SIEClient(stub.url) as client, pytest.raises(ModelLoadingError) as raised:
        _call_sync(client, operation, wait_for_capacity=False, provision_timeout_s=_LADDER_BUDGET_S)
    assert raised.value.retry_after == 3.0


@pytest.mark.parametrize("operation", _CAPACITY_OPERATIONS)
async def test_async_model_loading_without_waiting_carries_the_retry_hint(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_coded(503, "MODEL_LOADING", "3")]
    async with SIEAsyncClient(stub.url) as client:
        with pytest.raises(ModelLoadingError) as raised:
            await _call_async(client, operation, wait_for_capacity=False, provision_timeout_s=_LADDER_BUDGET_S)
    assert raised.value.retry_after == 3.0


@pytest.mark.parametrize("operation", _CAPACITY_OPERATIONS)
def test_sync_model_loading_without_waiting_says_why(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_coded(503, "MODEL_LOADING", "3")]
    with SIEClient(stub.url) as client, pytest.raises(ModelLoadingError, match=_NOT_WAITING):
        _call_sync(client, operation, wait_for_capacity=False, provision_timeout_s=_LADDER_BUDGET_S)


@pytest.mark.parametrize("operation", _CAPACITY_OPERATIONS)
async def test_async_model_loading_without_waiting_says_why(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_coded(503, "MODEL_LOADING", "3")]
    async with SIEAsyncClient(stub.url) as client:
        with pytest.raises(ModelLoadingError, match=_NOT_WAITING):
            await _call_async(client, operation, wait_for_capacity=False, provision_timeout_s=_LADDER_BUDGET_S)


# After a capacity wait the final attempt has until one read timeout past the
# end of the budget. Each test below uses a 20 s budget ended by a
# model-loading wait, so the final attempt starts at 20 s.
_SHORT_READ_S = 0.3


# The final POST waits for a concurrency slot no longer than the connect
# timeout, 0.3 s here, and is then not sent. The slot stays held elsewhere for
# 2 s.
@pytest.mark.parametrize("operation", _CONTINUED_OPERATIONS)
async def test_async_final_post_waits_for_a_slot_only_as_long_as_connecting(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _success(operation)]
    async with SIEAsyncClient(stub.url, max_concurrency=1, connect_timeout_s=_SHORT_READ_S) as client:
        client._semaphore = _SlowSlot(stub, budget_clock, after=1, hold_s=2.0)  # type: ignore[assignment]
        started = time.perf_counter()
        error: SIEError | None = None
        try:
            await _call_async(client, operation, provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, gpu="l4")
        except SIEError as raised:
            error = raised
        waited = time.perf_counter() - started
    assert type(error) is ProvisioningError
    assert error.gpu == "l4"
    assert stub.methods == ["POST"]
    assert waited < 1.0


# A slot wait does not shorten the final POST's own wait for its answer. The
# slot takes 0.9 s of a 1 s connect timeout, and the server answers the POST
# with a 303 after 0.5 s of real time, inside the 1 s read timeout. aiohttp
# times the POST in real time, so this fails if the slot wait is taken out of
# the read timeout.
async def test_async_final_post_accepted_after_a_slot_wait_has_its_303_followed(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [
        _BUDGET_ENDING_WAITS["model_loading"],
        replace(_CONTINUATION, delay_s=0.5),
        _success("generate"),
    ]
    async with SIEAsyncClient(stub.url, max_concurrency=1, connect_timeout_s=1.0) as client:
        client._semaphore = _SlowSlot(stub, budget_clock, after=1, clock_s=0.9)  # type: ignore[assignment]
        await _call_async(client, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=1.0)
    assert stub.methods == ["POST", "POST", "GET"]


# In the sync client the final POST waits for a pooled connection no longer
# than the connect timeout, 0.2 s here, not the 5 s read timeout. The only
# connection is held by another request from the end of the capacity wait.
def test_sync_final_post_waits_for_a_pooled_connection_only_as_long_as_connecting(
    stub: _StubServer, budget_clock: _BudgetClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _success("generate"), _success("generate")]
    client = SIEClient(stub.url, max_connections=1, connect_timeout_s=0.2, read_timeout_s=5.0)
    held: list[Any] = []
    wait = budget_clock.sleep

    def wait_then_hold_the_connection(seconds: float) -> None:
        wait(seconds)
        hold = client._client.stream("GET", "/held")
        hold.__enter__()
        held.append(hold)

    monkeypatch.setattr(budget_clock, "sleep", wait_then_hold_the_connection)
    started = time.perf_counter()
    try:
        with pytest.raises(SIEConnectionError):
            _call_sync(client, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
        waited = time.perf_counter() - started
    finally:
        for hold in held:
            hold.__exit__(None, None, None)
        client.close()
    assert stub.methods == ["POST", "GET"]
    assert waited < 2.0


def _trickled(reply: _Reply, clock: _BudgetClock) -> _Reply:
    """``reply`` sent a byte every 0.25 s, just inside the read timeout, while 0.3 s pass on the budget clock."""
    return replace(reply, trickle=(0.25, lambda: clock.sleep(_SHORT_READ_S)))


# A result fetched after the budget cannot be held open by a server that sends
# a byte at a time, each just inside the read timeout. The fetch stops at the
# deadline, one read timeout after the 303, and raises ProvisioningError.
def test_sync_trickled_result_stops_at_the_deadline(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION, _trickled(_success("generate"), budget_clock)]
    started = time.perf_counter()
    error = _run_sync(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=_SHORT_READ_S)
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST", "POST", "GET"]
    assert time.perf_counter() - started < 2.0


async def test_async_trickled_result_stops_at_the_deadline(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION, _trickled(_success("generate"), budget_clock)]
    started = time.perf_counter()
    error = await _run_async(
        stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=_SHORT_READ_S
    )
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST", "POST", "GET"]
    assert time.perf_counter() - started < 2.0


# The final POST's own answer cannot be trickled past its deadline either. It
# times out like any other read.
def test_sync_trickled_final_answer_stops_at_the_deadline(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _trickled(_success("generate"), budget_clock)]
    started = time.perf_counter()
    error = _run_sync(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=_SHORT_READ_S)
    assert type(error) is SIEConnectionError
    assert stub.methods == ["POST", "POST"]
    assert time.perf_counter() - started < 2.0


# In the async client the final POST's whole-request limit also leaves room
# for its connect timeout, which a wait for a pooled connection may use, so
# that is short here too.
async def test_async_trickled_final_answer_stops_at_the_deadline(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _trickled(_success("generate"), budget_clock)]
    started = time.perf_counter()
    error = await _run_async(
        stub,
        "generate",
        {"connect_timeout_s": _SHORT_READ_S},
        provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S,
        read_timeout_s=_SHORT_READ_S,
    )
    assert type(error) is SIEConnectionError
    assert stub.methods == ["POST", "POST"]
    assert time.perf_counter() - started < 2.0


# An attempt sent after a capacity wait with some of the budget left keeps the
# client's whole read timeout. The first POST takes 18.7 s of a 20 s budget
# and asks for a 1 s wait, so the next one is sent with 0.3 s left. Its answer
# comes 0.6 s later, after the end of the budget but well inside the default
# read timeout, which the call does not set.
def _late_answer_after_a_short_wait(stub: _StubServer, clock: _BudgetClock, operation: str) -> None:
    stub.replies = [_coded(503, "MODEL_LOADING", "1"), replace(_success(operation), delay_s=0.6)]
    stub.on_request = _advance_per_request(clock, [18.7, 0.6])


@pytest.mark.parametrize("operation", _CONTINUED_OPERATIONS)
def test_sync_answer_after_a_short_wait_keeps_the_read_timeout(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    _late_answer_after_a_short_wait(stub, budget_clock, operation)
    error = _run_sync(stub, operation, provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert error is None
    assert stub.methods == ["POST", "POST"]


@pytest.mark.parametrize("operation", _CONTINUED_OPERATIONS)
async def test_async_answer_after_a_short_wait_keeps_the_read_timeout(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    _late_answer_after_a_short_wait(stub, budget_clock, operation)
    error = await _run_async(stub, operation, provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S)
    assert error is None
    assert stub.methods == ["POST", "POST"]


# A final answer whose headers come late, after a wait for a pooled
# connection or a slow upload, still has one read timeout for its body. Here
# the headers come 4.9 s into a 5 s read timeout, and the body takes 1 s more.
def test_sync_final_answer_whose_headers_come_late_is_returned(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    answer = _success("generate")
    step_s = 1.0 / len(answer.body)
    stub.replies = [
        _BUDGET_ENDING_WAITS["model_loading"],
        replace(answer, trickle=(0.005, lambda: budget_clock.sleep(step_s))),
    ]
    stub.on_request = _advance_per_request(budget_clock, [0.0, 4.9])
    error = _run_sync(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=5.0)
    assert error is None
    assert stub.methods == ["POST", "POST"]


# An empty 303 that comes after the final POST's deadline still starts the
# continuation, which then has its own read timeout.
def test_sync_empty_redirect_after_the_deadline_is_followed(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION, _success("generate")]
    stub.on_request = _advance_per_request(budget_clock, [0.0, _READ_TIMEOUT_S + 1.0])
    error = _run_sync(stub, "generate", provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S, read_timeout_s=_READ_TIMEOUT_S)
    assert error is None
    assert stub.methods == ["POST", "POST", "GET"]


# Any attempt, not only the final one, has a limit on its whole answer: the
# later of the end of the budget and one read timeout after the headers, as
# the async client's total timeout gives. Here the budget is 0.5 s and the
# server sends a byte every 0.25 s while 0.3 s passes on the budget clock.
@pytest.mark.parametrize("operation", _CONTINUED_OPERATIONS)
def test_sync_trickled_first_answer_stops_after_the_budget(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_trickled(_success(operation), budget_clock)]
    started = time.perf_counter()
    error = _run_sync(stub, operation, {"read_timeout_s": _SHORT_READ_S}, provision_timeout_s=0.5)
    assert type(error) is SIEConnectionError
    assert stub.methods == ["POST"]
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize("operation", _CONTINUED_OPERATIONS)
async def test_async_trickled_first_answer_stops_after_the_budget(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_trickled(_success(operation), budget_clock)]
    started = time.perf_counter()
    error = await _run_async(stub, operation, {"read_timeout_s": _SHORT_READ_S}, provision_timeout_s=0.5)
    assert type(error) is SIEConnectionError
    assert stub.methods == ["POST"]
    assert time.perf_counter() - started < 2.0


# A streaming call yields events as they come, so its body has no limit. The
# stream here takes far longer than the budget and the read timeout together.
def test_sync_streaming_call_has_no_body_limit(stub: _StubServer, budget_clock: _BudgetClock) -> None:
    stub.replies = [replace(_success("stream_generate"), trickle=(0.002, lambda: budget_clock.sleep(1.0)))]
    error = _run_sync(stub, "stream_generate", {"read_timeout_s": _SHORT_READ_S}, provision_timeout_s=0.5)
    assert error is None


# An http_client shared by several clients gets the body hook once.
def test_sync_injected_client_gets_the_body_hook_once(stub: _StubServer) -> None:
    with httpx.Client(base_url=stub.url) as http:
        # Both clients are kept: a client that is collected closes the http_client.
        clients = [SIEClient(stub.url, http_client=http) for _ in range(2)]
        assert http.event_hooks["response"].count(sync_module._read_body_within_deadline) == 1
        assert len(clients) == 2


def _read_in_hook(response: httpx.Response) -> None:
    """A response hook of the caller's own that reads the body, as a logging hook may."""
    response.read()


def _tag_in_hook(response: httpx.Response) -> None:
    """A second response hook of the caller's own, to check their order is kept."""


# The body hook runs before the http_client's own response hooks. httpx runs
# them in order and keeps the body a hook reads, so a hook that ran first
# would read a trickled body with no limit.
def test_sync_injected_client_runs_the_body_hook_first(stub: _StubServer) -> None:
    with httpx.Client(base_url=stub.url, event_hooks={"response": [_read_in_hook, _tag_in_hook]}) as http:
        client = SIEClient(stub.url, http_client=http)
        assert http.event_hooks["response"] == [sync_module._read_body_within_deadline, _read_in_hook, _tag_in_hook]
        assert client is not None


@pytest.mark.parametrize("operation", _CONTINUED_OPERATIONS)
def test_sync_injected_client_with_a_reading_hook_stops_after_the_budget(
    stub: _StubServer, budget_clock: _BudgetClock, operation: str
) -> None:
    stub.replies = [_trickled(_success(operation), budget_clock)]
    started = time.perf_counter()
    with httpx.Client(
        base_url=stub.url, timeout=httpx.Timeout(_SHORT_READ_S), event_hooks={"response": [_read_in_hook]}
    ) as http:
        error = _run_sync(
            stub, operation, {"http_client": http, "read_timeout_s": _SHORT_READ_S}, provision_timeout_s=0.5
        )
    assert type(error) is SIEConnectionError
    assert stub.methods == ["POST"]
    assert time.perf_counter() - started < 2.0


def test_sync_injected_client_with_a_reading_hook_stops_the_result_at_the_deadline(
    stub: _StubServer, budget_clock: _BudgetClock
) -> None:
    stub.replies = [_BUDGET_ENDING_WAITS["model_loading"], _CONTINUATION, _trickled(_success("generate"), budget_clock)]
    started = time.perf_counter()
    with httpx.Client(
        base_url=stub.url, timeout=httpx.Timeout(_SHORT_READ_S), event_hooks={"response": [_read_in_hook]}
    ) as http:
        error = _run_sync(
            stub,
            "generate",
            {"http_client": http, "read_timeout_s": _SHORT_READ_S},
            provision_timeout_s=_FINAL_ATTEMPT_BUDGET_S,
        )
    assert type(error) is ProvisioningError
    assert stub.methods == ["POST", "POST", "GET"]
    assert time.perf_counter() - started < 2.0
