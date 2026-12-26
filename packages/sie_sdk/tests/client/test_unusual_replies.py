"""Both clients against a server whose connections and replies are not the usual ones.

A small TCP server plays one scripted reply per request, so that a lost
connection, a cut body, a redirect or another service's JSON reaches the
clients through their real transports. Every case runs in both clients.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import socketserver
import ssl
import struct
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import MagicMock

import aiohttp
import httpx
import msgpack
import numpy as np
import pytest
from sie_sdk import (
    IncompleteBatchError,
    PoolError,
    ProvisioningError,
    RequestError,
    ServerError,
    SIEAsyncClient,
    SIEClient,
    SIEConnectionError,
    SIEError,
)
from sie_sdk.client import async_ as async_module
from sie_sdk.client import sync as sync_module
from sie_sdk.client._shared import MODAL_CONTINUATION_MAX_HOPS, is_transient_poll_error

# Actions a script can hold instead of a reply: close the connection without an
# answer, or reset it.
_CLOSE = "close"
_RESET = "reset"

_CLIENTS = ("sync", "async")
_JSON = {"Content-Type": "application/json"}
_MSGPACK = {"Content-Type": "application/msgpack"}


def _http(status: int, body: bytes = b"", headers: dict[str, str] | None = None, *, missing: int = 0) -> bytes:
    """One HTTP reply. ``missing`` declares that many bytes more than the body holds, so it arrives cut."""
    fields = {"Content-Length": str(len(body) + missing), **(headers or {})}
    if missing:
        fields["Connection"] = "close"
    head = "".join(f"{name}: {value}\r\n" for name, value in fields.items())
    return f"HTTP/1.1 {status} X\r\n{head}\r\n".encode() + body


def _json(body: Any, status: int = 200, headers: dict[str, str] | None = None) -> bytes:
    return _http(status, json.dumps(body).encode(), {**_JSON, **(headers or {})})


def _packed(body: Any) -> bytes:
    return _http(200, msgpack.packb(body, use_bin_type=True), _MSGPACK)


class _ScriptedServer:
    """Plays one scripted step per request and repeats the last one."""

    def __init__(self) -> None:
        self.script: list[Any] = []
        self.requests: list[tuple[str, str, bytes]] = []
        self._lock = threading.Lock()
        server = self

        class _Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                try:
                    while self._answer():
                        pass
                except OSError:
                    return

            def _answer(self) -> bool:
                request_line = self.rfile.readline().decode().split()
                if not request_line:
                    return False
                length = 0
                while (line := self.rfile.readline()) not in (b"\r\n", b""):
                    name, _, value = line.decode().partition(":")
                    if name.lower() == "content-length":
                        length = int(value)
                body = self.rfile.read(length)
                step = server._next((request_line[0], request_line[1], body))
                if step == _CLOSE:
                    return False
                if step == _RESET:
                    self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    self.connection.close()
                    return False
                for piece in [step] if isinstance(step, bytes) else step:
                    if isinstance(piece, float):
                        time.sleep(piece)
                    elif callable(piece):
                        piece()
                    else:
                        self.wfile.write(piece)
                        self.wfile.flush()
                return isinstance(step, bytes) and b"Connection: close" not in step

        class _Server(socketserver.ThreadingTCPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._server = _Server(("127.0.0.1", 0), _Handler)
        threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def _next(self, request: tuple[str, str, bytes]) -> Any:
        with self._lock:
            self.requests.append(request)
            return self.script.pop(0) if len(self.script) > 1 else self.script[0]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def server() -> Iterator[_ScriptedServer]:
    scripted = _ScriptedServer()
    try:
        yield scripted
    finally:
        scripted.close()


class _SleepLog:
    """Stands in for ``time`` or ``asyncio`` in a client module: every sleep returns at once and is recorded."""

    def __init__(self, module: Any, slept: list[float]) -> None:
        self._module = module
        self._slept = slept

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)

    def sleep(self, seconds: float) -> Any:
        self._slept.append(seconds)
        return None if self._module is time else asyncio.sleep(0)


@pytest.fixture
def slept(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    log: list[float] = []
    monkeypatch.setattr(sync_module, "time", _SleepLog(time, log))
    monkeypatch.setattr(async_module, "asyncio", _SleepLog(asyncio, log))
    return log


def _run(client: str, url: str, call: Callable[[Any], Any], **options: Any) -> Any:
    """The result of ``call`` on one of the two clients."""
    if client == "sync":
        with SIEClient(url, **options) as sync_client:
            return call(sync_client)

    async def run() -> Any:
        async with SIEAsyncClient(url, **options) as async_client:
            return await call(async_client)

    return asyncio.run(run())


def _stream(client: str, url: str, **options: Any) -> list[Any]:
    """The chunks of one ``stream_generate`` call."""
    timeouts = {name: options.pop(name) for name in ("timeout_s",) if name in options}
    if client == "sync":
        with SIEClient(url, **timeouts) as sync_client:
            return list(sync_client.stream_generate("m", "p", max_new_tokens=8, **options))

    async def run() -> list[Any]:
        async with SIEAsyncClient(url, **timeouts) as async_client:
            return [c async for c in async_client.stream_generate("m", "p", max_new_tokens=8, **options)]

    return asyncio.run(run())


_ENCODED = {"model": "m", "items": [{"dense": {"dims": 1, "values": np.zeros(1, dtype=np.float32)}}]}
_SCORED = {"model": "m", "scores": [{"item_id": "a", "score": 0.5, "rank": 0}]}
_IDEMPOTENT: dict[str, tuple[Callable[[Any], Any], bytes]] = {
    "encode": (lambda c: c.encode("m", {"text": "a"}), _packed(_ENCODED)),
    "score": (lambda c: c.score("m", {"text": "q"}, [{"text": "a"}]), _packed(_SCORED)),
    "extract": (lambda c: c.extract("m", {"text": "a"}, labels=["x"]), _packed({"model": "m", "items": [{}]})),
    "decisions": (
        lambda c: c.decisions("m", "a", questions=[{"type": "predicate", "name": "spam"}]),
        _json({"model": "m", "answers": [{"type": "predicate", "name": "spam", "probability": 0.5}]}),
    ),
}


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_a_stream_line_ends_only_at_a_line_break(server: _ScriptedServer, client: str, separator: str) -> None:
    text = f"one{separator}two"
    event = json.dumps({"text": text}, ensure_ascii=False)
    server.script = [_http(200, f"data: {event}\n\ndata: [DONE]\n\n".encode(), {"Content-Type": "text/event-stream"})]
    assert [chunk["text"] for chunk in _stream(client, server.url)] == [text]


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("line_end", ["\n", "\r\n", "\r"])
def test_a_stream_may_start_with_a_byte_order_mark_and_hold_empty_data(
    server: _ScriptedServer, client: str, line_end: str
) -> None:
    lines = ['\ufeffdata: {"text": "a"}', "", "data:", "", 'data: {"text": "b"}', "", "data: [DONE]", "", ""]
    server.script = [_http(200, line_end.join(lines).encode(), {"Content-Type": "text/event-stream"})]
    assert [chunk["text"] for chunk in _stream(client, server.url)] == ["a", "b"]


@pytest.mark.parametrize("client", _CLIENTS)
def test_a_text_error_in_a_stream_raises(server: _ScriptedServer, client: str) -> None:
    body = b'data: {"error": "out of capacity"}\n\ndata: [DONE]\n\n'
    server.script = [_http(200, body, {"Content-Type": "text/event-stream"})]
    with pytest.raises(SIEError, match="out of capacity"):
        _stream(client, server.url)


@pytest.mark.parametrize("client", _CLIENTS)
def test_the_budget_does_not_limit_the_reads_of_an_open_stream(server: _ScriptedServer, client: str) -> None:
    body = b'data: {"text": "late"}\n\ndata: [DONE]\n\n'
    reply = _http(200, body, {"Content-Type": "text/event-stream", "Connection": "close"})
    head = len(reply) - len(body)
    server.script = [[reply[:head], 0.6, body]]
    chunks = _stream(client, server.url, timeout_s=5.0, provision_timeout_s=0.3)
    assert [chunk["text"] for chunk in chunks] == ["late"]


# ---------------------------------------------------------------------------
# Lost connections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("operation", list(_IDEMPOTENT))
def test_an_idempotent_call_is_sent_again_after_a_connection_reset(
    server: _ScriptedServer, slept: list[float], client: str, operation: str
) -> None:
    call, reply = _IDEMPOTENT[operation]
    server.script = [_RESET, reply]
    assert _run(client, server.url, call)
    assert len(server.requests) == 2
    assert len(slept) == 1


@pytest.mark.parametrize("client", _CLIENTS)
def test_a_generation_is_not_sent_again_after_a_connection_reset(server: _ScriptedServer, client: str) -> None:
    server.script = [_RESET, _json({"model": "m", "text": "second"})]
    with pytest.raises(SIEConnectionError):
        _run(client, server.url, lambda c: c.generate("m", "p", max_new_tokens=1))
    assert len(server.requests) == 1


_JOB = {"id": "job-1", "state": "succeeded"}
_GETS: dict[str, tuple[Callable[[Any], Any], bytes]] = {
    "list_models": (lambda c: c.list_models(), _json({"models": [{"name": "m"}]})),
    "get_model": (lambda c: c.get_model("m"), _json({"name": "m"})),
    "get_capacity": (lambda c: c.get_capacity(), _json({"type": "gateway", "cluster": {"worker_count": 1}})),
    "get_pool": (lambda c: c.get_pool("p"), _json({"name": "p"})),
    "jobs.get": (lambda c: c.jobs.get("job-1"), _json(_JOB)),
    "files.content": (lambda c: c.files.content("file-1"), _http(200, b"content")),
}


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("lost", [_CLOSE, _RESET, _http(200, b"{", _JSON, missing=5)], ids=["closed", "reset", "cut"])
@pytest.mark.parametrize("operation", list(_GETS))
def test_a_get_is_sent_again_once_after_a_lost_connection(
    server: _ScriptedServer, client: str, lost: Any, operation: str
) -> None:
    call, reply = _GETS[operation]
    server.script = [lost, reply]
    assert _run(client, server.url, call)
    assert len(server.requests) == 2

    server.requests.clear()
    server.script = [lost]
    with pytest.raises(SIEConnectionError) as error:
        _run(client, server.url, call)
    assert "Failed to connect" not in str(error.value)
    assert len(server.requests) == 2


@pytest.mark.parametrize("client", _CLIENTS)
def test_a_post_that_starts_work_is_not_sent_again_after_a_lost_connection(
    server: _ScriptedServer, client: str
) -> None:
    server.script = [_CLOSE, _json(_JOB)]
    with pytest.raises(SIEConnectionError):
        _run(client, server.url, lambda c: c.jobs.submit(source=["a"], model="m"))
    assert len(server.requests) == 1


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("lost", [_CLOSE, _http(200, b"{", _JSON, missing=5)], ids=["closed", "cut"])
def test_a_finished_generation_is_fetched_again_after_a_lost_connection(
    server: _ScriptedServer, client: str, lost: Any
) -> None:
    redirect = _http(303, headers={"Location": "/v1/generate/m?__modal_attempt_token=t1"})
    server.script = [redirect, lost, _json({"model": "m", "text": "done"})]
    assert _run(client, server.url, lambda c: c.generate("m", "p", max_new_tokens=1))["text"] == "done"
    assert [method for method, _, _ in server.requests] == ["POST", "GET", "GET"]


def _counted(client: str, url: str, call: Callable[[Any], Any]) -> int:
    """``last_retry_count`` after ``call``, read where the call ran."""
    if client == "sync":
        with SIEClient(url) as sync_client:
            call(sync_client)
            return sync_client.last_retry_count

    async def run() -> int:
        async with SIEAsyncClient(url) as async_client:
            await call(async_client)
            return async_client.last_retry_count

    return asyncio.run(run())


_CUT = _http(200, b"{", _JSON, missing=5)
_CONTINUED = _http(303, headers={"Location": "/v1/generate/m?__modal_attempt_token=t1"})
_GENERATED = _json({"model": "m", "text": "done"})


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("operation", ["generate", *_GETS])
def test_a_repeated_get_counts_as_a_retry(server: _ScriptedServer, client: str, operation: str) -> None:
    if operation == "generate":
        call, first, reply = (lambda c: c.generate("m", "p", max_new_tokens=1)), [_CONTINUED], _GENERATED
    else:
        (call, reply), first = _GETS[operation], []
    server.script = [*first, reply]
    assert _counted(client, server.url, call) == 0
    server.script = [*first, _CUT, reply]
    assert _counted(client, server.url, call) == 1


@pytest.mark.parametrize("client", _CLIENTS)
def test_a_repeated_get_does_not_use_up_a_continuation_hop(server: _ScriptedServer, client: str) -> None:
    server.script = [_CONTINUED, _CUT, *[_CONTINUED] * (MODAL_CONTINUATION_MAX_HOPS - 1), _GENERATED]
    assert _run(client, server.url, lambda c: c.generate("m", "p", max_new_tokens=1))["text"] == "done"
    assert len(server.requests) == MODAL_CONTINUATION_MAX_HOPS + 2


@pytest.mark.parametrize("client", _CLIENTS)
def test_a_refused_connection_says_failed_to_connect(client: str) -> None:
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{unused.getsockname()[1]}"
    with pytest.raises(SIEConnectionError, match="Failed to connect"):
        _run(client, url, lambda c: c.list_models())


# ---------------------------------------------------------------------------
# Replies that are not a result
# ---------------------------------------------------------------------------

_OBJECT_CALLS: dict[str, Callable[[Any], Any]] = {
    "jobs.submit": lambda c: c.jobs.submit(source=["a"], model="m"),
    "jobs.get": lambda c: c.jobs.get("job-1"),
    "jobs.cancel": lambda c: c.jobs.cancel("job-1"),
    "files.upload": lambda c: c.files.upload(b"{}"),
    "files.retrieve": lambda c: c.files.retrieve("file-1"),
    "batches.create": lambda c: c.batches.create(input_file_id="file-1"),
    "batches.retrieve": lambda c: c.batches.retrieve("batch-1"),
    "batches.cancel": lambda c: c.batches.cancel("batch-1"),
    "estimate": lambda c: c.estimate("/v1/encode/m", {"items": [{"text": "a"}]}),
    "recommend": lambda c: c.recommend("rerank"),
    "get_model": lambda c: c.get_model("m"),
    "list_models": lambda c: c.list_models(),
    "get_capacity": lambda c: c.get_capacity(),
}
_LISTINGS: dict[str, Callable[[Any], Any]] = {
    "jobs.list": lambda c: c.jobs.list(),
    "files.list": lambda c: c.files.list(),
    "batches.list": lambda c: c.batches.list(),
}
_NOT_A_RESULT = {
    "redirect": _http(301, headers={"Location": "https://other.example/"}),
    "redirect_with_json": _json({"id": "x"}, status=302, headers={"Location": "https://other.example/"}),
    "empty": _http(200, headers=_JSON),
}


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("reply", list(_NOT_A_RESULT))
@pytest.mark.parametrize("operation", [*_OBJECT_CALLS, *_LISTINGS])
def test_a_redirect_or_an_empty_reply_is_not_a_result(
    server: _ScriptedServer, client: str, reply: str, operation: str
) -> None:
    server.script = [_NOT_A_RESULT[reply]]
    with pytest.raises(RequestError):
        _run(client, server.url, {**_OBJECT_CALLS, **_LISTINGS}[operation])


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("operation", ["files.content", "files.delete"])
def test_a_redirect_is_not_a_file_or_a_deletion(server: _ScriptedServer, client: str, operation: str) -> None:
    server.script = [_NOT_A_RESULT["redirect"]]
    method = operation.partition(".")[2]
    with pytest.raises(RequestError):
        _run(client, server.url, lambda c: getattr(c.files, method)("file-1"))


@pytest.mark.parametrize("client", _CLIENTS)
def test_an_empty_file_and_an_empty_deletion_are_results(server: _ScriptedServer, client: str) -> None:
    server.script = [_http(200)]
    assert _run(client, server.url, lambda c: c.files.content("file-1")) == b""
    assert _run(client, server.url, lambda c: c.files.delete("file-1")) == {}
    server.script = [_http(204)]
    assert _run(client, server.url, lambda c: c.jobs.cancel("job-1")) == {}


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("operation", ["create_pool", "get_pool", "delete_pool"])
@pytest.mark.parametrize("reply", ["redirect", "redirect_with_json"])
def test_a_redirect_is_not_a_pool_result(server: _ScriptedServer, client: str, reply: str, operation: str) -> None:
    server.script = [_NOT_A_RESULT[reply]]
    with pytest.raises(PoolError):
        _run(client, server.url, lambda c: getattr(c, operation)("p"))


_FOREIGN = {
    "object": {"status": "ok"},
    "array": [],
    "null_values": {"items": None, "scores": None, "models": None, "model": "m"},
    "text_values": {"items": ["x"], "scores": ["x"], "models": "x", "model": "m"},
    "list_vectors": {"items": [{"dense": [1.0]}], "scores": [{"score": 1.0}], "model": "m"},
    "list_values": {"items": [{"dense": {"values": [1.0]}}], "scores": [{"item_id": "a"}], "model": "m"},
}


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("operation", ["encode", "score", "list_models", "get_capacity"])
@pytest.mark.parametrize("body", list(_FOREIGN))
def test_the_reply_of_another_service_raises_request_error(
    server: _ScriptedServer, client: str, operation: str, body: str
) -> None:
    calls = {**_OBJECT_CALLS, **{name: call for name, (call, _) in _IDEMPOTENT.items()}}
    reply = _FOREIGN[body]
    server.script = [_packed(reply) if operation in _IDEMPOTENT else _json(reply)]
    with pytest.raises(RequestError):
        _run(client, server.url, calls[operation])


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("returned", [1, 3])
def test_a_score_answer_needs_one_score_per_item(server: _ScriptedServer, client: str, returned: int) -> None:
    scores = [{"item_id": item_id, "score": 0.5, "rank": rank} for rank, item_id in enumerate("acd"[:returned])]
    server.script = [_packed({"model": "m", "scores": scores})]
    with pytest.raises(IncompleteBatchError) as error:
        _run(
            client,
            server.url,
            lambda c: c.score("m", {"text": "q"}, [{"id": "a", "text": "a"}, {"id": "b", "text": "b"}]),
        )
    assert (error.value.code, error.value.expected, error.value.received) == (
        "SCORE_RESULT_COUNT_MISMATCH",
        2,
        returned,
    )
    assert error.value.missing_ids == ["b"]
    assert error.value.results == scores


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("operation", ["encode", "score", "extract"])
def test_a_list_that_changes_during_the_request_is_not_an_incomplete_answer(
    server: _ScriptedServer, client: str, operation: str
) -> None:
    items = [{"text": "a"}]
    calls: dict[str, Callable[[Any], Any]] = {
        "encode": lambda c: c.encode("m", items),
        "score": lambda c: c.score("m", {"text": "q"}, items),
        "extract": lambda c: c.extract("m", items, labels=["x"]),
    }
    server.script = [[lambda: items.append({"text": "b"}), _IDEMPOTENT[operation][1]]]
    assert _run(client, server.url, calls[operation])
    assert len(items) == 2


@pytest.mark.parametrize("client", _CLIENTS)
def test_an_empty_extraction_object_is_kept(server: _ScriptedServer, client: str) -> None:
    server.script = [_packed({"model": "m", "items": [{"id": "a", "data": {}}]})]
    call = {"output_schema": {"type": "object"}}
    assert _run(client, server.url, lambda c: c.extract("m", {"text": "a"}, **call))["data"] == {}


# ---------------------------------------------------------------------------
# Waiting for jobs and capacity
# ---------------------------------------------------------------------------

_PASSING = {
    "closed": [_CLOSE, _CLOSE],
    "rate_limited": [_json({"error": {"code": "RATE_LIMIT", "message": "slow down"}}, 429, {"Retry-After": "7"})],
    "bad_gateway": [_http(502)],
    "unavailable": [_http(503)],
    "provisioning": [_json({"error": {"code": "PROVISIONING", "message": "starting"}}, 503)],
    "gateway_timeout": [_http(504)],
}


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("failure", list(_PASSING))
def test_a_passing_failure_does_not_end_the_wait_for_a_job(
    server: _ScriptedServer, slept: list[float], client: str, failure: str
) -> None:
    server.script = [*_PASSING[failure], _json({**_JOB, "state": "running"}), _json(_JOB)]
    assert _run(client, server.url, lambda c: c.jobs.wait("job-1", poll_s=2.0))["state"] == "succeeded"
    assert slept == [7.0 if failure == "rate_limited" else 2.0, 2.0]


def _refused_certificate(client: str) -> SIEConnectionError:
    """The error of a gateway whose certificate is not trusted, with the chain that the client's library gives it."""
    refused = ssl.SSLCertVerificationError("self-signed certificate")
    error = SIEConnectionError("no connection")
    if client == "async":
        error.__cause__ = aiohttp.ClientConnectorCertificateError(MagicMock(), refused)
    else:
        below = Exception("httpcore's error, which names the reason only as its context")
        below.__context__ = refused
        error.__cause__ = httpx.ConnectError("refused")
        error.__cause__.__cause__ = below
    return error


@pytest.mark.parametrize("client", _CLIENTS)
def test_a_certificate_that_is_not_trusted_ends_a_wait(client: str) -> None:
    assert not is_transient_poll_error(_refused_certificate(client))


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("fault", ["closed", "refused"])
def test_a_certificate_error_that_the_caller_is_handling_does_not_end_a_wait(
    server: _ScriptedServer, client: str, fault: str
) -> None:
    server.script = [_CLOSE]
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        url = server.url if fault == "closed" else f"http://127.0.0.1:{unused.getsockname()[1]}"
        try:
            raise _refused_certificate(client)
        except SIEConnectionError:
            with pytest.raises(SIEConnectionError) as error:
                _run(client, url, lambda c: c.jobs.get("job-1"))
    assert is_transient_poll_error(error.value)


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize(("retry_after", "poll_s"), [("60", 0.05), ("0", 60.0), ("30", 0.05)])
def test_a_failure_ends_the_wait_for_a_job_when_no_time_is_left_for_another_poll(
    server: _ScriptedServer, slept: list[float], client: str, retry_after: str, poll_s: float
) -> None:
    server.script = [_http(503, headers={"Retry-After": retry_after}), _json(_JOB)]
    with pytest.raises(ServerError) as error:
        _run(client, server.url, lambda c: c.jobs.wait("job-1", timeout_s=30.0, poll_s=poll_s))
    assert error.value.status_code == 503
    assert (len(server.requests), slept) == (1, [])


@pytest.mark.parametrize("client", _CLIENTS)
def test_no_poll_for_a_job_follows_a_sleep_that_took_too_long(
    server: _ScriptedServer, slept: list[float], monkeypatch: pytest.MonkeyPatch, client: str
) -> None:
    clock = _SleepLog(time, slept)
    monkeypatch.setattr(clock, "monotonic", lambda: time.monotonic() + 60.0 * len(slept), raising=False)
    monkeypatch.setattr(sync_module, "time", clock)
    monkeypatch.setattr(async_module, "time", clock)
    server.script = [_http(503), _json(_JOB)]
    with pytest.raises(ServerError) as error:
        _run(client, server.url, lambda c: c.jobs.wait("job-1", timeout_s=30.0, poll_s=1.0))
    assert error.value.status_code == 503
    assert (len(server.requests), slept) == (1, [1.0])


@pytest.mark.parametrize("client", _CLIENTS)
def test_repeated_failures_end_the_wait_for_a_job_when_the_time_is_over(server: _ScriptedServer, client: str) -> None:
    server.script = [_http(503)]
    started = time.monotonic()
    with pytest.raises(ServerError):
        _run(client, server.url, lambda c: c.jobs.wait("job-1", timeout_s=2.0, poll_s=0.05))
    assert time.monotonic() - started < 10.0
    assert len(server.requests) > 1


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_a_refusal_ends_the_wait_for_a_job_at_once(
    server: _ScriptedServer, slept: list[float], client: str, status: int
) -> None:
    server.script = [_http(status)]
    with pytest.raises(RequestError) as error:
        _run(client, server.url, lambda c: c.jobs.wait("job-1"))
    assert error.value.status_code == status
    assert (len(server.requests), slept) == (1, [])


def _chunk_job(server: _ScriptedServer) -> bytes:
    chunk = {"seq": 0, "items": 1, "state": "succeeded", "ref": f"{server.url}/chunk"}
    return _json({**_JOB, "total_items": 1, "output": {"kind": "refs", "chunks": [chunk]}})


_CHUNK = msgpack.packb([{"success": False, "id": "a", "error": "x", "error_code": "Y"}], use_bin_type=True)


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("failure", [_CLOSE, _http(503), _http(429)], ids=["closed", "unavailable", "rate_limited"])
def test_a_result_download_is_repeated_after_a_passing_failure(
    server: _ScriptedServer, slept: list[float], client: str, failure: Any
) -> None:
    server.script = [_chunk_job(server), failure, failure, _http(200, _CHUNK)]
    results = _run(client, server.url, lambda c: c.jobs.results("job-1"))
    assert [item["id"] for item in results["items"]] == ["a"]

    slept.clear()
    server.requests.clear()
    server.script = [_chunk_job(server), failure]
    with pytest.raises(SIEError):
        _run(client, server.url, lambda c: c.jobs.results("job-1"))
    assert len(slept) == 3


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("status", [302, 401, 403, 404])
def test_a_refused_result_download_is_not_repeated(
    server: _ScriptedServer, slept: list[float], client: str, status: int
) -> None:
    server.script = [_chunk_job(server), _http(status)]
    with pytest.raises(RequestError) as error:
        _run(client, server.url, lambda c: c.jobs.results("job-1"))
    assert error.value.status_code == status
    assert (len(server.requests), slept) == (2, [])


_CAPACITY = _json({"type": "gateway", "workers": [{"gpu": "l4", "healthy": True}]})


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("failure", list(_PASSING))
def test_a_passing_failure_does_not_end_the_wait_for_capacity(
    server: _ScriptedServer, slept: list[float], client: str, failure: str
) -> None:
    server.script = [*_PASSING[failure], _CAPACITY]
    assert _run(client, server.url, lambda c: c.wait_for_capacity("l4", timeout_s=30))["worker_count"] == 1
    assert slept == [5.0]


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("reply", [_http(401), _http(403), _http(404), _http(301), _json({"status": "ok"})])
def test_a_refusal_ends_the_wait_for_capacity_at_once(
    server: _ScriptedServer, slept: list[float], client: str, reply: bytes
) -> None:
    server.script = [reply]
    with pytest.raises(RequestError):
        _run(client, server.url, lambda c: c.wait_for_capacity("l4", timeout_s=30))
    assert (len(server.requests), slept) == (1, [])


@pytest.mark.parametrize("client", _CLIENTS)
def test_no_capacity_in_time_is_a_provisioning_error(server: _ScriptedServer, client: str) -> None:
    server.script = [_http(503)]
    with pytest.raises(ProvisioningError):
        _run(client, server.url, lambda c: c.wait_for_capacity("l4", timeout_s=0.1, poll_interval_s=0.05))


# ---------------------------------------------------------------------------
# File bodies
# ---------------------------------------------------------------------------


def _slow(body: bytes) -> list[Any]:
    """A reply whose pieces each come within the read timeout of the tests, and together take longer."""
    reply = _http(200, body, {"Connection": "close"})
    head = len(reply) - len(body)
    pieces: list[Any] = [reply[:head]]
    for start in range(0, len(body), max(len(body) // 5, 1)):
        pieces += [0.2, body[start : start + max(len(body) // 5, 1)]]
    return pieces


@pytest.mark.parametrize("client", _CLIENTS)
def test_a_file_body_has_a_limit_for_each_read_and_none_for_the_whole(server: _ScriptedServer, client: str) -> None:
    server.script = [_slow(b"0123456789")]
    assert _run(client, server.url, lambda c: c.files.content("file-1"), timeout_s=0.7) == b"0123456789"
    server.script = [_chunk_job(server), _slow(_CHUNK)]
    assert len(_run(client, server.url, lambda c: c.jobs.results("job-1"), timeout_s=0.7)["items"]) == 1


@pytest.mark.parametrize("client", _CLIENTS)
def test_a_stalled_file_body_still_fails(server: _ScriptedServer, client: str) -> None:
    reply = _http(200, b"0123456789", {"Connection": "close"})
    server.script = [[reply[:-5], 1.5]]
    with pytest.raises(SIEConnectionError, match="timed out"):
        _run(client, server.url, lambda c: c.files.content("file-1"), timeout_s=0.3)


async def test_an_async_upload_has_time_for_its_size(server: _ScriptedServer, monkeypatch: pytest.MonkeyPatch) -> None:
    server.script = [_json({"id": "file-1"})]
    async with SIEAsyncClient(server.url, read_timeout_s=10.0, connect_timeout_s=3.0) as client:
        used: list[Any] = []
        post = client._post

        async def spy(url: str, **kwargs: Any) -> Any:
            used.append(kwargs["client_timeout"])
            return await post(url, **kwargs)

        monkeypatch.setattr(client, "_post", spy)
        assert (await client.files.upload(b"\n" * 1024 * 1024))["id"] == "file-1"
    assert (used[0].total, used[0].sock_connect, used[0].sock_read) == (120.0 + 16.0, 3.0, 120.0)


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("operation", ["jobs.submit", "estimate"])
def test_both_clients_send_the_same_json(server: _ScriptedServer, operation: str) -> None:
    server.script = [_json({"id": "job-1"})]
    calls: dict[str, Callable[[Any], Any]] = {
        "jobs.submit": lambda c: c.jobs.submit(source=["árvíz 東京"], model="m", options={"a": 1.5}),
        "estimate": lambda c: c.estimate("/v1/encode/m", {"items": [{"text": "árvíz 東京"}]}),
    }
    for client in _CLIENTS:
        _run(client, server.url, calls[operation])
    sync_body, async_body = (body for _, _, body in server.requests)
    assert sync_body == async_body
    assert "東京".encode() in async_body


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_number_that_json_cannot_hold_is_refused_before_it_is_sent(
    server: _ScriptedServer, client: str, value: float
) -> None:
    server.script = [_json({"id": "job-1"})]
    with pytest.raises(ValueError, match="JSON compliant"):
        _run(client, server.url, lambda c: c.jobs.submit(source=["a"], model="m", options={"a": value}))
    with pytest.raises(ValueError, match="JSON compliant"):
        _run(client, server.url, lambda c: c.estimate("/v1/generate/m", {"temperature": value}))
    assert server.requests == []


# ---------------------------------------------------------------------------
# Event loops
# ---------------------------------------------------------------------------


def test_an_async_client_works_on_a_second_event_loop(
    server: _ScriptedServer, caplog: pytest.LogCaptureFixture
) -> None:
    server.script = [_packed(_ENCODED)]
    client = SIEAsyncClient(server.url, max_concurrency=1)

    async def several() -> int:
        return len(await asyncio.gather(*(client.encode("m", {"text": "a"}) for _ in range(4))))

    with caplog.at_level(logging.WARNING):
        assert [asyncio.run(several()) for _ in range(3)] == [4, 4, 4]
        asyncio.run(client.close())
    assert caplog.records == []


@pytest.mark.parametrize("cancelled", [False, True])
def test_close_waits_until_the_session_of_an_ended_event_loop_is_closed(
    server: _ScriptedServer, cancelled: bool
) -> None:
    server.script = [_json({"models": []})]
    client = SIEAsyncClient(server.url)
    asyncio.run(client.list_models())
    first_session = client._session
    assert first_session is not None

    async def next_loop() -> set[asyncio.Task[Any]]:
        with pytest.raises(ValueError, match="model"):
            async with client:
                try:
                    await client.get_model("")
                finally:
                    assert client._closing_session is not None
                    if cancelled:
                        client._closing_session.cancel()
        return asyncio.all_tasks() - {asyncio.current_task()}

    assert asyncio.run(asyncio.wait_for(next_loop(), timeout=10)) == set()
    assert first_session.closed or cancelled


@pytest.mark.parametrize("ended", ["closed", "stopped"])
def test_close_does_not_wait_for_a_task_of_another_event_loop(server: _ScriptedServer, ended: str) -> None:
    server.script = [_json({"models": []})]
    client = SIEAsyncClient(server.url)

    async def refused() -> None:
        with pytest.raises(ValueError, match="model"):
            await client.get_model("")

    loops = [asyncio.new_event_loop() for _ in range(3)]
    try:
        for loop, call in zip(loops, (client.list_models, refused, client.close), strict=True):
            loop.run_until_complete(asyncio.wait_for(call(), timeout=10))
            if ended == "closed":
                loop.close()
    finally:
        for loop in loops:
            loop.close()
    assert client._closed


def test_a_pool_lease_is_renewed_on_a_second_event_loop(
    server: _ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(async_module, "DEFAULT_LEASE_RENEWAL_INTERVAL_S", 0.05)
    server.script = [_json({"name": "p", "status": {"state": "active"}, "models": []})]
    client = SIEAsyncClient(server.url)

    async def next_call() -> None:
        await client.list_models()
        await asyncio.sleep(0.3)
        await client.close()

    asyncio.run(client.create_pool("p"))
    server.requests.clear()
    asyncio.run(next_call())
    assert any(path.startswith("/v1/pools/p/") for _, path, _ in server.requests)


def test_an_async_client_in_use_on_a_running_loop_refuses_another_one(server: _ScriptedServer) -> None:
    server.script = [_packed(_ENCODED)]

    async def in_use() -> None:
        async with SIEAsyncClient(server.url) as client:
            await client.encode("m", {"text": "a"})
            with pytest.raises(SIEError, match="another running event loop"):
                await asyncio.to_thread(asyncio.run, client.encode("m", {"text": "a"}))
            await client.encode("m", {"text": "a"})

    asyncio.run(in_use())
