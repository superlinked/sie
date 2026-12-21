"""Retries of ``jobs.submit`` and ``batches.create``.

A submit starts new work each time the server accepts it. The real clients talk
to a local HTTP server that counts what it accepts. The clock is fake: a wait
advances it and never sleeps.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sie_sdk import ServerError, SIEAsyncClient, SIEClient, SIEConnectionError, SIEError
from sie_sdk.client import _shared as shared_module
from sie_sdk.client import async_ as async_module
from sie_sdk.client import sync as sync_module

_CASES: list[dict[str, Any]] = json.loads(
    (Path(__file__).parents[3] / "wire-fixtures" / "retry_classification.json").read_text()
)["responses"]
_SUBMITS = {"jobs": "/v1/jobs", "batches": "/v1/batches"}
_MODES = ("sync", "async")
_DROP = 0


@dataclass
class _Reply:
    status: int
    body: Any = None
    headers: dict[str, str] = field(default_factory=dict)


_ACCEPTED = _Reply(201, {"id": "work-1"})


def _busy(retry_after: str = "5", code: str = "QUEUE_UNAVAILABLE") -> _Reply:
    return _Reply(503, {"detail": {"code": code, "message": "the queue is busy"}}, {"Retry-After": retry_after})


class _Server:
    """Replays ``replies`` in order, the last one forever, and records each request."""

    def __init__(self) -> None:
        self.replies: list[_Reply] = []
        self.requests: list[tuple[str, str, bytes]] = []
        self.accepted = 0
        stub = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                stub.requests.append((self.command, self.path, body))
                reply = stub.replies.pop(0) if len(stub.replies) > 1 else stub.replies[0]
                if reply.status == _DROP:
                    self.close_connection = True
                    return
                stub.accepted += reply.status < 300
                payload = json.dumps(reply.body).encode()
                self.send_response(reply.status)
                for name, value in {"Content-Type": "application/json", **reply.headers}.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                self.do_POST()

            def do_DELETE(self) -> None:
                self.do_POST()

            def log_message(self, format: str, *args: Any) -> None:
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class _Clock:
    """Stands in for ``time`` and ``asyncio`` in the client modules."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.waits: list[float] = []
        self.on_wait: Callable[[], None] = lambda: None

    def wait(self, seconds: float) -> None:
        self.waits.append(seconds)
        assert len(self.waits) < 20, "the retries never end"
        self.now += seconds
        self.on_wait()


@pytest.fixture
def server() -> Iterator[_Server]:
    stub = _Server()
    try:
        yield stub
    finally:
        stub.close()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()

    class _Time:
        monotonic = staticmethod(lambda: fake.now)
        sleep = staticmethod(fake.wait)

        def __getattr__(self, name: str) -> Any:
            return getattr(time, name)

    class _Asyncio:
        @staticmethod
        async def sleep(seconds: float) -> None:
            fake.wait(seconds)

        def __getattr__(self, name: str) -> Any:
            return getattr(asyncio, name)

    for module in (shared_module, sync_module, async_module):
        monkeypatch.setattr(module, "time", _Time())
    monkeypatch.setattr(async_module, "asyncio", _Asyncio())
    return fake


def _submit_sync(client: SIEClient, submit: str, **kwargs: Any) -> Any:
    if submit == "jobs":
        return client.jobs.submit(source=["a"], model="m", **kwargs)
    return client.batches.create(input_file_id="file-1", **kwargs)


async def _submit_async(client: SIEAsyncClient, submit: str, **kwargs: Any) -> Any:
    if submit == "jobs":
        return await client.jobs.submit(source=["a"], model="m", **kwargs)
    return await client.batches.create(input_file_id="file-1", **kwargs)


async def _submit(mode: str, server: _Server, submit: str, **client_options: Any) -> tuple[Any, int]:
    """Submit once through a new client; returns the reply and ``last_retry_count``."""
    if mode == "sync":
        with SIEClient(server.url, **client_options) as client:
            return _submit_sync(client, submit), client.last_retry_count
    async with SIEAsyncClient(server.url, **client_options) as client:
        return await _submit_async(client, submit), client.last_retry_count


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("submit", _SUBMITS)
@pytest.mark.parametrize("case", _CASES, ids=[case["name"] for case in _CASES])
async def test_submit_follows_shared_retry_table(
    server: _Server, clock: _Clock, mode: str, submit: str, case: dict[str, Any]
) -> None:
    server.replies = [_Reply(case["status"], case["body"], case["headers"]), _ACCEPTED]
    if case["submit"] == "retry":
        await _submit(mode, server, submit)
        assert (len(server.requests), server.accepted) == (2, 1)
    else:
        with pytest.raises(SIEError):
            await _submit(mode, server, submit)
        assert (len(server.requests), server.accepted) == (1, 0)
        assert clock.waits == []


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("submit", _SUBMITS)
async def test_refused_submit_waits_retry_after_and_is_accepted_once(
    server: _Server, clock: _Clock, mode: str, submit: str
) -> None:
    server.replies = [_busy("7"), _busy("2.5"), _ACCEPTED]

    reply, retries = await _submit(mode, server, submit)

    assert reply == {"id": "work-1"}
    assert clock.waits == [7.0, 2.5]
    assert retries == 2
    assert server.accepted == 1
    # The same whole request each time.
    assert len(server.requests) == 3
    assert len(set(server.requests)) == 1
    assert server.requests[0][:2] == ("POST", _SUBMITS[submit])
    assert json.loads(server.requests[0][2])


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("submit", _SUBMITS)
@pytest.mark.parametrize(
    ("client_options", "waits"),
    [
        # The next wait would end at 200 s, past the 180 s read timeout.
        ({}, [50.0, 50.0, 50.0]),
        # A short client timeout still leaves a submit its 120 s.
        ({"timeout_s": 10.0}, [50.0, 50.0]),
    ],
)
async def test_time_limit_ends_the_retries_with_the_refusal(
    server: _Server, clock: _Clock, mode: str, submit: str, client_options: dict[str, Any], waits: list[float]
) -> None:
    server.replies = [_busy("50")]

    with pytest.raises(ServerError, match="the queue is busy") as caught:
        await _submit(mode, server, submit, **client_options)

    assert clock.waits == waits
    assert len(server.requests) == len(waits) + 1
    assert (caught.value.code, caught.value.status_code) == ("QUEUE_UNAVAILABLE", 503)
    assert caught.value.retry_after == 50.0


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("submit", _SUBMITS)
@pytest.mark.parametrize(
    "reply",
    [
        _Reply(503, {"detail": {"message": "unavailable"}}, {"Retry-After": "1"}),
        _Reply(503, {"detail": {"code": "QUEUE_UNAVAILABLE", "message": "busy"}}),
        _Reply(500, {"detail": {"code": "QUEUE_UNAVAILABLE", "message": "error"}}, {"Retry-After": "1"}),
        _Reply(429, {"detail": {"code": "QUEUE_UNAVAILABLE", "message": "slow down"}}, {"Retry-After": "1"}),
        _Reply(_DROP),
    ],
    ids=["503_without_code", "503_without_retry_after", "500", "429", "dropped_connection"],
)
async def test_other_failures_are_sent_once(
    server: _Server, clock: _Clock, mode: str, submit: str, reply: _Reply
) -> None:
    server.replies = [reply, _ACCEPTED]
    with pytest.raises(SIEError):
        await _submit(mode, server, submit)
    assert len(server.requests) == 1
    assert clock.waits == []


@pytest.mark.parametrize("submit", _SUBMITS)
@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), httpx.ConnectTimeout("slow")], ids=["read", "connect"])
def test_sync_timeout_is_sent_once(clock: _Clock, submit: str, error: httpx.TimeoutException) -> None:
    with SIEClient("http://gateway.test") as client:
        client._client.request = MagicMock(side_effect=error)
        with pytest.raises(SIEConnectionError):
            _submit_sync(client, submit)
        assert client._client.request.call_count == 1
    assert clock.waits == []


@pytest.mark.parametrize("submit", _SUBMITS)
async def test_async_timeout_is_sent_once(clock: _Clock, submit: str) -> None:
    async with SIEAsyncClient("http://gateway.test") as client:
        client._post = AsyncMock(side_effect=asyncio.TimeoutError())
        with pytest.raises(SIEConnectionError):
            await _submit_async(client, submit)
        assert client._post.await_count == 1
    assert clock.waits == []


@pytest.mark.parametrize("submit", _SUBMITS)
async def test_cancelling_the_wait_sends_nothing_more(
    server: _Server, monkeypatch: pytest.MonkeyPatch, submit: str
) -> None:
    server.replies = [_busy("60"), _ACCEPTED]
    waiting = asyncio.Event()

    class _Asyncio:
        @staticmethod
        async def sleep(_seconds: float) -> None:
            waiting.set()
            await asyncio.Event().wait()

        def __getattr__(self, name: str) -> Any:
            return getattr(asyncio, name)

    monkeypatch.setattr(async_module, "asyncio", _Asyncio())
    async with SIEAsyncClient(server.url) as client:
        task = asyncio.create_task(_submit_async(client, submit))
        waiter = asyncio.create_task(waiting.wait())
        await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
        waiter.cancel()
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert (len(server.requests), server.accepted) == (1, 0)


@pytest.mark.parametrize("mode", _MODES)
async def test_retry_sends_what_was_submitted(server: _Server, clock: _Clock, mode: str) -> None:
    item = {"text": "before é"}
    metadata = {"run": "before"}

    def change() -> None:
        item["text"] = "after"
        metadata["run"] = "after"

    clock.on_wait = change
    if mode == "sync":
        with SIEClient(server.url) as client:
            server.replies = [_busy(), _ACCEPTED]
            client.jobs.submit(source=[item], model="m")
            server.replies = [_busy(), _ACCEPTED]
            metadata["run"] = "before"
            client.batches.create(input_file_id="file-1", metadata=metadata)
    else:
        async with SIEAsyncClient(server.url) as client:
            server.replies = [_busy(), _ACCEPTED]
            await client.jobs.submit(source=[item], model="m")
            server.replies = [_busy(), _ACCEPTED]
            metadata["run"] = "before"
            await client.batches.create(input_file_id="file-1", metadata=metadata)
    bodies = [json.loads(body) for _, _, body in server.requests]
    assert [body["items"] for body in bodies[:2]] == [[{"text": "before é"}]] * 2
    assert [body["metadata"] for body in bodies[2:]] == [{"run": "before"}] * 2


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("submit", _SUBMITS)
async def test_wait_that_ends_too_late_sends_nothing_more(
    server: _Server, clock: _Clock, mode: str, submit: str
) -> None:
    server.replies = [_busy("5"), _ACCEPTED]

    def end_late() -> None:
        clock.now += 176.0

    clock.on_wait = end_late
    with pytest.raises(ServerError, match="the queue is busy") as caught:
        await _submit(mode, server, submit)
    assert caught.value.code == "QUEUE_UNAVAILABLE"
    assert (len(server.requests), server.accepted) == (1, 0)


@pytest.mark.parametrize("submit", _SUBMITS)
@pytest.mark.parametrize(("held_s", "sent"), [(174.0, 2), (176.0, 1)], ids=["in_time", "too_late"])
async def test_async_retry_checks_the_limit_once_it_holds_a_slot(
    server: _Server, clock: _Clock, submit: str, held_s: float, sent: int
) -> None:
    server.replies = [_busy("5"), _ACCEPTED]
    async with SIEAsyncClient(server.url, max_concurrency=1) as client:
        slot = client._semaphore
        assert slot is not None

        def release() -> None:
            clock.now += held_s
            slot.release()

        def take_slot() -> None:
            # Another call holds the only slot when the wait ends.
            assert not slot.locked()
            slot._value -= 1
            asyncio.get_running_loop().call_soon(release)

        clock.on_wait = take_slot
        if sent == 2:
            assert await _submit_async(client, submit) == {"id": "work-1"}
        else:
            with pytest.raises(ServerError, match="the queue is busy"):
                await _submit_async(client, submit)
        assert client.last_retry_count == sent - 1
    assert len(server.requests) == sent


@pytest.mark.parametrize("submit", _SUBMITS)
async def test_async_retry_stops_waiting_for_a_slot_at_the_limit(server: _Server, clock: _Clock, submit: str) -> None:
    server.replies = [_busy("5"), _ACCEPTED]
    async with SIEAsyncClient(server.url, max_concurrency=1) as client:
        slot = client._semaphore
        assert slot is not None

        def take_slot() -> None:
            # Another call holds the only slot for good; 10 ms of the 180 s are left.
            clock.now += 174.99
            slot._value -= 1

        async def submit_and_count() -> int:
            with pytest.raises(ServerError, match="the queue is busy"):
                await _submit_async(client, submit)
            # Read here: each task has its own count.
            return client.last_retry_count

        clock.on_wait = take_slot
        assert await asyncio.wait_for(submit_and_count(), timeout=10) == 0
        # The slot is still the other call's.
        assert slot.locked()
    assert len(server.requests) == 1


@pytest.mark.parametrize("ticks", range(6))
async def test_async_cancel_wins_while_the_retry_takes_its_slot(server: _Server, clock: _Clock, ticks: int) -> None:
    server.replies = [_busy("5"), _ACCEPTED]
    async with SIEAsyncClient(server.url, max_concurrency=1) as client:
        slot = client._semaphore
        assert slot is not None
        waiting = asyncio.Event()

        def take_slot() -> None:
            slot._value -= 1
            waiting.set()

        clock.on_wait = take_slot
        task = asyncio.create_task(_submit_async(client, "jobs"))
        await waiting.wait()
        for _ in range(5):
            await asyncio.sleep(0)
        # The slot frees, and the cancel arrives some steps later.
        slot.release()
        for _ in range(ticks):
            await asyncio.sleep(0)
        assert task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        # The slot is free again, once.
        assert slot._value == 1


_OTHER_CALLS: dict[str, Callable[[Any], Any]] = {
    "jobs.get": lambda client: client.jobs.get("job-1"),
    "jobs.list": lambda client: client.jobs.list(),
    "jobs.cancel": lambda client: client.jobs.cancel("job-1"),
    "batches.retrieve": lambda client: client.batches.retrieve("batch-1"),
    "batches.cancel": lambda client: client.batches.cancel("batch-1"),
    "files.upload": lambda client: client.files.upload(b"{}\n", purpose="batch"),
    "files.retrieve": lambda client: client.files.retrieve("file-1"),
    "files.delete": lambda client: client.files.delete("file-1"),
}


@pytest.mark.parametrize("call", _OTHER_CALLS)
@pytest.mark.parametrize("mode", _MODES)
async def test_other_namespace_calls_are_sent_once(server: _Server, clock: _Clock, mode: str, call: str) -> None:
    server.replies = [_busy()]
    with pytest.raises(ServerError):
        if mode == "sync":
            with SIEClient(server.url) as client:
                _OTHER_CALLS[call](client)
        else:
            async with SIEAsyncClient(server.url) as client:
                await _OTHER_CALLS[call](client)
    assert len(server.requests) == 1
    assert clock.waits == []
