from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
from sie_sdk import SIEClient
from sie_sdk.client import _sync_pool
from sie_sdk.client._sync_pool import SingleConnectionClients

CALLERS = 40


class _Server(ThreadingHTTPServer):
    """Answers when ``together`` requests are waiting, so each of them needs its own connection."""

    request_queue_size = CALLERS
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.together = threading.Barrier(1)
        self.connections = 0
        self.open_connections = 0
        self.cookies: list[str | None] = []
        self.paths: list[str] = []
        self.lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    def process_request_thread(self, request: socket.socket, client_address: tuple[str, int]) -> None:
        with self.lock:
            self.connections += 1
            self.open_connections += 1
        super().process_request_thread(request, client_address)
        with self.lock:
            self.open_connections -= 1


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        assert isinstance(self.server, _Server)
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.cookies.append(self.headers["Cookie"])
        self.server.paths.append(self.path)
        self.server.together.wait(timeout=30)
        body = b'{"answers": []}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Set-Cookie", "node=a")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[_Server]:
    with _Server() as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        yield server
        server.together.abort()
        server.shutdown()
        thread.join()


def _ask(client: SIEClient) -> None:
    client.decisions("model", "text", wait_for_capacity=False)


def _ask_together(client: SIEClient, server: _Server, callers: int) -> None:
    server.together = threading.Barrier(callers)
    with ThreadPoolExecutor(callers) as threads:
        list(threads.map(lambda _: _ask(client), range(callers)))
    server.together = threading.Barrier(1)


def test_many_threads_reuse_their_connections(server: _Server) -> None:
    with SIEClient(server.url, timeout_s=30) as client:
        for _ in range(3):
            _ask_together(client, server, CALLERS)
    assert server.connections == CALLERS


def test_threads_above_max_connections_wait_for_a_free_one(server: _Server) -> None:
    with SIEClient(server.url, timeout_s=30, max_connections=2) as client, ThreadPoolExecutor(6) as threads:
        list(threads.map(lambda _: _ask(client), range(6)))
    assert server.connections <= 2


def _one_connection(server: _Server, pool_timeout_s: float = 30) -> SingleConnectionClients:
    return SingleConnectionClients(
        max_connections=1, base_url=server.url, timeout=httpx.Timeout(30, pool=pool_timeout_s)
    )


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_a_request_gives_up_when_no_connection_becomes_free(server: _Server) -> None:
    clients = _one_connection(server, pool_timeout_s=0.05)
    with clients.stream("POST", "/", content=b"") as response:
        with pytest.raises(httpx.PoolTimeout):
            clients.post("/", content=b"")
        response.read()
    assert clients.post("/", content=b"").status_code == 200
    clients.close()
    assert server.connections == 1


def test_waiting_threads_get_a_connection_in_their_order(server: _Server) -> None:
    clients = _one_connection(server)
    waiting: list[Future[httpx.Response]] = []
    with ThreadPoolExecutor(5) as threads:
        with clients.stream("POST", "/first", content=b"") as response:
            for position in range(5):
                waiting.append(threads.submit(clients.post, f"/{position}", content=b""))
                _wait_until(lambda position=position: len(clients._waiting) == position + 1)
            response.read()
        # It comes after the five, although this thread has just returned the connection.
        last = clients.post("/last", content=b"")
        assert [answer.status_code for answer in (*(x.result() for x in waiting), last)] == [200] * 6
    clients.close()
    assert server.paths == ["/first", "/0", "/1", "/2", "/3", "/4", "/last"]


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_a_failed_request_frees_its_place_but_not_its_connection(server: _Server, error: type[BaseException]) -> None:
    clients = _one_connection(server, pool_timeout_s=0.05)
    with pytest.raises(error), clients.stream("POST", "/", content=b"") as response:
        response.read()
        raise error
    assert clients.post("/", content=b"").status_code == 200
    clients.close()
    assert server.connections == 2


@pytest.mark.parametrize(("module", "name", "connections"), [(httpx, "Client", 2), (_sync_pool, "SimpleQueue", 1)])
def test_a_stream_can_end_in_a_thread_that_is_taking_a_connection(
    server: _Server, monkeypatch: pytest.MonkeyPatch, module: Any, name: str, connections: int
) -> None:
    clients = SingleConnectionClients(max_connections=connections, base_url=server.url, timeout=httpx.Timeout(30))
    abandoned = clients.stream("POST", "/", content=b"")
    abandoned.__enter__()
    create = getattr(module, name)

    def collect_garbage_first(**kwargs: Any) -> Any:
        abandoned.__exit__(None, None, None)
        return create(**kwargs)

    monkeypatch.setattr(module, name, collect_garbage_first)
    answer: Future[httpx.Response] = Future()

    def ask() -> None:
        try:
            answer.set_result(clients.post("/", content=b""))
        except BaseException as error:  # noqa: BLE001 - raised again by answer.result()
            answer.set_exception(error)

    # A daemon, so that a request that hangs cannot block the end of the test run.
    threading.Thread(target=ask, daemon=True).start()
    assert answer.result(timeout=10).status_code == 200
    clients.close()


def test_the_idle_connections_of_a_burst_are_closed(server: _Server, monkeypatch: pytest.MonkeyPatch) -> None:
    with SIEClient(server.url, timeout_s=30) as client:
        _ask_together(client, server, 10)
        assert server.open_connections == 10
        monkeypatch.setattr(_sync_pool, "_IDLE_LIMIT_S", 0.0)
        _ask(client)
        _wait_until(lambda: server.open_connections == 1)
        assert server.connections == 11


def test_connections_share_their_cookies(server: _Server) -> None:
    with SIEClient(server.url, timeout_s=30) as client:
        _ask(client)
        _ask_together(client, server, 3)
    assert server.cookies == [None, "node=a", "node=a", "node=a"]


def test_close_closes_every_connection_and_refuses_new_requests(server: _Server) -> None:
    client = SIEClient(server.url, timeout_s=30)
    _ask_together(client, server, 5)
    client.close()
    _wait_until(lambda: server.open_connections == 0)
    with pytest.raises(RuntimeError, match="closed"):
        _ask(client)


def test_close_ends_running_and_waiting_requests(server: _Server) -> None:
    clients = _one_connection(server)
    with ThreadPoolExecutor(1) as threads, clients.stream("POST", "/", content=b""):
        waiting = threads.submit(clients.post, "/", content=b"")
        _wait_until(lambda: len(clients._waiting) == 1)
        clients.close()
        with pytest.raises(RuntimeError, match="closed"):
            waiting.result(timeout=10)
        with pytest.raises(RuntimeError, match="closed"):
            clients.post("/", content=b"")
        _wait_until(lambda: server.open_connections == 0)
