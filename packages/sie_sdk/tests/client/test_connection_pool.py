from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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


def test_a_request_gives_up_when_no_connection_becomes_free(server: _Server) -> None:
    clients = SingleConnectionClients(max_connections=1, base_url=server.url, timeout=httpx.Timeout(30, pool=0.05))
    with clients.stream("POST", "/", content=b"") as response:
        with pytest.raises(httpx.PoolTimeout):
            clients.post("/", content=b"")
        response.read()
    assert clients.post("/", content=b"").status_code == 200
    clients.close()
    assert server.connections == 1


def test_the_idle_connections_of_a_burst_are_closed(server: _Server, monkeypatch: pytest.MonkeyPatch) -> None:
    with SIEClient(server.url, timeout_s=30) as client:
        _ask_together(client, server, 10)
        assert server.open_connections == 10
        monkeypatch.setattr(_sync_pool, "_IDLE_LIMIT_S", 0.0)
        _ask(client)
        deadline = time.monotonic() + 10
        while server.open_connections > 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.open_connections == 1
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
    deadline = time.monotonic() + 10
    while server.open_connections and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.open_connections == 0
    with pytest.raises(RuntimeError, match="closed"):
        _ask(client)
