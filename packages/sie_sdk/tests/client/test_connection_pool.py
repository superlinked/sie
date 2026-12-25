from __future__ import annotations

import socket
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from sie_sdk import SIEClient

CALLERS = 40


class _Server(ThreadingHTTPServer):
    """Answers only when ``CALLERS`` requests are waiting, so each needs its own connection."""

    request_queue_size = CALLERS
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.together = threading.Barrier(CALLERS)
        self.connections = 0

    def get_request(self) -> tuple[socket.socket, tuple[str, int]]:
        self.connections += 1
        return super().get_request()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        assert isinstance(self.server, _Server)
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.together.wait(timeout=30)
        body = b'{"answers": []}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[_Server]:
    with _Server() as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield server
        server.shutdown()
        thread.join()


def test_many_threads_reuse_their_connections(server: _Server) -> None:
    with (
        SIEClient(f"http://127.0.0.1:{server.server_port}", timeout_s=30) as client,
        ThreadPoolExecutor(CALLERS) as callers,
    ):
        for _ in range(3):
            answers = callers.map(lambda _: client.decisions("model", "text", wait_for_capacity=False), range(CALLERS))
            assert len(list(answers)) == CALLERS

    assert server.connections == CALLERS
