"""SGLangEmbeddingAdapter retries an embedding POST the engine dropped before answering, and nothing else."""

from __future__ import annotations

import contextlib
import json
import logging
import socket
import struct
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import pytest
import requests
from requests.adapters import HTTPAdapter
from sie_server.adapters.sglang import embedding as sglang_embedding
from sie_server.adapters.sglang.embedding import SGLangEmbeddingAdapter

_POLL_S = 0.05
_WAIT_S = 5.0


def _read_request(recv: Callable[[], bytes]) -> dict | None:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = recv()
        if not chunk:
            return None
        data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    length = 0
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            length = int(value.strip())
    while len(body) < length:
        chunk = recv()
        if not chunk:
            return None
        body += chunk
    return json.loads(body)


def _respond(conn: socket.socket, status: str, payload: dict) -> None:
    body = json.dumps(payload).encode()
    head = (
        f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\nConnection: keep-alive\r\n\r\n"
    )
    conn.sendall(head.encode() + body)


def _drop(conn: socket.socket, *, reset: bool) -> None:
    if reset:
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    conn.close()


@dataclass
class _Engine:
    """A minimal keep-alive embeddings endpoint whose misbehaviour is chosen per test.

    ``mode`` is ``drop_reused`` (answer the first request on a connection, then
    close the connection unanswered when the next request on it arrives, as an
    engine whose idle keep-alive timer fired does), ``drop_always``, ``error``
    (HTTP 500) or ``stall`` (never answer within the client's read timeout).

    Every socket wait polls ``_stop`` at ``_POLL_S``, so ``stop()`` ends every
    server thread within a bounded time on any platform.
    """

    mode: str
    reset: bool = False
    requests_seen: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _stop: threading.Event = field(default_factory=threading.Event)
    _listener: socket.socket = field(default_factory=socket.socket)
    _threads: list[threading.Thread] = field(default_factory=list)

    @property
    def url(self) -> str:
        host, port = self._listener.getsockname()
        return f"http://{host}:{port}"

    def start(self) -> None:
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(16)
        self._listener.settimeout(_POLL_S)
        self._spawn(self._accept)

    def stop(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            self._listener.shutdown(socket.SHUT_RDWR)
        self._listener.close()
        with self._lock:
            threads = list(self._threads)
        for thread in threads:
            thread.join(timeout=_WAIT_S)
        assert not any(thread.is_alive() for thread in threads)

    def _spawn(self, target: Callable[..., None], *args: object) -> None:
        thread = threading.Thread(target=target, args=args, daemon=True)
        with self._lock:
            self._threads.append(thread)
        thread.start()

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            conn.settimeout(_POLL_S)
            self._spawn(self._serve, conn)

    def _recv(self, conn: socket.socket) -> bytes:
        while not self._stop.is_set():
            try:
                return conn.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                return b""
        return b""

    def _serve(self, conn: socket.socket) -> None:
        answered = 0
        with conn:
            while True:
                request = _read_request(lambda: self._recv(conn))
                if request is None:
                    return
                with self._lock:
                    self.requests_seen += 1
                if self.mode == "drop_always" or (self.mode == "drop_reused" and answered):
                    _drop(conn, reset=self.reset)
                    return
                if self.mode == "error":
                    _respond(conn, "500 Internal Server Error", {"message": "boom"})
                elif self.mode == "stall":
                    self._stop.wait(1.0)
                    return
                else:
                    data = [{"embedding": [1.0, 0.0], "index": i} for i in range(len(request["input"]))]
                    _respond(conn, "200 OK", {"data": data})
                answered += 1


@pytest.fixture
def engine_factory() -> Iterator[Callable[..., _Engine]]:
    started: list[_Engine] = []

    def make(mode: str, *, reset: bool = False) -> _Engine:
        engine = _Engine(mode, reset=reset)
        engine.start()
        started.append(engine)
        return engine

    yield make
    for engine in started:
        engine.stop()


def _adapter(engine: _Engine) -> SGLangEmbeddingAdapter:
    adapter = SGLangEmbeddingAdapter("test-model")
    adapter._server_url = engine.url
    return adapter


def _pooled_session() -> requests.Session:
    session = requests.Session()
    session.mount("http://", HTTPAdapter(pool_connections=1, pool_maxsize=1))
    return session


@pytest.mark.parametrize("reset", [False, True], ids=["closed", "reset"])
def test_a_pooled_connection_the_engine_dropped_is_retried_on_a_new_connection(
    engine_factory: Callable[..., _Engine], caplog: pytest.LogCaptureFixture, reset: bool
) -> None:
    engine = engine_factory("drop_reused", reset=reset)
    adapter = _adapter(engine)
    with _pooled_session() as session:
        adapter._post_embedding_batch(["a"], "default", session, timeout=_WAIT_S)
        with caplog.at_level(logging.WARNING, logger=sglang_embedding.__name__):
            embeddings = adapter._post_embedding_batch(["a", "b"], "default", session, timeout=_WAIT_S)

    assert embeddings.shape == (2, 2)
    assert engine.requests_seen == 3
    retries = [r for r in caplog.records if "retrying on a new connection" in r.getMessage()]
    assert len(retries) == 1


def test_the_retry_is_bounded(engine_factory: Callable[..., _Engine]) -> None:
    engine = engine_factory("drop_always")
    with pytest.raises(requests.ConnectionError):
        _adapter(engine)._post_embedding_batch(["a"], "default", None, timeout=_WAIT_S)
    assert engine.requests_seen == 1 + sglang_embedding._DROPPED_CONNECTION_RETRIES


def test_an_engine_error_status_is_not_retried(engine_factory: Callable[..., _Engine]) -> None:
    engine = engine_factory("error")
    with pytest.raises(requests.HTTPError):
        _adapter(engine)._post_embedding_batch(["a"], "default", None, timeout=_WAIT_S)
    assert engine.requests_seen == 1


def test_a_read_timeout_is_not_retried(engine_factory: Callable[..., _Engine]) -> None:
    engine = engine_factory("stall")
    with pytest.raises(requests.ReadTimeout):
        _adapter(engine)._post_embedding_batch(["a"], "default", None, timeout=0.2)
    assert engine.requests_seen == 1


def test_a_refused_connection_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    adapter = SGLangEmbeddingAdapter("test-model")
    adapter._server_url = f"http://127.0.0.1:{port}"
    calls = 0
    real_post = requests.post

    def counting_post(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_post(*args, **kwargs)

    monkeypatch.setattr(requests, "post", counting_post)
    with pytest.raises(requests.ConnectionError):
        adapter._post_embedding_batch(["a"], "default", None, timeout=_WAIT_S)
    assert calls == 1
