"""HTTP connections of the synchronous client."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from http.cookiejar import CookieJar
from queue import Empty, SimpleQueue
from time import monotonic
from typing import Any

import httpx

# Less than the 5 s after which uvicorn and Node.js close an idle connection by
# default: a request sent at that moment is lost.
_IDLE_LIMIT_S = 4.0


class SingleConnectionClients:
    """Lends each request an ``httpx.Client`` with one connection, for as long as it runs.

    When threads share the pool of one ``httpx.Client``, the pool can close a
    connection that another thread was just given, and that request's answer is
    lost. Its work per request also grows with the square of the open connections.
    """

    def __init__(self, *, max_connections: int, **client_kwargs: Any) -> None:
        self._client_kwargs: dict[str, Any] = {
            **client_kwargs,
            "limits": httpx.Limits(max_connections=1, max_keepalive_connections=1),
            # Shared: certificates are slow to load, and a cookie belongs to all requests.
            "verify": httpx.create_ssl_context(),
            "cookies": CookieJar(),
        }
        self.timeout: httpx.Timeout = client_kwargs["timeout"]
        # Reentrant, because the garbage collector can end an abandoned stream
        # in a thread that holds the lock.
        self._lock = threading.RLock()
        self._closed = False
        self._free = max_connections
        # The threads that wait for a free connection, the longest first. A
        # connection goes straight to the first of them: a thread that ends one
        # request and starts the next would otherwise overtake them every time.
        self._waiting: deque[SimpleQueue[None]] = deque()
        self._lent: set[httpx.Client] = set()
        # The oldest first, each with the time of its return.
        self._idle: deque[tuple[float, httpx.Client]] = deque()
        self._idle.append((monotonic(), httpx.Client(**self._client_kwargs)))

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        with self._lend(kwargs) as client:
            return client.request(method, url, **kwargs)

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        with self._lend(kwargs) as client:
            return client.get(url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        with self._lend(kwargs) as client:
            return client.post(url, **kwargs)

    def delete(self, url: str, **kwargs: Any) -> httpx.Response:
        with self._lend(kwargs) as client:
            return client.delete(url, **kwargs)

    @contextmanager
    def stream(self, method: str, url: str, **kwargs: Any) -> Iterator[httpx.Response]:
        with self._lend(kwargs) as client, client.stream(method, url, **kwargs) as response:
            yield response

    def close(self) -> None:
        with self._lock:
            self._closed = True
            clients = [*self._lent, *(client for _, client in self._idle)]
            self._idle.clear()
            while self._waiting:
                self._free -= 1
                self._waiting.popleft().put(None)
        for client in clients:
            client.close()

    @contextmanager
    def _lend(self, request_kwargs: dict[str, Any]) -> Iterator[httpx.Client]:
        self._start_turn(httpx.Timeout(request_kwargs.get("timeout", self.timeout)).as_dict()["pool"])
        try:
            client = self._take()
            reusable = False
            try:
                yield client
                reusable = True
            finally:
                # An interrupted request can leave its client unusable.
                self._give_back(client, reusable=reusable)
        finally:
            self._end_turn()

    def _start_turn(self, timeout_s: float | None) -> None:
        # Made first, because it can start the garbage collector, and that can
        # free the connection this thread would otherwise wait for.
        turn: SimpleQueue[None] = SimpleQueue()
        with self._lock:
            # After close(), nobody waits: ``_take`` refuses the request.
            if self._free > 0 or self._closed:
                self._free -= 1
                return
            self._waiting.append(turn)
        try:
            turn.get(timeout=None if timeout_s is None else max(timeout_s, 0))
        except BaseException as error:
            with self._lock:
                if turn in self._waiting:
                    self._waiting.remove(turn)
                else:
                    self._end_turn()
            if isinstance(error, Empty):
                raise httpx.PoolTimeout("Timed out waiting for a free connection") from None
            raise

    def _end_turn(self) -> None:
        with self._lock:
            if self._waiting:
                self._waiting.popleft().put(None)
            else:
                self._free += 1

    def _take(self) -> httpx.Client:
        expired = []
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot send a request, as the client has been closed.")
            while self._idle and monotonic() - self._idle[0][0] >= _IDLE_LIMIT_S:
                expired.append(self._idle.popleft()[1])
            client = self._idle.pop()[1] if self._idle else httpx.Client(**self._client_kwargs)
            self._lent.add(client)
        for old in expired:
            old.close()
        return client

    def _give_back(self, client: httpx.Client, *, reusable: bool) -> None:
        with self._lock:
            self._lent.discard(client)
            if reusable and not self._closed:
                self._idle.append((monotonic(), client))
                return
        client.close()
