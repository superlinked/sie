"""HTTP connections of the synchronous client."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from http.cookiejar import CookieJar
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
        self._slots = threading.BoundedSemaphore(max_connections)
        self._lock = threading.Lock()
        self._closed = False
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
        for client in clients:
            client.close()

    @contextmanager
    def _lend(self, request_kwargs: dict[str, Any]) -> Iterator[httpx.Client]:
        wait_s = httpx.Timeout(request_kwargs.get("timeout", self.timeout)).as_dict()["pool"]
        if not self._slots.acquire(timeout=wait_s):
            raise httpx.PoolTimeout("Timed out waiting for a free connection")
        try:
            client = self._take()
            try:
                yield client
            finally:
                self._give_back(client)
        finally:
            self._slots.release()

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

    def _give_back(self, client: httpx.Client) -> None:
        with self._lock:
            self._lent.discard(client)
            if not self._closed:
                self._idle.append((monotonic(), client))
