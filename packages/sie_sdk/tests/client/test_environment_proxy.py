"""Both clients send through the proxy that the environment names.

Each client talks to a gateway host that does not resolve, so a request can
only be answered by the recording proxy on the loopback interface.
"""

from __future__ import annotations

import base64
import json
import threading
import traceback
from collections.abc import Awaitable, Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import pytest
from sie_sdk import SIEAsyncClient, SIEClient, SIEConnectionError
from sie_sdk.client._shared import environment_proxy

_GATEWAY = "http://gateway.test:8080"
_VARIABLES = ("http_proxy", "https_proxy", "all_proxy", "no_proxy", "ws_proxy", "wss_proxy")


class _Proxy:
    """An HTTP proxy that answers each request itself and records it."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _answer(self) -> None:
                sent = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                proxy.requests.append((self.command, self.path, {k.lower(): v for k, v in self.headers.items()}))
                content_type, body = _reply(self.path, streamed=b'"stream":true' in sent.replace(b" ", b""))
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self._answer()

            def do_POST(self) -> None:
                self._answer()

            def do_DELETE(self) -> None:
                self._answer()

            def do_CONNECT(self) -> None:
                proxy.requests.append((self.command, self.path, {k.lower(): v for k, v in self.headers.items()}))
                self.send_response(407)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()
        self.address = f"127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _reply(url: str, *, streamed: bool) -> tuple[str, bytes]:
    if streamed:
        chunk = {"request_id": "r", "seq": 0, "text_delta": "ok", "done": True}
        return "text/event-stream", f"data: {json.dumps(chunk)}\n\n".encode()
    if "/encode/" in url:
        items = [{"id": "a", "dense": {"dims": 1, "values": np.zeros(1, dtype=np.float32)}}]
        return "application/msgpack", msgpack.packb({"model": "m", "items": items}, use_bin_type=True)
    if "/score/" in url:
        scores = [{"item_id": "a", "score": 0.5, "rank": 0}]
        return "application/msgpack", msgpack.packb({"model": "m", "scores": scores}, use_bin_type=True)
    if "/extract/" in url:
        return "application/msgpack", msgpack.packb({"model": "m", "items": [{"id": "a"}]}, use_bin_type=True)
    if "/generate/" in url:
        return "application/json", json.dumps({"model": "m", "text": "ok"}).encode()
    if url.endswith("/models"):
        return "application/json", json.dumps({"models": []}).encode()
    if url.endswith("/ref"):
        return "application/octet-stream", b"chunk"
    return "application/json", json.dumps({"id": "x", "status": "queued", "choices": [], "output": []}).encode()


@pytest.fixture
def proxy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[_Proxy]:
    for name in _VARIABLES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("NETRC", str(tmp_path / "no-netrc"))
    server = _Proxy()
    yield server
    server.close()


async def _stream(client: SIEAsyncClient) -> None:
    async for _ in client.stream_generate("m", "hi", max_new_tokens=4):
        pass


_MESSAGES = [{"role": "user", "content": "hi"}]
_CALLS: dict[str, tuple[Callable[[SIEClient], Any], Callable[[SIEAsyncClient], Awaitable[Any]]]] = {
    "encode": (lambda c: c.encode("m", {"text": "hi"}), lambda c: c.encode("m", {"text": "hi"})),
    "score": (
        lambda c: c.score("m", {"text": "q"}, [{"text": "a"}]),
        lambda c: c.score("m", {"text": "q"}, [{"text": "a"}]),
    ),
    "extract": (
        lambda c: c.extract("m", {"text": "hi"}, labels=["person"]),
        lambda c: c.extract("m", {"text": "hi"}, labels=["person"]),
    ),
    "generate": (
        lambda c: c.generate("m", "hi", max_new_tokens=4),
        lambda c: c.generate("m", "hi", max_new_tokens=4),
    ),
    "stream_generate": (lambda c: list(c.stream_generate("m", "hi", max_new_tokens=4)), _stream),
    "chat_completions": (lambda c: c.chat_completions("m", _MESSAGES), lambda c: c.chat_completions("m", _MESSAGES)),
    "responses": (lambda c: c.responses("m", "hi"), lambda c: c.responses("m", "hi")),
    "list_models": (lambda c: c.list_models(), lambda c: c.list_models()),
    "jobs.submit": (
        lambda c: c.jobs.submit(source=["a"], model="m"),
        lambda c: c.jobs.submit(source=["a"], model="m"),
    ),
    "files.delete": (lambda c: c.files.delete("file-1"), lambda c: c.files.delete("file-1")),
    "a payload ref": (
        lambda c: c.jobs._fetch_ref("http://store.test/ref"),
        lambda c: c.jobs._fetch_ref("http://store.test/ref"),
    ),
}


@pytest.mark.parametrize("variable", ["HTTP_PROXY", "http_proxy", "ALL_PROXY"])
@pytest.mark.parametrize("call", _CALLS)
async def test_both_clients_send_through_the_proxy(
    proxy: _Proxy, monkeypatch: pytest.MonkeyPatch, variable: str, call: str
) -> None:
    monkeypatch.setenv(variable, f"http://{proxy.address}")
    sync_call, async_call = _CALLS[call]
    client = SIEClient(_GATEWAY)
    try:
        sync_call(client)
    finally:
        client.close()
    sent = [(method, url) for method, url, _ in proxy.requests]
    proxy.requests.clear()
    async with SIEAsyncClient(_GATEWAY) as async_client:
        await async_call(async_client)
    assert len(sent) == 1
    assert sent[0][1].startswith(("http://gateway.test:8080/v1/", "http://store.test/ref"))
    assert [(method, url) for method, url, _ in proxy.requests] == sent


@pytest.mark.parametrize("no_proxy", ["gateway.test", ".test", "gateway.test:8080", "*", "other, gateway.test"])
async def test_async_client_does_not_use_the_proxy_for_a_no_proxy_host(
    proxy: _Proxy, monkeypatch: pytest.MonkeyPatch, no_proxy: str
) -> None:
    monkeypatch.setenv("HTTP_PROXY", f"http://{proxy.address}")
    monkeypatch.setenv("NO_PROXY", no_proxy)
    async with SIEAsyncClient(_GATEWAY) as client:
        with pytest.raises(SIEConnectionError):
            await client.list_models()
    assert proxy.requests == []


async def test_async_client_authenticates_at_the_proxy_only(proxy: _Proxy, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", f"http://user:p%40ss@{proxy.address}")
    async with SIEAsyncClient(_GATEWAY, api_key="sie-key") as client:
        await client.encode("m", {"text": "hi"})
    ((_, _, headers),) = proxy.requests
    assert headers["proxy-authorization"] == "Basic " + base64.b64encode(b"user:p@ss").decode()
    assert headers["authorization"] == "Bearer sie-key"


@pytest.mark.parametrize("api_key", ["sie-key", ""])
async def test_netrc_never_reaches_the_server(
    proxy: _Proxy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, api_key: str
) -> None:
    netrc = tmp_path / "netrc"
    netrc.write_text("machine gateway.test login other password secret\n")
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))
    monkeypatch.setenv("HTTP_PROXY", f"http://{proxy.address}")
    async with SIEAsyncClient(_GATEWAY, api_key=api_key) as client:
        await client.encode("m", {"text": "hi"})
    ((_, _, headers),) = proxy.requests
    assert headers.get("authorization") == (f"Bearer {api_key}" if api_key else None)


async def test_https_goes_through_a_tunnel_and_no_error_shows_the_proxy_password(
    proxy: _Proxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", f"http://user:proxy-secret@{proxy.address}")
    async with SIEAsyncClient("https://gateway.test", api_key="sie-key") as client:
        with pytest.raises(SIEConnectionError) as raised:
            await client.encode("m", {"text": "hi"}, wait_for_capacity=False)
    assert {(method, target) for method, target, _ in proxy.requests} == {("CONNECT", "gateway.test:443")}
    assert all("authorization" not in headers for _, _, headers in proxy.requests)
    assert "proxy-secret" not in "".join(traceback.format_exception(raised.value))


@pytest.mark.parametrize("value", ["socks5://proxy.test:1080", "socks4a://proxy.test:1080"])
def test_a_proxy_the_async_client_cannot_use_is_named_and_left_out(
    proxy: _Proxy, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, value: str
) -> None:
    monkeypatch.setenv("ALL_PROXY", value.replace("//", "//user:proxy-secret@"))
    assert environment_proxy(_GATEWAY) is None
    assert value.partition(":")[0] in caplog.text
    assert "proxy-secret" not in caplog.text


@pytest.mark.parametrize(
    ("url", "environment", "expected"),
    [
        ("http://gateway.test", {}, None),
        ("http://gateway.test", {"HTTPS_PROXY": "http://p:1"}, None),
        ("https://gateway.test", {"HTTPS_PROXY": "http://p:1", "HTTP_PROXY": "http://q:1"}, "http://p:1"),
        ("https://gateway.test", {"ALL_PROXY": "http://a:1", "HTTPS_PROXY": "http://p:1"}, "http://p:1"),
        ("https://gateway.test", {"HTTPS_PROXY": "p:3128"}, "http://p:3128"),
        ("http://[::1]:8080", {"HTTP_PROXY": "http://p:1", "NO_PROXY": "::1"}, None),
        ("http://notgateway.test", {"HTTP_PROXY": "http://p:1", "NO_PROXY": "gateway.test"}, "http://p:1"),
    ],
)
def test_environment_proxy(
    proxy: _Proxy, monkeypatch: pytest.MonkeyPatch, url: str, environment: dict[str, str], expected: str | None
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    chosen = environment_proxy(url)
    assert chosen == (None if expected is None else (expected, None))


def test_an_invalid_proxy_is_refused_without_its_value(proxy: _Proxy, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://user:proxy-secret@[bad")
    with pytest.raises(ValueError, match="proxy") as raised:
        SIEAsyncClient(_GATEWAY)
    assert "proxy-secret" not in "".join(traceback.format_exception(raised.value))
