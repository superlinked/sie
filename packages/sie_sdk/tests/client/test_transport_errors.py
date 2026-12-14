"""Transport failures surface as ``SIEConnectionError`` without echoing request data."""

from __future__ import annotations

import socket
import threading
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
from sie_sdk import SIEAsyncClient, SIEClient
from sie_sdk.client.errors import SIEConnectionError

BASE = "http://gateway.test"
# Stands in for text a transport error can quote, such as a header value.
ECHOED = "fake-echoed-secret"

_SITES: dict[str, tuple[str, str, Callable[[SIEClient], Any]]] = {
    "pool_on_first_use": ("POST", "/v1/pools", lambda c: c.encode("m", {"text": "hi"})),
    "create_pool": ("POST", "/v1/pools", lambda c: c.create_pool("p", {"l4": 1})),
    "get_pool": ("GET", "/v1/pools/p", lambda c: c.get_pool("p")),
    "delete_pool": ("DELETE", "/v1/pools/p", lambda c: c.delete_pool("p")),
    "encode": ("POST", "/v1/encode/m", lambda c: c.encode("m", {"text": "hi"})),
    "list_models": ("GET", "/v1/models", lambda c: c.list_models()),
    "estimate": ("POST", "/v1/estimate", lambda c: c.estimate("/v1/encode/m", {"items": [{"text": "hi"}]})),
    "recommend": ("POST", "/v1/recommend", lambda c: c.recommend("dense")),
    "get_model": ("GET", "/v1/models/m", lambda c: c.get_model("m")),
    "get_capacity": ("GET", "/health", lambda c: c.get_capacity()),
    "score": ("POST", "/v1/score/m", lambda c: c.score("m", {"text": "q"}, [{"text": "hi"}])),
    "generate": ("POST", "/v1/generate/m", lambda c: c.generate("m", "hi", max_new_tokens=4)),
    "responses": ("POST", "/v1/responses", lambda c: c.responses("m", "hi")),
    "chat_completions": (
        "POST",
        "/v1/chat/completions",
        lambda c: c.chat_completions("m", [{"role": "user", "content": "hi"}]),
    ),
    "stream_generate": ("POST", "/v1/generate/m", lambda c: list(c.stream_generate("m", "hi", max_new_tokens=4))),
    "extract": ("POST", "/v1/extract/m", lambda c: c.extract("m", {"text": "hi"}, labels=["person"])),
    "jobs_get": ("GET", "/v1/jobs/j", lambda c: c.jobs.get("j")),
    "files_upload": ("POST", "/v1/files", lambda c: c.files.upload(b"{}\n", filename="batch.jsonl")),
    "files_content": ("GET", "/v1/files/f/content", lambda c: c.files.content("f")),
}


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.LocalProtocolError(f"Illegal header value b'{ECHOED}'", request=request)


def _assert_scrubbed(error: BaseException, method: str, path: str) -> None:
    assert type(error) is SIEConnectionError
    assert str(error) == f"Request failed (LocalProtocolError) for {method} {path}"
    assert ECHOED not in str(error)
    assert ECHOED not in repr(error)
    assert isinstance(error.__cause__, httpx.LocalProtocolError)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("site", list(_SITES))
def test_sync_transport_error_is_wrapped_without_its_text(site: str) -> None:
    method, path, call = _SITES[site]
    pool = {"name": "p", "gpus": {"l4": 1}} if site == "pool_on_first_use" else None
    with httpx.Client(base_url=BASE, transport=httpx.MockTransport(_refuse)) as transport:
        client = SIEClient(BASE, http_client=transport, pool=pool)
        with pytest.raises(SIEConnectionError) as raised:
            call(client)
    _assert_scrubbed(raised.value, method, path)


@pytest.fixture
def closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_sync_ref_read_failure_names_the_path_but_not_the_query(closed_port: int) -> None:
    with SIEClient(BASE) as client:
        with pytest.raises(SIEConnectionError) as raised:
            client.jobs._read_ref(f"http://127.0.0.1:{closed_port}/bucket/chunk-0?signature={ECHOED}")
    assert str(raised.value) == "Request failed (ConnectError) for GET /bucket/chunk-0"
    assert ECHOED not in repr(raised.value)
    assert isinstance(raised.value.__cause__, httpx.ConnectError)


async def test_async_ref_read_failure_names_the_path_but_not_the_query(closed_port: int) -> None:
    async with SIEAsyncClient(BASE) as client:
        with pytest.raises(SIEConnectionError) as raised:
            await client.jobs._read_ref(f"http://127.0.0.1:{closed_port}/bucket/chunk-0?signature={ECHOED}")
    assert str(raised.value).startswith("Request failed (")
    assert str(raised.value).endswith(") for GET /bucket/chunk-0")
    assert ECHOED not in repr(raised.value)
    assert raised.value.__cause__ is not None


@pytest.fixture
def listening_url() -> Iterator[str]:
    """A server that accepts connections and never answers."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    accepted: list[socket.socket] = []

    def accept() -> None:
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            accepted.append(conn)

    threading.Thread(target=accept, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.getsockname()[1]}"
    finally:
        server.close()
        for conn in accepted:
            conn.close()


@pytest.mark.parametrize("call", ["list_models", "encode"])
def test_a_malformed_api_key_never_reaches_the_error(listening_url: str, call: str) -> None:
    first, second = "fake-key-first-line", "fake-key-second-line"
    with SIEClient(listening_url, api_key=f"{first}\n{second}") as client:
        with pytest.raises(SIEConnectionError) as raised:
            _SITES[call][2](client)
    for text in (str(raised.value), repr(raised.value)):
        assert first not in text
        assert second not in text
    assert isinstance(raised.value.__cause__, httpx.LocalProtocolError)
