"""Transport failures surface as ``SIEConnectionError`` without echoing request data."""

from __future__ import annotations

import ast
import asyncio
import logging
import socket
import threading
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import aiohttp
import httpx
import pytest
import sie_sdk.client
import sie_sdk.client.async_
import sie_sdk.client.sync
from sie_sdk import SIEAsyncClient, SIEClient
from sie_sdk.client._shared import transport_failure_message
from sie_sdk.client.errors import SIEConnectionError, SIEError

BASE = "http://gateway.test"
# Stands in for text a transport error can quote, such as a header value.
ECHOED = "fake-echoed-secret"
# A base URL with userinfo and a token query: neither may reach a message.
CREDENTIALED_BASE = "https://u:p@gateway.test/?token=fake-token-value"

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


async def _collect(stream: Any) -> list[Any]:
    return [chunk async for chunk in stream]


_ASYNC_CALLS: dict[str, Callable[[SIEAsyncClient], Awaitable[Any]]] = {
    "pool_on_first_use": lambda c: c.encode("m", {"text": "hi"}),
    "create_pool": lambda c: c.create_pool("p", {"l4": 1}),
    "get_pool": lambda c: c.get_pool("p"),
    "delete_pool": lambda c: c.delete_pool("p"),
    "encode": lambda c: c.encode("m", {"text": "hi"}),
    "list_models": lambda c: c.list_models(),
    "estimate": lambda c: c.estimate("/v1/encode/m", {"items": [{"text": "hi"}]}),
    "recommend": lambda c: c.recommend("dense"),
    "get_model": lambda c: c.get_model("m"),
    "get_capacity": lambda c: c.get_capacity(),
    "score": lambda c: c.score("m", {"text": "q"}, [{"text": "hi"}]),
    "generate": lambda c: c.generate("m", "hi", max_new_tokens=4),
    "responses": lambda c: c.responses("m", "hi"),
    "chat_completions": lambda c: c.chat_completions("m", [{"role": "user", "content": "hi"}]),
    "stream_generate": lambda c: _collect(c.stream_generate("m", "hi", max_new_tokens=4)),
    "extract": lambda c: c.extract("m", {"text": "hi"}, labels=["person"]),
    "jobs_get": lambda c: c.jobs.get("j"),
    "files_upload": lambda c: c.files.upload(b"{}\n", filename="batch.jsonl"),
    "files_content": lambda c: c.files.content("f"),
}


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.LocalProtocolError(f"Illegal header value b'{ECHOED}'", request=request)


def _assert_scrubbed(error: BaseException, method: str, path: str) -> None:
    assert type(error) is SIEConnectionError
    assert str(error) == f"Request failed (LocalProtocolError) for {method} {BASE}{path}"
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


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("site", list(_SITES))
async def test_async_transport_error_is_wrapped_without_its_text(site: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # aiohttp's InvalidURL text is the full URL it was given.
    async def refuse(*_args: object, **_kwargs: object) -> None:
        raise aiohttp.InvalidURL(f"http://u:p@gateway.test/?token={ECHOED}")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refuse)
    method, path, _ = _SITES[site]
    pool = {"name": "p", "gpus": {"l4": 1}} if site == "pool_on_first_use" else None
    async with SIEAsyncClient(BASE, pool=pool) as client:
        with pytest.raises(SIEError) as raised:
            await _ASYNC_CALLS[site](client)
    for text in (str(raised.value), repr(raised.value)):
        assert ECHOED not in text
        assert "u:p" not in text
    assert f"(InvalidURL) for {method} {BASE}{path}" in str(raised.value)
    assert isinstance(raised.value.__cause__, aiohttp.InvalidURL)


@pytest.fixture
def closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_sync_ref_read_failure_names_no_part_of_the_ref(closed_port: int) -> None:
    with SIEClient(BASE) as client:
        with pytest.raises(SIEConnectionError) as raised:
            client.jobs._read_ref(f"http://127.0.0.1:{closed_port}/bucket/chunk-0?signature={ECHOED}")
    assert str(raised.value) == "Request failed (ConnectError) for GET <payload ref>"
    assert ECHOED not in repr(raised.value)
    assert isinstance(raised.value.__cause__, httpx.ConnectError)


async def test_async_ref_read_failure_names_no_part_of_the_ref(closed_port: int) -> None:
    async with SIEAsyncClient(BASE) as client:
        with pytest.raises(SIEConnectionError) as raised:
            await client.jobs._read_ref(f"http://127.0.0.1:{closed_port}/bucket/chunk-0?signature={ECHOED}")
    assert str(raised.value).startswith("Request failed (")
    assert str(raised.value).endswith(") for GET <payload ref>")
    assert ECHOED not in repr(raised.value)
    assert raised.value.__cause__ is not None


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_an_api_key_with_a_control_character_fails_construction(client_class: type[Any]) -> None:
    with pytest.raises(ValueError, match="api_key contains a control character") as raised:
        client_class(BASE, api_key="fake-key-first-line\nfake-key-second-line")
    assert "fake-key" not in str(raised.value)
    assert "fake-key" not in repr(raised.value)


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_an_environment_api_key_with_a_control_character_fails_construction(
    client_class: type[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIE_BASE_URL", BASE)
    monkeypatch.setenv("SIE_API_KEY", "fake-key-first-line\rfake-key-second-line")
    with pytest.raises(ValueError, match="api_key contains a control character") as raised:
        client_class()
    assert "fake-key" not in str(raised.value)


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_a_rejected_base_url_is_shown_without_its_userinfo(client_class: type[Any]) -> None:
    with pytest.raises(ValueError, match=r"got 'ftp://\*\*\*@gateway\.test/'") as raised:
        client_class("ftp://u:p@gateway.test/", api_key="")
    assert "u:p" not in str(raised.value)


def _assert_credentials_absent(error: BaseException) -> None:
    for text in (str(error), repr(error)):
        assert "u:p" not in text
        assert "token" not in text


@pytest.mark.parametrize("call", ["list_models", "encode"])
def test_sync_connect_failure_hides_base_url_credentials(call: str) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"connect failed for {CREDENTIALED_BASE}", request=request)

    with httpx.Client(base_url=CREDENTIALED_BASE, transport=httpx.MockTransport(refuse)) as transport:
        client = SIEClient(CREDENTIALED_BASE, api_key="fake-key", http_client=transport)
        with pytest.raises(SIEConnectionError) as raised:
            if call == "encode":
                client.encode("m", {"text": "hi"}, wait_for_capacity=False)
            else:
                client.list_models()
    method, path, _ = _SITES[call]
    # A base URL with userinfo fails the origin check before the transport is reached.
    assert str(raised.value) == f"Request failed (RequestError) for {method} https://gateway.test{path}"
    _assert_credentials_absent(raised.value)
    assert isinstance(raised.value.__cause__, httpx.RequestError)


@pytest.mark.parametrize("call", ["list_models", "encode"])
async def test_async_connect_failure_hides_base_url_credentials(call: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def refuse(*_args: object, **_kwargs: object) -> None:
        raise aiohttp.ClientConnectionError(f"connect failed for {CREDENTIALED_BASE}")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refuse)
    async with SIEAsyncClient(CREDENTIALED_BASE, api_key="fake-key") as client:
        with pytest.raises(SIEConnectionError) as raised:
            if call == "encode":
                await client.encode("m", {"text": "hi"}, wait_for_capacity=False)
            else:
                await client.list_models()
    method, path, _ = _SITES[call]
    assert f"(ClientConnectionError) for {method} https://gateway.test{path}" in str(raised.value)
    _assert_credentials_absent(raised.value)
    assert isinstance(raised.value.__cause__, aiohttp.ClientConnectionError)


def test_sync_control_characters_in_a_pool_name_do_not_reach_the_message() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connect failed", request=request)

    with httpx.Client(base_url=BASE, transport=httpx.MockTransport(refuse)) as transport:
        client = SIEClient(BASE, http_client=transport)
        with pytest.raises(SIEError) as raised:
            client.create_pool("p\r\nforged", {"l4": 1})
    assert str(raised.value) == (
        "Failed to create pool 'pforged': connection error (ConnectError) for POST http://gateway.test/v1/pools"
    )


async def test_async_control_characters_in_a_pool_name_do_not_reach_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refuse(*_args: object, **_kwargs: object) -> None:
        raise aiohttp.ClientConnectionError("connect failed")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refuse)
    async with SIEAsyncClient(BASE) as client:
        with pytest.raises(SIEError) as raised:
            await client.create_pool("p\r\nforged", {"l4": 1})
    assert str(raised.value) == (
        "Failed to create pool 'pforged': connection error (ClientConnectionError) for POST http://gateway.test/v1/pools"
    )


def _assert_pool_logs_are_clean(caplog: pytest.LogCaptureFixture, *expected: str) -> None:
    for record in caplog.records:
        assert not any(char in record.getMessage() for char in "\r\n\x1b"), record.getMessage()
    for text in expected:
        assert text in caplog.text


def test_sync_control_characters_in_a_pool_name_do_not_reach_a_log_line(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    caplog.set_level(logging.DEBUG, logger="sie_sdk")
    monkeypatch.setattr(sie_sdk.client.sync, "DEFAULT_LEASE_RENEWAL_INTERVAL_S", 0)
    stop = threading.Event()

    def renew(*_args: object, **_kwargs: object) -> httpx.Response:
        stop.set()
        return httpx.Response(500)

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connect failed", request=request)

    with httpx.Client(base_url=BASE, transport=httpx.MockTransport(refuse)) as transport:
        client = SIEClient(BASE, http_client=transport)
        with pytest.raises(SIEError):
            client.create_pool("p\r\nforged", {"l4": 1})
        monkeypatch.setattr(client._client, "post", renew)
        client._pool_lease_renewal_loop("p\r\nforged", stop)
    _assert_pool_logs_are_clean(caplog, "Creating/updating pool 'pforged'", "Failed to renew lease for pool 'pforged'")


async def test_async_control_characters_in_a_pool_name_do_not_reach_a_log_line(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    caplog.set_level(logging.DEBUG, logger="sie_sdk")
    monkeypatch.setattr(sie_sdk.client.async_, "DEFAULT_LEASE_RENEWAL_INTERVAL_S", 0)

    async def refuse(*_args: object, **_kwargs: object) -> None:
        raise aiohttp.ClientConnectionError("connect failed")

    renewals = iter([httpx.Response(500)])

    async def renew(*_args: object, **_kwargs: object) -> httpx.Response:
        reply = next(renewals, None)
        if reply is None:
            raise asyncio.CancelledError
        return reply

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refuse)
    async with SIEAsyncClient(BASE) as client:
        with pytest.raises(SIEError):
            await client.create_pool("p\r\nforged", {"l4": 1})
        monkeypatch.setattr(client, "_post", renew)
        await client._pool_lease_renewal_loop("p\r\nforged")
    _assert_pool_logs_are_clean(caplog, "Creating/updating pool 'pforged'", "Failed to renew lease for pool 'pforged'")


@pytest.mark.parametrize(
    ("base_url", "path", "expected"),
    [
        (CREDENTIALED_BASE, "/v1/models/m\x1b[2J", "GET https://gateway.test/v1/models/m[2J"),
        (BASE, "/v1/files?purpose=batch", "GET http://gateway.test/v1/files"),
        (BASE, "wss://u:p@other.test:8443/v1/ws?token=x", "GET wss://other.test:8443/v1/ws"),
        (BASE, None, "GET <payload ref>"),
    ],
)
def test_the_formatter_keeps_only_type_method_origin_and_path(base_url: str, path: str | None, expected: str) -> None:
    error = ValueError(f"text that names {CREDENTIALED_BASE}")
    message = transport_failure_message(error, "GET", base_url, path, summary="Failed", hint="Try again.")
    assert message == f"Failed (ValueError) for {expected}. Try again."


_LOG_METHODS = frozenset({"debug", "info", "warning", "error", "exception", "critical", "log"})
_URL_NAMES = frozenset({"url", "base_url", "_base_url"})


def _exception_scopes(tree: ast.AST) -> Iterator[tuple[str, list[ast.stmt]]]:
    """Each name bound to an exception, with the statements that can read it."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.name:
            yield node.name, node.body
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if arg.annotation is not None and "Exception" in ast.unparse(arg.annotation):
                    yield arg.arg, node.body


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _exception_text_uses(tree: ast.AST) -> Iterator[int]:
    for name, body in _exception_scopes(tree):
        for node in (sub for stmt in body for sub in ast.walk(stmt)):
            if isinstance(node, ast.FormattedValue) and _is_name(node.value, name):
                yield node.lineno
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in {"str", "repr", "format"}:
                    if node.args and _is_name(node.args[0], name):
                        yield node.lineno
                is_log = (isinstance(func, ast.Attribute) and func.attr in _LOG_METHODS) or (
                    isinstance(func, ast.Name) and func.id.startswith("log")
                )
                if is_log and any(_is_name(arg, name) for arg in node.args[1:]):
                    yield node.lineno


def _raw_url_uses(tree: ast.AST) -> Iterator[int]:
    for node in ast.walk(tree):
        if isinstance(node, ast.FormattedValue):
            value = node.value
            if (isinstance(value, ast.Name) and value.id in _URL_NAMES) or (
                isinstance(value, ast.Attribute) and value.attr in _URL_NAMES
            ):
                yield node.lineno


_CLIENT_SOURCES = sorted(Path(sie_sdk.client.__file__).parent.glob("*.py"))


@pytest.mark.parametrize("source", _CLIENT_SOURCES, ids=lambda path: path.name)
def test_no_client_message_or_log_carries_an_exception_text_or_raw_url(source: Path) -> None:
    """Sibling sweep: every transport message goes through ``transport_failure_message``.

    An exception's own text can quote a header value or a full URL, and a
    ``base_url`` can carry userinfo. Neither may be formatted into a message
    or log line in the client sources.
    """
    tree = ast.parse(source.read_text())
    assert not sorted({*_exception_text_uses(tree)}), "exception text formatted into a message or log"
    assert not sorted({*_raw_url_uses(tree)}), "raw URL formatted into a message"
