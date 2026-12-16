"""Transport failures surface as ``SIEConnectionError`` without echoing request data."""

from __future__ import annotations

import ast
import asyncio
import logging
import re
import socket
import threading
import traceback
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
from sie_sdk.client._shared import (
    modal_continuation_path,
    request_matches_base_url_origin,
    safe_label,
    transport_failure_message,
    websocket_matches_base_url_origin,
)
from sie_sdk.client.errors import SIEConnectionError, SIEError

BASE = "http://gateway.test"
# Stands in for text a transport error can quote, such as a header value.
ECHOED = "fake-echoed-secret"
# A base URL with a token in its userinfo, which may not reach a message. It
# carries no API key: a client refuses userinfo together with one.
CREDENTIALED_BASE = "https://u:p-fake-token-value@gateway.test/"
# A URL with userinfo and a token query, for the formatter alone: a client
# refuses a base URL with a query.
QUERY_URL = "https://u:p@gateway.test/?token=fake-token-value"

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
        with pytest.raises(SIEConnectionError) as raised:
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


# httpx sends header values as ASCII and quoted a key with any other
# character in its UnicodeEncodeError, whose object held the whole
# "Bearer <key>". Such a key is refused like one with a control character,
# from the argument, from SIE_API_KEY and with a configured http_client.
_NON_ASCII_KEYS = ["\u201cfake-key\u201d", "fake-key\u00a0tail", "fake-key-\u00e9"]


def _assert_key_refused_quietly(raised: pytest.ExceptionInfo[ValueError]) -> None:
    assert "fake-key" not in str(raised.value)
    assert "fake-key" not in repr(raised.value)
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None


@pytest.mark.parametrize("key", _NON_ASCII_KEYS)
@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_a_non_ascii_api_key_fails_construction(client_class: type[Any], key: str) -> None:
    with pytest.raises(ValueError, match="api_key must be ASCII") as raised:
        client_class(BASE, api_key=key)
    _assert_key_refused_quietly(raised)


@pytest.mark.parametrize("key", _NON_ASCII_KEYS)
@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_a_non_ascii_environment_api_key_fails_construction(
    client_class: type[Any], monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    monkeypatch.setenv("SIE_BASE_URL", BASE)
    monkeypatch.setenv("SIE_API_KEY", key)
    with pytest.raises(ValueError, match="api_key must be ASCII") as raised:
        client_class()
    _assert_key_refused_quietly(raised)


def test_a_non_ascii_api_key_with_an_http_client_fails_construction() -> None:
    http = httpx.Client(base_url=BASE)
    try:
        with pytest.raises(ValueError, match="api_key must be ASCII") as raised:
            SIEClient(BASE, api_key=_NON_ASCII_KEYS[0], http_client=http)
        _assert_key_refused_quietly(raised)
        assert "Authorization" not in http.headers
    finally:
        http.close()


@pytest.mark.parametrize(
    ("base_url", "shown"),
    [
        ("ftp://u:p@gateway.test/", "got 'ftp://gateway.test'"),
        ("htps://gateway.test/v1?token=fake-token-value", "got 'htps://gateway.test'"),
        ("htps://gateway.test/?api_key=fake-key-value", "got 'htps://gateway.test'"),
        ("ftp://gateway.test/#fake-fragment", "got 'ftp://gateway.test'"),
        ("ftp://u%3Afake:s%40cret@gateway.test/", "got 'ftp://gateway.test'"),
        ("ftp://[::1]:2121/", "got 'ftp://[::1]:2121'"),
        ("ftp://gateway.test\r\nforged:21/", "got 'ftp://gateway.testforged:21'"),
        ("admin:fake-secret@localhost:8080", "got a value that is not shown"),
        ("u:p@gateway.test/?token=fake-token-value", "got a value that is not shown"),
        # The host and port are part of a password with an unencoded "/".
        ("https://admin:12345/fake@gateway.test", "got a value that is not shown"),
        ("https://u:fake-pa/ss@gateway.test", "got a value that is not shown"),
        # urlsplit refuses a netloc that NFKC normalization changes, and quotes it.
        ("https://u:fake\uff20secret@gateway.test/", "got a value that is not shown"),
        ("https://u:fake\u2100secret@gateway.test/", "got a value that is not shown"),
        ("http://[::1/fake", "got a value that is not shown"),
    ],
)
@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_a_rejected_base_url_shows_only_its_scheme_host_and_port(
    client_class: type[Any], base_url: str, shown: str
) -> None:
    with pytest.raises(ValueError, match="base_url must be an absolute") as raised:
        client_class(base_url, api_key="")
    message = str(raised.value)
    assert message.endswith(shown)
    # Nothing is chained, so a printed traceback shows no parser text either.
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None or raised.value.__suppress_context__
    printed = "".join(traceback.format_exception(raised.value))
    assert "\r" not in message
    assert "\n" not in message
    for secret in ("u:p", "u%3A", "admin", "12345", "fake", "token"):
        assert secret not in printed


# Server-supplied URLs that urlsplit refuses with a ValueError quoting the netloc.
_UNPARSABLE_SERVER_URLS = [
    "http://u:fake\uff20secret@gateway.test/v1?__modal_attempt_token=t",
    "http://u:fake\u2100secret@gateway.test/v1?__modal_attempt_token=t",
    "http://[::1/v1?__modal_attempt_token=t",
]


class _Redirect:
    status_code = 303
    content = b""
    text = ""

    def __init__(self, location: str) -> None:
        self.headers = {"Location": location}

    def json(self) -> Any:
        return None


@pytest.mark.parametrize("url", _UNPARSABLE_SERVER_URLS)
def test_an_unparsable_server_url_is_refused_without_raising(url: str) -> None:
    assert request_matches_base_url_origin(BASE, url) is False
    assert modal_continuation_path(BASE, _Redirect(url)) is None
    assert websocket_matches_base_url_origin(BASE, url.replace("http://", "ws://", 1)) is False


def test_a_label_loses_c0_c1_and_unicode_line_separators() -> None:
    assert safe_label("p\r\n\x1b\x7f\x85\x9b\u2028\u2029forged") == "pforged"


def _assert_credentials_absent(error: BaseException) -> None:
    for text in (str(error), repr(error)):
        assert "u:p" not in text
        assert "token" not in text


@pytest.mark.parametrize("call", ["list_models", "encode"])
def test_sync_connect_failure_hides_base_url_credentials(call: str, monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[str] = []

    def refuse(_transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        attempts.append(request.url.host)
        raise httpx.ConnectError(f"connect failed for {CREDENTIALED_BASE}", request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    # An explicit empty key keeps SIE_API_KEY from refusing the userinfo.
    with SIEClient(CREDENTIALED_BASE, api_key="") as client:
        with pytest.raises(SIEConnectionError) as raised:
            if call == "encode":
                client.encode("m", {"text": "hi"}, wait_for_capacity=False)
            else:
                client.list_models()
    method, path, _ = _SITES[call]
    assert attempts == ["gateway.test"]
    assert str(raised.value) == f"Failed to connect (ConnectError) for {method} https://gateway.test{path}"
    _assert_credentials_absent(raised.value)
    assert isinstance(raised.value.__cause__, httpx.ConnectError)


@pytest.mark.parametrize("call", ["list_models", "encode"])
async def test_async_connect_failure_hides_base_url_credentials(call: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def refuse(*_args: object, **_kwargs: object) -> None:
        raise aiohttp.ClientConnectionError(f"connect failed for {CREDENTIALED_BASE}")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refuse)
    async with SIEAsyncClient(CREDENTIALED_BASE, api_key="") as client:
        with pytest.raises(SIEConnectionError) as raised:
            if call == "encode":
                await client.encode("m", {"text": "hi"}, wait_for_capacity=False)
            else:
                await client.list_models()
    method, path, _ = _SITES[call]
    assert f"(ClientConnectionError) for {method} https://gateway.test{path}" in str(raised.value)
    _assert_credentials_absent(raised.value)
    assert isinstance(raised.value.__cause__, aiohttp.ClientConnectionError)


_REFUSED_POOL_NAME = (
    "pool name must not be empty, made only of dots, or hold '/', '\\', ';',"
    " a control character or a non-ASCII character"
)


# A pool name with a control character is refused before anything is sent,
# and the error does not repeat it.
def test_sync_control_characters_in_a_pool_name_do_not_reach_the_message() -> None:
    sent: list[httpx.Request] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        raise httpx.ConnectError("connect failed", request=request)

    with httpx.Client(base_url=BASE, transport=httpx.MockTransport(refuse)) as transport:
        client = SIEClient(BASE, http_client=transport)
        with pytest.raises(ValueError, match="pool name must not") as raised:
            client.create_pool("p\r\nforged", {"l4": 1})
    assert str(raised.value) == _REFUSED_POOL_NAME
    assert sent == []


async def test_async_control_characters_in_a_pool_name_do_not_reach_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[object] = []

    async def refuse(*args: object, **_kwargs: object) -> None:
        sent.append(args)
        raise aiohttp.ClientConnectionError("connect failed")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refuse)
    async with SIEAsyncClient(BASE) as client:
        with pytest.raises(ValueError, match="pool name must not") as raised:
            await client.create_pool("p\r\nforged", {"l4": 1})
    assert str(raised.value) == _REFUSED_POOL_NAME
    assert sent == []


_POOL_CREATIONS = ("pool_on_first_use", "create_pool")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("site", _POOL_CREATIONS)
def test_sync_refused_pool_creation_raises_a_connection_error(site: str) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connect failed", request=request)

    pool = {"name": "p", "gpus": {"l4": 1}} if site == "pool_on_first_use" else None
    with httpx.Client(base_url=BASE, transport=httpx.MockTransport(refuse)) as transport:
        client = SIEClient(BASE, http_client=transport, pool=pool)
        with pytest.raises(SIEError) as raised:
            _SITES[site][2](client)
    assert type(raised.value) is SIEConnectionError
    assert (
        str(raised.value)
        == "Failed to create pool 'p': connection error (ConnectError) for POST http://gateway.test/v1/pools"
    )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("site", _POOL_CREATIONS)
async def test_async_refused_pool_creation_raises_a_connection_error(
    site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_args: object, **_kwargs: object) -> None:
        raise aiohttp.ClientConnectionError("connect failed")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refuse)
    pool = {"name": "p", "gpus": {"l4": 1}} if site == "pool_on_first_use" else None
    async with SIEAsyncClient(BASE, pool=pool) as client:
        with pytest.raises(SIEError) as raised:
            await _ASYNC_CALLS[site](client)
    assert type(raised.value) is SIEConnectionError
    assert str(raised.value) == (
        "Failed to create pool 'p': connection error (ClientConnectionError) for POST http://gateway.test/v1/pools"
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
        with pytest.raises(ValueError, match="pool name must not"):
            client.create_pool("p\r\nforged", {"l4": 1})
        monkeypatch.setattr(client._client, "post", renew)
        client._pool_lease_renewal_loop("p\r\nforged", stop)
    assert not stop.is_set()
    _assert_pool_logs_are_clean(caplog, "Lease renewal for pool 'pforged' stopped: the pool name cannot be sent")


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
        with pytest.raises(ValueError, match="pool name must not"):
            await client.create_pool("p\r\nforged", {"l4": 1})
        monkeypatch.setattr(client, "_post", renew)
        await client._pool_lease_renewal_loop("p\r\nforged")
    assert next(renewals, None) is not None
    _assert_pool_logs_are_clean(caplog, "Lease renewal for pool 'pforged' stopped: the pool name cannot be sent")


_SERVER_STATE = "ready\x1b[2J\u2028\x85forged"
_POOL_LOG_LINES = ("Pool 'p' created/updated with state 'ready[2Jforged'",)


def _assert_server_state_is_clean(caplog: pytest.LogCaptureFixture) -> None:
    for record in caplog.records:
        assert not any(char in record.getMessage() for char in "\x1b\u2028\x85"), record.getMessage()
    for line in _POOL_LOG_LINES:
        assert line in caplog.text


def test_sync_a_server_pool_state_reaches_a_log_line_without_control_characters(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="sie_sdk")

    def created(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": {"state": _SERVER_STATE}})

    with httpx.Client(base_url=BASE, transport=httpx.MockTransport(created)) as transport:
        client = SIEClient(BASE, http_client=transport)
        client.create_pool("p", {"l4": 1}, bundle="b\u2028x")
        client.close()
    _assert_server_state_is_clean(caplog)
    assert "bundle=bx" in caplog.text


async def test_async_a_server_pool_state_reaches_a_log_line_without_control_characters(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    caplog.set_level(logging.DEBUG, logger="sie_sdk")

    async def created(*_args: object, **_kwargs: object) -> httpx.Response:
        return httpx.Response(200, json={"status": {"state": _SERVER_STATE}})

    async with SIEAsyncClient(BASE) as client:
        monkeypatch.setattr(client, "_post", created)
        await client.create_pool("p", {"l4": 1}, bundle="b\u2028x")
    _assert_server_state_is_clean(caplog)
    assert "bundle=bx" in caplog.text


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
async def test_a_server_version_reaches_the_skew_warning_without_control_characters(
    client_class: type[Any], caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    caplog.set_level(logging.DEBUG, logger="sie_sdk")
    monkeypatch.setattr(client_class, "_version_warning_logged", False)
    # A header value arrives as bytes. These decode as UTF-8 to an escape and U+2028.
    response = httpx.Response(200, headers=[(b"X-SIE-Server-Version", b"99.0.0\x1b[2J\xe2\x80\xa8forged")])
    client = client_class(BASE)
    try:
        client._check_server_version(response)
    finally:
        if isinstance(client, SIEAsyncClient):
            await client.close()
        else:
            client.close()
    assert "server 99.0.0[2Jforged" in caplog.text
    assert not any(char in caplog.text for char in "\x1b\u2028")


@pytest.mark.parametrize(
    ("base_url", "path", "expected"),
    [
        (QUERY_URL, "/v1/models/m\x1b[2J", "GET https://gateway.test/v1/models/m[2J"),
        (BASE, "/v1/files?purpose=batch", "GET http://gateway.test/v1/files"),
        (BASE, "wss://u:p@other.test:8443/v1/ws?token=x", "GET wss://other.test:8443/v1/ws"),
        (BASE, "wss://[::1]:8443/v1/ws#fragment", "GET wss://[::1]:8443/v1/ws"),
        (BASE, "wss://other\x1b.test/v1/ws", "GET wss://other.test/v1/ws"),
        (BASE, None, "GET <payload ref>"),
    ],
)
def test_the_formatter_keeps_only_type_method_origin_and_path(base_url: str, path: str | None, expected: str) -> None:
    error = ValueError(f"text that names {QUERY_URL}")
    message = transport_failure_message(error, "GET", base_url, path, summary="Failed", hint="Try again.")
    assert message == f"Failed (ValueError) for {expected}. Try again."


_LOG_METHODS = frozenset({"debug", "info", "warning", "error", "exception", "critical", "log"})
# Values that can hold userinfo, a token query or a signed payload URL.
_URL_NAMES = frozenset({"url", "base_url", "_base_url", "ref", "ws_url"})
_TEXT_FUNCTIONS = frozenset({"str", "repr", "format", "ascii"})


def _is_log_call(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr in _LOG_METHODS and "log" in ast.unparse(func.value).lower()
    return isinstance(func, ast.Name) and func.id.startswith("log")


def _exception_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Names in ``function`` bound to an exception, including aliases such as ``last_error = e``."""
    names = {node.name for node in ast.walk(function) if isinstance(node, ast.ExceptHandler) and node.name}
    for arg in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs):
        if arg.annotation is not None and any(word in ast.unparse(arg.annotation) for word in ("Exception", "Error")):
            names.add(arg.arg)
    grew = True
    while grew:
        grew = False
        for node in ast.walk(function):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Name):
                if node.value.id in names:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name) and target.id not in names:
                            names.add(target.id)
                            grew = True
    return names


def _carries(node: ast.AST, names: set[str]) -> bool:
    """Whether ``node`` evaluates to an exception or its ``args``."""
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Attribute) and node.attr == "args":
        return _carries(node.value, names)
    if isinstance(node, (ast.Subscript, ast.Starred)):
        return _carries(node.value, names)
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_carries(element, names) for element in node.elts)
    return False


def _is_url(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id in _URL_NAMES) or (
        isinstance(node, ast.Attribute) and node.attr in _URL_NAMES
    )


_CONVERSION = re.compile(r"%(?:\([^)]*\))?[-#0 +]*(?:\*|\d+)?(?:\.(?:\*|\d+))?([a-zA-Z%])")
# Calls whose result holds no control character and no credential.
_SANITISERS = frozenset({"safe_label", "url_origin_for_logging", "url_origin_for_message"})


def _shown_safely(node: ast.AST) -> bool:
    """Whether ``node``, logged through ``%s``, cannot carry a control character or credential."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id in _SANITISERS
    if isinstance(node, ast.Attribute) and node.attr == "__name__":
        return isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "type"
    if isinstance(node, ast.IfExp):
        return _shown_safely(node.body) and _shown_safely(node.orelse)
    if isinstance(node, ast.JoinedStr):
        return all(_shown_safely(value) for value in node.values)
    if isinstance(node, ast.FormattedValue):
        return _shown_safely(node.value)
    return False


def _unsanitised_log_text(call: ast.Call) -> bool:
    """Whether a log call shows a value through ``%s`` that may carry control characters.

    ``%d`` and ``%f`` render numbers only, and ``%r`` escapes control
    characters. A ``%s`` value, such as a pool state from the server or a
    name from the caller, must go through ``safe_label`` or another sanitiser.
    """
    if not call.args:
        return False
    template = call.args[0]
    if not (isinstance(template, ast.Constant) and isinstance(template.value, str)):
        return True
    conversions = [match for match in _CONVERSION.findall(template.value) if match != "%"]
    if len(conversions) != len(call.args) - 1:
        return True
    return any(kind == "s" and not _shown_safely(arg) for kind, arg in zip(conversions, call.args[1:], strict=True))


def _formatted_values(node: ast.AST) -> Iterator[ast.AST]:
    """Every value ``node`` formats into text: f-string fields, ``%`` and ``.format`` operands."""
    if isinstance(node, ast.FormattedValue):
        yield node.value
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        right = node.right
        yield from right.elts if isinstance(right, ast.Tuple) else [right]
    elif isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "format":
            yield from node.args
            yield from (keyword.value for keyword in node.keywords)
        if _is_log_call(node):
            yield from node.args[1:]
            yield from (keyword.value for keyword in node.keywords)


def _leaks(source: str) -> list[tuple[int, str]]:
    """Places in ``source`` that put exception text or a raw URL into a message or log line."""
    tree = ast.parse(source)
    found: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_log_call(node):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "exception":
                found.add((node.lineno, "logger.exception"))
            if any(keyword.arg == "exc_info" for keyword in node.keywords):
                found.add((node.lineno, "exc_info"))
            if _unsanitised_log_text(node):
                found.add((node.lineno, "unsanitised log text"))
        for value in _formatted_values(node):
            if _is_url(value):
                found.add((node.lineno, "raw URL"))
    for function in (node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
        names = _exception_names(function)
        for node in ast.walk(function):
            if isinstance(node, ast.Attribute) and node.attr == "args" and _carries(node.value, names):
                found.add((node.lineno, "exception args"))
            text_call = (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _TEXT_FUNCTIONS
            )
            values = [*_formatted_values(node), *(node.args[:1] if text_call else [])]
            if any(_carries(value, names) for value in values):
                found.add((node.lineno, "exception text"))
    return sorted(found)


_CLIENT_SOURCES = sorted(Path(sie_sdk.client.__file__).parent.glob("*.py"))


@pytest.mark.parametrize("source", _CLIENT_SOURCES, ids=lambda path: path.name)
def test_no_client_message_or_log_carries_an_exception_text_or_raw_url(source: Path) -> None:
    """Sibling sweep: every transport message goes through ``transport_failure_message``.

    An exception's own text can quote a header value or a full URL, and a
    URL can carry userinfo, a token or a signature. Neither may be formatted
    into a message or log line in the client sources.
    """
    assert _leaks(source.read_text()) == []


_PLANTED = {
    "f_string": ("except OSError as e:\n        raise X(f'failed: {e}')", "exception text"),
    "str_call": ("except OSError as e:\n        raise X('failed: ' + str(e))", "exception text"),
    "repr_call": ("except OSError as e:\n        raise X(repr(e))", "exception text"),
    "args": ("except OSError as e:\n        raise X(e.args[0])", "exception args"),
    "args_in_f_string": ("except OSError as e:\n        raise X(f'{e.args}')", "exception args"),
    "percent": ("except OSError as e:\n        msg = 'failed: %s' % e", "exception text"),
    "percent_tuple": ("except OSError as e:\n        msg = 'failed: %s %s' % (1, e)", "exception text"),
    "format_method": ("except OSError as e:\n        msg = 'failed: {}'.format(e)", "exception text"),
    "log_argument": ("except OSError as e:\n        logger.warning('failed: %s', e)", "exception text"),
    "log_function": ("except OSError as e:\n        log_fn('failed: %s', e)", "exception text"),
    "exc_info": ("except OSError:\n        logger.warning('failed', exc_info=True)", "exc_info"),
    "logger_exception": ("except OSError:\n        logger.exception('failed')", "logger.exception"),
    "alias": ("except OSError as e:\n        err = e\n        raise X(f'failed: {err}')", "exception text"),
    "last_error": (
        "except OSError as e:\n        last_error = e\n    logger.error('gave up: %s', last_error)",
        "exception text",
    ),
    "ref_in_message": ("except OSError:\n        raise X(f'cannot read {ref}')", "raw URL"),
    "ref_in_log": ("except OSError:\n        logger.info('cannot read %s', ref)", "raw URL"),
    "ws_url_in_message": ("except OSError:\n        raise X(f'WebSocket error for {ws_url}')", "raw URL"),
    "ws_url_in_log": ("except OSError:\n        logger.debug('connecting to %s', ws_url)", "raw URL"),
    "base_url": ("except OSError:\n        raise X(f'Failed to connect to {self._base_url}')", "raw URL"),
    "server_state": (
        "except OSError:\n        logger.info(\"Pool '%s' created with state '%s'\", safe_label(name), state)",
        "unsanitised log text",
    ),
    "caller_value": ("except OSError:\n        logger.info('bundle=%s', bundle)", "unsanitised log text"),
    "f_string_log": ("except OSError:\n        logger.info(f'state {state}')", "unsanitised log text"),
    "unmatched_log_arguments": ("except OSError:\n        logger.info('state', state)", "unsanitised log text"),
}


def _planted(handler: str) -> str:
    return f"def call(self, ref, ws_url):\n    try:\n        send()\n    {handler}\n"


@pytest.mark.parametrize("name", list(_PLANTED))
def test_the_sweep_catches_a_planted_leak(name: str) -> None:
    handler, rule = _PLANTED[name]
    assert rule in {found for _, found in _leaks(_planted(handler))}
    assert _leaks(_planted("except OSError:\n        pass")) == []


def test_the_sweep_accepts_the_redacting_formatter() -> None:
    handler = (
        "except OSError as e:\n"
        "        last_error = e\n"
        "        logger.warning('failed: %s', type(e).__name__)\n"
        "        logger.error('gave up: %s', type(last_error).__name__)\n"
        "        logger.info(\"Pool '%s' state '%s' after %d tries (%.1fs)\", safe_label(n), safe_label(str(s)), 3, t)\n"
        "        logger.info('%s%s', safe_label(label), f' contacting {url_origin_for_logging(u)}' if u else '')\n"
        "        raise X(transport_failure_message(e, 'GET', self._base_url, ws_url, summary='WebSocket error')) from e"
    )
    assert _leaks(_planted(handler)) == []
