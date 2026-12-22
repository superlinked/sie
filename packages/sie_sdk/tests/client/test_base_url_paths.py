"""A base URL with a path prefix, userinfo, a query or a fragment, in both clients."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import threading
import time
import traceback
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import aiohttp
import httpx
import msgpack
import numpy as np
import pytest
import yarl
from sie_sdk import SIEAsyncClient, SIEClient
from sie_sdk.client._shared import (
    SERVER_TEXT_LIMIT,
    _transport_host,
    check_request_path,
    join_base_url,
    modal_continuation_path,
    request_matches_base_url_origin,
    request_under_base_url,
    resolve_api_key,
    websocket_matches_base_url_origin,
)
from sie_sdk.client.errors import PoolError, RequestError, ServerError, SIEConnectionError, SIEError
from sie_sdk.client.sync import _OriginBasicAuth
from websockets.asyncio.server import serve

_MSGPACK = {"Content-Type": "application/msgpack"}
_JSON = {"Content-Type": "application/json"}
_TOKEN = "__modal_attempt_token"  # noqa: S105 - a query parameter name


class _Recorder:
    """HTTP server that answers scripted replies in order and records each request's method, path, auth and body."""

    def __init__(self, replies: list[tuple[int, bytes, dict[str, str]]]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, str]] = []
        self.authorizations: list[str | None] = []
        self.bodies: list[bytes] = []
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                recorder.bodies.append(self.rfile.read(length) if length else b"")
                recorder.requests.append((self.command, self.path))
                recorder.authorizations.append(self.headers.get("Authorization"))
                status, body, headers = recorder.replies.pop(0) if recorder.replies else (500, b"", {})
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self._answer()

            def do_POST(self) -> None:
                self._answer()

            def do_DELETE(self) -> None:
                self._answer()

            def log_message(self, *_args: object) -> None:
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        # A short poll interval keeps shutdown, once per test, quick.
        self._thread = threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True)
        self._thread.start()
        self.origin = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Recorder]:
    # The clients reach the loopback server directly, never through a proxy
    # named in the environment.
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")
    server = _Recorder([])
    yield server
    server.close()


def _encoded() -> tuple[int, bytes, dict[str, str]]:
    items = [{"id": "a", "dense": {"dims": 4, "values": np.zeros(4, dtype=np.float32)}}]
    return 200, msgpack.packb({"model": "m", "items": items}, use_bin_type=True), _MSGPACK


def _generated() -> tuple[int, bytes, dict[str, str]]:
    return 200, json.dumps({"model": "m", "text": "ok"}).encode(), _JSON


def _redirect(location: str) -> tuple[int, bytes, dict[str, str]]:
    return 303, b"", {"Location": location}


# The async client joins its own URLs. The rule is httpx's, which the sync
# client uses: the base URL's path is kept, and the request path follows it.
@pytest.mark.parametrize(
    "base",
    [
        "http://localhost:8080",
        "http://localhost:8080/",
        "https://gateway.test/prefix",
        "https://gateway.test/prefix/",
        "https://gateway.test/a/b",
        "https://u:p@gateway.test:8443/prefix",
        "https://gateway.test/prefix//",
        "https://gateway.test//",
    ],
)
@pytest.mark.parametrize(
    "path", ["/v1/encode/m", f"/v1/generate/m?{_TOKEN}=t", "v1/models", "/", "/prefix//evil.test/x"]
)
def test_join_base_url_matches_httpx(base: str, path: str) -> None:
    with httpx.Client(base_url=base) as client:
        expected = str(client.build_request("GET", path).url)
    assert join_base_url(base, path) == expected


def test_join_base_url_keeps_an_absolute_url_on_the_base_url_origin() -> None:
    assert join_base_url("https://gateway.test/prefix", "https://gateway.test/x") == "https://gateway.test/x"


# An absolute URL on another origin, or a URL that names a host but no
# scheme, is refused rather than sent with the client's credentials.
@pytest.mark.parametrize(
    "url",
    [
        "https://other.test/x",
        "http://gateway.test/x",
        "https://gateway.test:8443/x",
        "//other.test/x",
        "//gateway.test/x",
    ],
)
def test_join_base_url_refuses_a_url_off_the_base_url_origin(url: str) -> None:
    with pytest.raises(ValueError, match="origin") as error:
        join_base_url("https://gateway.test/prefix", url)
    assert "other.test" not in str(error.value)


# A URL with an ASCII control character is refused, raw anywhere or
# percent-encoded in its path, absolute or relative.
@pytest.mark.parametrize(
    "url",
    [
        "https://gateway.test/prefix/\t../x",
        "https://gateway.test/prefix/%09../x",
        "https://gateway.test/prefix/x%7F",
        "/v1/x/\n../y",
        "/v1/x/%0D",
        "/v1/x?a=\tb",
        "/v1/x\x00",
    ],
)
def test_join_base_url_refuses_a_control_character(url: str) -> None:
    with pytest.raises(ValueError, match="control character"):
        join_base_url("https://gateway.test/prefix", url)


# A surrogate cannot be encoded in a URL. httpx raises UnicodeEncodeError on
# one and aiohttp's URL parser drops it, so the request would go to another
# path. It is refused like a control character.
@pytest.mark.parametrize(
    "url", ["https://gateway.test/prefix/x\udcff", "/v1/x\ud800", "/v1/x?a=\udfff", "/v1/encode/\ud800"]
)
def test_join_base_url_refuses_a_surrogate(url: str) -> None:
    with pytest.raises(ValueError, match="surrogate"):
        join_base_url("https://gateway.test/prefix", url)


def test_sync_request_keeps_the_base_url_path(recorder: _Recorder) -> None:
    recorder.replies = [_encoded()]
    with SIEClient(f"{recorder.origin}/prefix") as client:
        client.encode("m", {"text": "hi"}, wait_for_capacity=False)
    assert recorder.requests == [("POST", "/prefix/v1/encode/m")]


async def test_async_request_keeps_the_base_url_path(recorder: _Recorder) -> None:
    recorder.replies = [_encoded()]
    async with SIEAsyncClient(f"{recorder.origin}/prefix") as client:
        await client.encode("m", {"text": "hi"}, wait_for_capacity=False)
    assert recorder.requests == [("POST", "/prefix/v1/encode/m")]


# A continuation under a prefixed base URL is fetched once under that prefix,
# whether the server's Location names the prefix or is relative to it.
_CONTINUATIONS = [f"/prefix/v1/result?{_TOKEN}=t1", f"v1/result?{_TOKEN}=t1"]


@pytest.mark.parametrize("location", _CONTINUATIONS)
def test_sync_continuation_stays_under_the_base_url_path(recorder: _Recorder, location: str) -> None:
    recorder.replies = [_redirect(location), _generated()]
    with SIEClient(f"{recorder.origin}/prefix") as client:
        result = client.generate("m", "hi", max_new_tokens=4)
    assert result["text"] == "ok"
    assert recorder.requests == [("POST", "/prefix/v1/generate/m"), ("GET", f"/prefix/v1/result?{_TOKEN}=t1")]


@pytest.mark.parametrize("location", _CONTINUATIONS)
async def test_async_continuation_stays_under_the_base_url_path(recorder: _Recorder, location: str) -> None:
    recorder.replies = [_redirect(location), _generated()]
    async with SIEAsyncClient(f"{recorder.origin}/prefix") as client:
        result = await client.generate("m", "hi", max_new_tokens=4)
    assert result["text"] == "ok"
    assert recorder.requests == [("POST", "/prefix/v1/generate/m"), ("GET", f"/prefix/v1/result?{_TOKEN}=t1")]


# A base URL path with an empty segment keeps it on the continuation too.
def test_sync_relative_continuation_keeps_an_empty_base_url_segment(recorder: _Recorder) -> None:
    recorder.replies = [_redirect(f"v1/result?{_TOKEN}=t1"), _generated()]
    with SIEClient(f"{recorder.origin}/edge//tenant") as client:
        result = client.generate("m", "hi", max_new_tokens=4)
    assert result["text"] == "ok"
    assert recorder.requests == [
        ("POST", "/edge//tenant/v1/generate/m"),
        ("GET", f"/edge//tenant/v1/result?{_TOKEN}=t1"),
    ]


async def test_async_relative_continuation_keeps_an_empty_base_url_segment(recorder: _Recorder) -> None:
    recorder.replies = [_redirect(f"v1/result?{_TOKEN}=t1"), _generated()]
    async with SIEAsyncClient(f"{recorder.origin}/edge//tenant") as client:
        result = await client.generate("m", "hi", max_new_tokens=4)
    assert result["text"] == "ok"
    assert recorder.requests == [
        ("POST", "/edge//tenant/v1/generate/m"),
        ("GET", f"/edge//tenant/v1/result?{_TOKEN}=t1"),
    ]


# A byte in the Location that is not UTF-8 refuses the continuation in both
# clients, so the 303 is answered as one that cannot be followed.
def test_sync_continuation_with_a_byte_that_is_not_utf8_is_not_followed(recorder: _Recorder) -> None:
    recorder.replies = [_redirect(f"/prefix/v1/re\xffsult?{_TOKEN}=t1")]
    with SIEClient(f"{recorder.origin}/prefix") as client, pytest.raises(SIEError) as raised:
        client.generate("m", "hi", max_new_tokens=4)
    assert "303" in str(raised.value)
    assert recorder.requests == [("POST", "/prefix/v1/generate/m")]


async def test_async_continuation_with_a_byte_that_is_not_utf8_is_not_followed(recorder: _Recorder) -> None:
    recorder.replies = [_redirect(f"/prefix/v1/re\xffsult?{_TOKEN}=t1")]
    async with SIEAsyncClient(f"{recorder.origin}/prefix") as client:
        with pytest.raises(SIEError) as raised:
            await client.generate("m", "hi", max_new_tokens=4)
    assert "303" in str(raised.value)
    assert recorder.requests == [("POST", "/prefix/v1/generate/m")]


# A result URL that ends in one slash is fetched as it is, in both clients.
def test_sync_continuation_with_a_trailing_slash_is_followed(recorder: _Recorder) -> None:
    recorder.replies = [_redirect(f"/prefix/v1/result/?{_TOKEN}=t1"), _generated()]
    with SIEClient(f"{recorder.origin}/prefix") as client:
        result = client.generate("m", "hi", max_new_tokens=4)
    assert result["text"] == "ok"
    assert recorder.requests == [("POST", "/prefix/v1/generate/m"), ("GET", f"/prefix/v1/result/?{_TOKEN}=t1")]


async def test_async_continuation_with_a_trailing_slash_is_followed(recorder: _Recorder) -> None:
    recorder.replies = [_redirect(f"/prefix/v1/result/?{_TOKEN}=t1"), _generated()]
    async with SIEAsyncClient(f"{recorder.origin}/prefix") as client:
        result = await client.generate("m", "hi", max_new_tokens=4)
    assert result["text"] == "ok"
    assert recorder.requests == [("POST", "/prefix/v1/generate/m"), ("GET", f"/prefix/v1/result/?{_TOKEN}=t1")]


def _continuation(base: str, location: str) -> str | None:
    return modal_continuation_path(base, httpx.Response(303, headers={"Location": location}))


@pytest.mark.parametrize(
    ("base", "location", "path"),
    [
        ("https://gateway.test", f"/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test", f"https://gateway.test/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/prefix", f"/prefix/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/prefix", f"v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/prefix/", f"/prefix/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/a/b", f"/a/b/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test", f"/?{_TOKEN}=t", f"/?{_TOKEN}=t"),
        ("https://gateway.test/", f"https://gateway.test/?{_TOKEN}=t", f"/?{_TOKEN}=t"),
        # One literal trailing slash on a path under the base URL is kept.
        ("https://gateway.test", f"/v1/result/?{_TOKEN}=t", f"/v1/result/?{_TOKEN}=t"),
        ("https://gateway.test/prefix", f"/prefix/v1/result/?{_TOKEN}=t", f"/v1/result/?{_TOKEN}=t"),
        ("https://gateway.test/prefix", f"v1/result/?{_TOKEN}=t", f"/v1/result/?{_TOKEN}=t"),
    ],
)
def test_continuation_path_is_relative_to_the_base_url(base: str, location: str, path: str) -> None:
    assert _continuation(base, location) == path


# The Location of a 303 comes from the server. A result is fetched with the
# client's credentials only under the configured base URL.
@pytest.mark.parametrize(
    "location",
    [
        f"https://other.test/prefix/v1/result?{_TOKEN}=t",
        f"http://gateway.test/prefix/v1/result?{_TOKEN}=t",
        f"https://gateway.test:8443/prefix/v1/result?{_TOKEN}=t",
        f"/v1/result?{_TOKEN}=t",
        f"/other/v1/result?{_TOKEN}=t",
        f"/prefixed/v1/result?{_TOKEN}=t",
        f"/prefix/../admin/v1/result?{_TOKEN}=t",
        f"../admin/v1/result?{_TOKEN}=t",
        f"/prefix/%2e%2e/admin/v1/result?{_TOKEN}=t",
        f"/prefix/%2E%2E/admin/v1/result?{_TOKEN}=t",
        f"/prefix/.%2e/admin/v1/result?{_TOKEN}=t",
        f"/prefix/%2e%2e%2fadmin/v1/result?{_TOKEN}=t",
        f"/prefix%2f..%2fadmin/v1/result?{_TOKEN}=t",
        f"/prefix/v1/%2e/result?{_TOKEN}=t",
        f"/prefix/..;/admin/v1/result?{_TOKEN}=t",
        f"/prefix/%2e%2e%3b/admin/v1/result?{_TOKEN}=t",
        f"/prefix/v1\\..\\..\\admin/result?{_TOKEN}=t",
        f"/prefix/v1%5c..%5c..%5cadmin/result?{_TOKEN}=t",
        f"/prefix/%252e%252e/admin/v1/result?{_TOKEN}=t",
        f"/prefix/%u002e%u002e/admin/v1/result?{_TOKEN}=t",
        f"/prefix/%E2%80%A5/admin/v1/result?{_TOKEN}=t",
        f"/prefix/v1/.../result?{_TOKEN}=t",
        f"/prefix//evil.test/v1/result?{_TOKEN}=t",
        f"/prefix/v1//result?{_TOKEN}=t",
        f"/prefix/v1/result//?{_TOKEN}=t",
        f"/prefix/v1//?{_TOKEN}=t",
        f"/prefix/v1/result%2F?{_TOKEN}=t",
        f"/prefix/v1/result%2F/?{_TOKEN}=t",
        f"/prefix//?{_TOKEN}=t",
        f"/prefix/?{_TOKEN}=t",
        f"/prefix?{_TOKEN}=t",
        f"/prefix/v1/re%20sult?{_TOKEN}=t",
        f"/prefix/%09../admin/v1/result?{_TOKEN}=t",
        f"/prefix/v1/%0A../result?{_TOKEN}=t",
        f"/prefix/v1/..%0D/result?{_TOKEN}=t",
        f"/prefix/v1/re%00sult?{_TOKEN}=t",
        f"/prefix/v1/re%7Fsult?{_TOKEN}=t",
        f"/prefix/\t../\t../admin/v1/result?{_TOKEN}=t",
    ],
)
def test_continuation_outside_the_base_url_is_refused(location: str) -> None:
    assert _continuation("https://gateway.test/prefix", location) is None


def test_continuation_with_an_encoded_dot_segment_is_refused_at_the_root() -> None:
    assert _continuation("https://gateway.test", f"/v1/%2e%2e/admin?{_TOKEN}=t") is None


# An escape of a letter, a digit or "-._~" names the same character, in the
# base URL or in the Location. Any other escape is not its character.
@pytest.mark.parametrize(
    ("base", "location", "path"),
    [
        ("https://gateway.test/team%2Dblue", f"/team-blue/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/team-blue", f"/team%2Dblue/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/team-blue", f"/team%2dblue/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/%7Eteam/a%2Eb", f"/~team/a.b/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/Team_1", f"/%54eam%5F%31/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/team-blue", f"/team%2Dblue/v1/re%73ult?{_TOKEN}=t", f"/v1/re%73ult?{_TOKEN}=t"),
        ("https://gateway.test/team%2Dblue", f"/team-bluex/v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/team%2Dblue", f"/team-blue?{_TOKEN}=t", None),
        ("https://gateway.test/a%2Fb", f"/a/b/v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/a/b", f"/a%2Fb/v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/a%20b", f"/a b/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/a%3Bb", f"/a;b/v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/team-blue", f"/team%252Dblue/v1/result?{_TOKEN}=t", None),
    ],
)
def test_continuation_prefix_matches_escaped_unreserved_characters(base: str, location: str, path: str | None) -> None:
    assert _continuation(base, location) == path


# More Location shapes: an encoded dot in the prefix against a base URL
# whose path holds a dot, a query-only Location, and a relative Location
# that reads as a scheme. These pass already and guard the path checks.
@pytest.mark.parametrize(
    ("base", "location", "path"),
    [
        ("https://gateway.test/api.v1", f"/api%2Ev1/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/api.v1", f"/api%2e%2ev1/v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/prefix", f"/prefix%2E/v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/prefix", f"/%2E%2E/prefix/v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/prefix", f"?{_TOKEN}=t", None),
        ("https://gateway.test/prefix/", f"?{_TOKEN}=t", None),
        ("https://gateway.test", f"?{_TOKEN}=t", f"/?{_TOKEN}=t"),
        ("https://gateway.test/prefix", f"a:b/v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/prefix", f"v1:result?{_TOKEN}=t", None),
        # urljoin, like a browser, reads the base URL's own scheme with no
        # authority as a relative reference, which stays under the base URL.
        ("https://gateway.test/prefix", f"https:v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/prefix", f"http:v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/prefix", f"https:../other/v1/result?{_TOKEN}=t", None),
    ],
)
def test_more_continuation_location_shapes(base: str, location: str, path: str | None) -> None:
    assert _continuation(base, location) == path


# A payload ref is fetched as it is written, so its prefix must match the
# base URL's with only the case of its escapes set aside. A proxy that does
# not decode an escape of an unreserved character would route it elsewhere,
# so such a ref gets no edge headers.
@pytest.mark.parametrize(
    ("base", "ref", "under"),
    [
        ("https://gateway.test/team-blue", "https://gateway.test/team-blue/v1/files/f", True),
        ("https://gateway.test/caf%C3%A9", "https://gateway.test/caf%c3%a9/v1/files/f", True),
        ("https://gateway.test/caf%c3%a9", "https://gateway.test/caf%C3%A9/v1/files/f", True),
        ("https://gateway.test/team%2Dblue", "https://gateway.test/team%2dblue/v1/files/f", True),
        ("https://gateway.test/team%2Dblue", "https://gateway.test/team-blue/v1/files/f", False),
        ("https://gateway.test/team-blue", "https://gateway.test/team%2Dblue/v1/files/f", False),
        ("https://gateway.test/api.v1", "https://gateway.test/api%2Ev1/v1/files/f", False),
        ("https://gateway.test/api%2Ev1", "https://gateway.test/api.v1/v1/files/f", False),
        ("https://gateway.test/team-blue", "https://gateway.test/team%2Dbluex/v1/files/f", False),
        ("https://gateway.test/a/b", "https://gateway.test/a%2Fb/v1/files/f", False),
    ],
)
def test_payload_ref_prefix_matches_by_escape_case_alone(base: str, ref: str, under: bool) -> None:
    assert request_under_base_url(base, ref) is under


# A payload ref that holds a surrogate, which JSON can carry, is not under
# the base URL, so it gets no edge headers and the check raises nothing.
@pytest.mark.parametrize(
    "ref",
    [
        "https://gateway.test/p/v1/files/\udcff",
        "https://gateway.test/p/v1/\ud800/f",
        "https://gateway.test/p\udfff/v1/files/f",
    ],
)
def test_payload_ref_with_a_surrogate_is_not_under_the_base_url(ref: str) -> None:
    assert request_under_base_url("https://gateway.test/p", ref) is False


# A payload ref holding a control character or a surrogate cannot be sent as
# written: httpx raises its own error, and the async client's URL parser
# drops a surrogate or strips a tab, so it would fetch another URL. Both
# clients refuse it with their own error and send nothing. The error does not
# repeat the ref.
_UNSENDABLE_REFS = [
    "https://gateway.test/p/v1/files/\udcff",
    "https://gateway.test/p/v1/\ud800/f?sig=fake-signature",
    "https://gateway.test/p/v1/files/a\tb",
    "https://gateway.test/p/v1/files/a\nb",
    "https://gateway.test/p/v1/files/a\x00b",
    "https://gateway.test/p/v1/files/a\x7fb",
    "https://gateway.test/p/v1/files/f?sig=fake\x1fsignature",
]


def _assert_bad_ref(raised: pytest.ExceptionInfo[RequestError]) -> None:
    assert raised.value.code == "bad_ref"
    assert "fake" not in str(raised.value)
    assert "gateway.test" not in str(raised.value)


@pytest.mark.parametrize("ref", _UNSENDABLE_REFS)
def test_sync_payload_ref_that_cannot_be_sent_is_refused(monkeypatch: pytest.MonkeyPatch, ref: str) -> None:
    sent: list[httpx.Request] = []

    def answer(_transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, content=b"payload")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", answer)
    with SIEClient("https://gateway.test/p", api_key="") as client, pytest.raises(RequestError) as raised:
        client.jobs._read_ref(ref)
    _assert_bad_ref(raised)
    assert sent == []


@pytest.mark.parametrize("ref", _UNSENDABLE_REFS)
async def test_async_payload_ref_that_cannot_be_sent_is_refused(monkeypatch: pytest.MonkeyPatch, ref: str) -> None:
    sent: list[object] = []

    async def answer(*args: object, **_kwargs: object) -> None:
        sent.append(args)
        raise aiohttp.ClientConnectionError("connect failed")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", answer)
    async with SIEAsyncClient("https://gateway.test/p", api_key="") as client:
        with pytest.raises(RequestError) as raised:
            await client.jobs._read_ref(ref)
    _assert_bad_ref(raised)
    assert sent == []


# A ref that is not a valid URL, such as an unclosed IPv6 literal, an empty
# host label or a label longer than 63 characters, raised httpx.InvalidURL or
# UnicodeError out of the sync client, and InvalidUrlClientError or
# UnicodeError out of the async one. Both refuse it as bad_ref, without the
# ref in the error or its chain, and send nothing.
_INVALID_REFS = [
    "https://[::1/p/v1/files/f?sig=fake-signature",
    "https://fake\u00e4..test/p/v1/files/f",
    "https://" + "a" * 300 + ".test/p/v1/files/f?sig=fake-signature",
]


def _assert_bad_ref_without_chain(raised: pytest.ExceptionInfo[RequestError]) -> None:
    _assert_bad_ref(raised)
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    assert "fake" not in "".join(traceback.format_exception(raised.value))


@pytest.mark.parametrize("ref", _INVALID_REFS)
def test_sync_payload_ref_that_is_not_a_valid_url_is_refused(monkeypatch: pytest.MonkeyPatch, ref: str) -> None:
    sent: list[httpx.Request] = []

    def answer(_transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, content=b"payload")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", answer)
    with SIEClient("https://gateway.test/p", api_key="") as client, pytest.raises(RequestError) as raised:
        client.jobs._read_ref(ref)
    _assert_bad_ref_without_chain(raised)
    assert sent == []


@pytest.mark.parametrize("ref", _INVALID_REFS)
async def test_async_payload_ref_that_is_not_a_valid_url_is_refused(monkeypatch: pytest.MonkeyPatch, ref: str) -> None:
    resolved: list[object] = []

    async def refuse_resolution(*args: object, **_kwargs: object) -> None:
        resolved.append(args[1:])
        raise OSError("name resolution is not allowed in this test")

    monkeypatch.setattr(aiohttp.TCPConnector, "_resolve_host", refuse_resolution)
    async with SIEAsyncClient("https://gateway.test/p", api_key="") as client:
        with pytest.raises(RequestError) as raised:
            await client.jobs._read_ref(ref)
    _assert_bad_ref_without_chain(raised)
    assert resolved == []


# The client's own invalid-URL error is refused the same way, should the
# check before sending let a URL through. That error quotes the ref, so it is
# neither the cause nor the context.
@pytest.mark.parametrize("ref", _INVALID_REFS[:2])
def test_sync_invalid_url_error_for_a_ref_is_bad_ref(monkeypatch: pytest.MonkeyPatch, ref: str) -> None:
    monkeypatch.setattr("sie_sdk.client.sync.url_is_not_valid", lambda _url: False)
    with SIEClient("https://gateway.test/p", api_key="") as client, pytest.raises(RequestError) as raised:
        client.jobs._read_ref(ref)
    _assert_bad_ref_without_chain(raised)


@pytest.mark.parametrize("ref", _INVALID_REFS[:2])
async def test_async_invalid_url_error_for_a_ref_is_bad_ref(monkeypatch: pytest.MonkeyPatch, ref: str) -> None:
    monkeypatch.setattr("sie_sdk.client.async_.url_is_not_valid", lambda _url: False)
    async with SIEAsyncClient("https://gateway.test/p", api_key="") as client:
        with pytest.raises(RequestError) as raised:
            await client.jobs._read_ref(ref)
    _assert_bad_ref_without_chain(raised)


# A character that a URL must escape, such as "|", "^", "[" or "]", matches
# its escape in either hex case, raw in the base URL and escaped in the ref
# or the other way round, since both paths are quoted before the match.
@pytest.mark.parametrize(("char", "escape"), [("|", "%7C"), ("^", "%5E"), ("[", "%5B"), ("]", "%5D")])
@pytest.mark.parametrize("base_raw", [True, False])
def test_payload_ref_prefix_matches_a_character_and_its_escape(char: str, escape: str, base_raw: bool) -> None:
    for spelling in (escape, escape.lower()):
        base_segment, ref_segment = (char, spelling) if base_raw else (spelling, char)
        ref = f"https://gateway.test/team{ref_segment}a/v1/files/f"
        assert request_under_base_url(f"https://gateway.test/team{base_segment}a", ref)


# A relative Location is joined to the base URL as it is written, so an empty
# segment of the base URL's own path stays where it was.
@pytest.mark.parametrize(
    ("base", "location", "path"),
    [
        ("https://gateway.test/edge//tenant", f"v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/edge//tenant/", f"v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/edge//tenant", f"/edge//tenant/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        ("https://gateway.test/edge//tenant", f"/edge/tenant/v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/edge//tenant", f"../tenant/v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/edge//tenant", f"./v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/edge//tenant", f"v1/../v1/result?{_TOKEN}=t", None),
        ("https://gateway.test/edge//tenant", f"v1//result?{_TOKEN}=t", None),
        ("https://gateway.test/edge//tenant", f"\\\\other.test/v1/result?{_TOKEN}=t", None),
    ],
)
def test_relative_continuation_keeps_the_base_url_path(base: str, location: str, path: str | None) -> None:
    assert _continuation(base, location) == path


class _SurrogateRedirect:
    status_code = 303
    content = b""
    text = ""

    def __init__(self, location: str) -> None:
        self.headers = {"Location": location}

    def json(self) -> Any:
        return None


# aiohttp keeps a header byte that is not UTF-8 as a surrogate. A Location
# that holds one is refused like any other the SDK cannot send.
@pytest.mark.parametrize(
    "location",
    [
        f"/prefix/v1/re\udcffsult?{_TOKEN}=t",
        f"/prefix/v1/result?{_TOKEN}=t\udcff",
        f"https://gateway.test\udcff/prefix/v1/result?{_TOKEN}=t",
        f"v1/re\ud800sult?{_TOKEN}=t",
        f"/prefix/v1/result\udfff?{_TOKEN}=t",
    ],
)
def test_continuation_with_a_surrogate_is_refused(location: str) -> None:
    assert modal_continuation_path("https://gateway.test/prefix", _SurrogateRedirect(location)) is None


# Neither client can use a query in its base URL: httpx puts it in place of
# the request path, and aiohttp drops it or refuses the URL. A fragment in it
# takes the async client's request path. Both clients refuse either at
# construction, and the error does not repeat it.
_QUERY_BASES = [
    "https://gateway.test/?token=fake-query-secret",
    "https://gateway.test?token=fake-query-secret",
    "https://gateway.test/prefix?token=fake-query-secret",
    "https://u:p@gateway.test/?token=fake-query-secret",
    "https://gateway.test/?",
    "https://gateway.test/#token=fake-query-secret",
    "https://gateway.test/prefix#token=fake-query-secret",
    "https://gateway.test#",
]


def _assert_refused_quietly(error: pytest.ExceptionInfo[ValueError]) -> None:
    for text in (str(error.value), repr(error.value)):
        assert "fake-query-secret" not in text
        assert "token" not in text
        assert "u:p" not in text
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ or error.value.__context__ is None


@pytest.mark.parametrize("base", _QUERY_BASES)
def test_sync_client_refuses_a_base_url_with_a_query(base: str) -> None:
    with pytest.raises(ValueError, match="must not have a query or a fragment") as error:
        SIEClient(base)
    _assert_refused_quietly(error)


@pytest.mark.parametrize("base", _QUERY_BASES)
async def test_async_client_refuses_a_base_url_with_a_query(base: str) -> None:
    with pytest.raises(ValueError, match="must not have a query or a fragment") as error:
        SIEAsyncClient(base)
    _assert_refused_quietly(error)


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_base_url_with_a_query_from_the_environment_is_refused(
    monkeypatch: pytest.MonkeyPatch, client_class: Any
) -> None:
    monkeypatch.setenv("SIE_BASE_URL", "https://gateway.test/?token=fake-query-secret")
    with pytest.raises(ValueError, match="must not have a query or a fragment") as error:
        client_class()
    _assert_refused_quietly(error)


# httpx and yarl remove a "." or ".." segment from the base URL's path, so
# requests would go to another path than the one continuations and refs are
# checked against, and ".." would move them up. Both clients refuse such a
# base URL at construction, raw or percent-encoded in either hex case, and
# the error names only the origin.
_DOT_SEGMENT_BASES = [
    "https://gateway.test/edge/./tenant",
    "https://gateway.test/edge/../tenant",
    "https://gateway.test/edge/%2e/tenant",
    "https://gateway.test/edge/%2E%2e/tenant",
    "https://gateway.test/edge/.%2E/tenant",
    "https://gateway.test/edge/.",
    "https://gateway.test/edge/./",
    "https://gateway.test/..",
    "https://gateway.test/edge/%2e%2e%2Ftenant",
    "https://u:p@gateway.test/edge/./tenant",
]
_DOT_SEGMENT_REFUSAL = "base_url path must not have a '.' or '..' segment, got 'https://gateway.test'"


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
@pytest.mark.parametrize("base", _DOT_SEGMENT_BASES)
def test_base_url_with_a_dot_segment_is_refused(monkeypatch: pytest.MonkeyPatch, client_class: Any, base: str) -> None:
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="segment") as error:
        client_class(base, api_key="")
    assert str(error.value) == _DOT_SEGMENT_REFUSAL
    for text in (str(error.value), repr(error.value)):
        assert "edge" not in text
        assert "u:p" not in text
    assert error.value.__cause__ is None


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_base_url_with_a_dot_segment_from_the_environment_is_refused(
    monkeypatch: pytest.MonkeyPatch, client_class: Any
) -> None:
    monkeypatch.setenv("SIE_BASE_URL", "https://gateway.test/edge/../tenant")
    with pytest.raises(ValueError, match="segment") as error:
        client_class()
    assert str(error.value) == _DOT_SEGMENT_REFUSAL


# Segments that only hold dots among other characters, more than two dots,
# or a doubly encoded dot are not dot segments, and httpx sends them as they
# are.
@pytest.mark.parametrize(
    "base",
    [
        "https://gateway.test/edge/.../tenant",
        "https://gateway.test/edge/.hidden",
        "https://gateway.test/edge./tenant",
        "https://gateway.test/edge/%252e/tenant",
        "https://gateway.test/v1.2/",
    ],
)
async def test_base_url_with_dots_in_a_segment_is_accepted(base: str) -> None:
    SIEClient(base, api_key="").close()
    await SIEAsyncClient(base, api_key="").close()


# userinfo becomes Basic auth in both httpx and aiohttp, which replaces or
# refuses an API key's Bearer header. Both clients refuse the pair, and the
# error does not repeat the userinfo.
@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_base_url_credentials_with_an_api_key_are_refused(client_class: Any) -> None:
    with pytest.raises(ValueError, match="credentials") as error:
        client_class("https://u:s3cret@gateway.test/sie", api_key="fake-key")
    for text in (str(error.value), repr(error.value)):
        assert "s3cret" not in text
        assert "u:" not in text
    assert error.value.__cause__ is None


# Basic auth cannot carry a login with ":", which httpx would send as part
# of the password and aiohttp refuses at the first request. Both clients
# refuse it at construction, and the error does not repeat the userinfo.
@pytest.mark.parametrize("base", ["https://u%3Ax:fake-pw@gateway.test/sie", "https://%3A:fake-pw@gateway.test/sie"])
@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_base_url_login_with_a_colon_is_refused(client_class: Any, base: str) -> None:
    with pytest.raises(ValueError, match="login") as error:
        client_class(base, api_key="")
    for text in (str(error.value), repr(error.value)):
        assert "fake" not in text
        assert "%3A" not in text
        assert "u:" not in text
    assert str(error.value).endswith("got 'https://gateway.test'")
    assert error.value.__cause__ is None


# Without an API key, the userinfo is still sent as Basic auth, as before.
def test_sync_base_url_credentials_are_sent_as_basic_auth(recorder: _Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    recorder.replies = [_encoded()]
    with SIEClient(recorder.origin.replace("://", "://u:s3cret@") + "/prefix") as client:
        client.encode("m", {"text": "hi"}, wait_for_capacity=False)
    assert recorder.requests == [("POST", "/prefix/v1/encode/m")]
    assert recorder.authorizations == [f"Basic {base64.b64encode(b'u:s3cret').decode()}"]


async def test_async_base_url_credentials_are_sent_as_basic_auth(
    recorder: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    recorder.replies = [_encoded()]
    async with SIEAsyncClient(recorder.origin.replace("://", "://u:s3cret@") + "/prefix") as client:
        await client.encode("m", {"text": "hi"}, wait_for_capacity=False)
    assert recorder.requests == [("POST", "/prefix/v1/encode/m")]
    assert recorder.authorizations == [f"Basic {base64.b64encode(b'u:s3cret').decode()}"]


# Both clients encode the userinfo's Basic auth as UTF-8, as httpx does, so a
# login or password outside ASCII is sent the same way by either.
_UTF8_USERINFO = [("u%C3%A9:p", "u\u00e9:p"), ("u:p%E2%82%AC", "u:p\u20ac")]


@pytest.mark.parametrize(("userinfo", "decoded"), _UTF8_USERINFO)
def test_sync_base_url_userinfo_is_sent_as_utf8(
    recorder: _Recorder, monkeypatch: pytest.MonkeyPatch, userinfo: str, decoded: str
) -> None:
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    recorder.replies = [_encoded()]
    with SIEClient(recorder.origin.replace("://", f"://{userinfo}@") + "/prefix") as client:
        client.encode("m", {"text": "hi"}, wait_for_capacity=False)
    assert recorder.authorizations == [f"Basic {base64.b64encode(decoded.encode()).decode()}"]


@pytest.mark.parametrize(("userinfo", "decoded"), _UTF8_USERINFO)
async def test_async_base_url_userinfo_is_sent_as_utf8(
    recorder: _Recorder, monkeypatch: pytest.MonkeyPatch, userinfo: str, decoded: str
) -> None:
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    recorder.replies = [_encoded()]
    async with SIEAsyncClient(recorder.origin.replace("://", f"://{userinfo}@") + "/prefix") as client:
        await client.encode("m", {"text": "hi"}, wait_for_capacity=False)
    assert recorder.authorizations == [f"Basic {base64.b64encode(decoded.encode()).decode()}"]


# Under a base URL with userinfo, a 303 continuation is followed like any
# other: on the base URL's origin, under its path, with the same Basic auth.
_BASIC_AUTH = f"Basic {base64.b64encode(b'u:s3cret').decode()}"
_USERINFO_CONTINUATIONS = [*_CONTINUATIONS, f"{{origin}}/prefix/v1/result?{_TOKEN}=t1"]


@pytest.mark.parametrize("location", _USERINFO_CONTINUATIONS)
def test_sync_continuation_under_a_userinfo_base_url_is_followed(
    recorder: _Recorder, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    recorder.replies = [_redirect(location.format(origin=recorder.origin)), _generated()]
    with SIEClient(recorder.origin.replace("://", "://u:s3cret@") + "/prefix") as client:
        result = client.generate("m", "hi", max_new_tokens=4)
    assert result["text"] == "ok"
    assert recorder.requests == [("POST", "/prefix/v1/generate/m"), ("GET", f"/prefix/v1/result?{_TOKEN}=t1")]
    assert recorder.authorizations == [_BASIC_AUTH, _BASIC_AUTH]


@pytest.mark.parametrize("location", _USERINFO_CONTINUATIONS)
async def test_async_continuation_under_a_userinfo_base_url_is_followed(
    recorder: _Recorder, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    recorder.replies = [_redirect(location.format(origin=recorder.origin)), _generated()]
    async with SIEAsyncClient(recorder.origin.replace("://", "://u:s3cret@") + "/prefix") as client:
        result = await client.generate("m", "hi", max_new_tokens=4)
    assert result["text"] == "ok"
    assert recorder.requests == [("POST", "/prefix/v1/generate/m"), ("GET", f"/prefix/v1/result?{_TOKEN}=t1")]
    assert recorder.authorizations == [_BASIC_AUTH, _BASIC_AUTH]


_USERINFO_BASE = "https://u:s3cret@gateway.test/prefix"


@pytest.mark.parametrize(
    "location",
    [
        f"/prefix/v1/result?{_TOKEN}=t",
        f"v1/result?{_TOKEN}=t",
        f"https://gateway.test/prefix/v1/result?{_TOKEN}=t",
        f"https://GATEWAY.TEST:443/prefix/v1/result?{_TOKEN}=t",
    ],
)
def test_continuation_under_a_userinfo_base_url_is_relative_to_it(location: str) -> None:
    assert _continuation(_USERINFO_BASE, location) == f"/v1/result?{_TOKEN}=t"


# The origin still has to match exactly once the userinfo is set aside, and a
# Location that carries userinfo of its own is never followed.
@pytest.mark.parametrize(
    "location",
    [
        f"https://other.test/prefix/v1/result?{_TOKEN}=t",
        f"http://gateway.test/prefix/v1/result?{_TOKEN}=t",
        f"https://gateway.test:8443/prefix/v1/result?{_TOKEN}=t",
        f"//other.test/prefix/v1/result?{_TOKEN}=t",
        f"https://u:s3cret@gateway.test/prefix/v1/result?{_TOKEN}=t",
        f"https://other:x@gateway.test/prefix/v1/result?{_TOKEN}=t",
        f"https://u:s3cret@other.test/prefix/v1/result?{_TOKEN}=t",
        f"https://gateway.test@other.test/prefix/v1/result?{_TOKEN}=t",
        f"//u:s3cret@gateway.test/prefix/v1/result?{_TOKEN}=t",
        f"/other/v1/result?{_TOKEN}=t",
        f"/prefix/../other/v1/result?{_TOKEN}=t",
        f"/prefix/%2e%2e/other/v1/result?{_TOKEN}=t",
        "/prefix/v1/result",
        f"https:\\\\other.test/prefix/v1/result?{_TOKEN}=t",
        f"\\\\other.test/prefix/v1/result?{_TOKEN}=t",
        f"/\\other.test/prefix/v1/result?{_TOKEN}=t",
        f"https://gateway.test\\@other.test/prefix/v1/result?{_TOKEN}=t",
        f"https://u:s3cret@/prefix/v1/result?{_TOKEN}=t",
        f"https://@gateway.test/prefix/v1/result?{_TOKEN}=t",
        f"//@gateway.test/prefix/v1/result?{_TOKEN}=t",
        f"https://gateway.test%40other.test/prefix/v1/result?{_TOKEN}=t",
        f"https://u%40gateway.test@other.test/prefix/v1/result?{_TOKEN}=t",
        f"https://[::1]/prefix/v1/result?{_TOKEN}=t",
        f"https://u:s3cret@[::1]/prefix/v1/result?{_TOKEN}=t",
        f"https://[gateway.test]/prefix/v1/result?{_TOKEN}=t",
        f"https://[::1/prefix/v1/result?{_TOKEN}=t",
    ],
)
def test_continuation_under_a_userinfo_base_url_is_refused_off_its_origin_or_path(location: str) -> None:
    assert _continuation(_USERINFO_BASE, location) is None


# An IPv6 literal base URL with userinfo matches its own origin only.
@pytest.mark.parametrize(
    ("location", "path"),
    [
        (f"https://[::1]/prefix/v1/result?{_TOKEN}=t", f"/v1/result?{_TOKEN}=t"),
        (f"https://[0:0:0:0:0:0:0:1]:443/prefix/v1/result?{_TOKEN}=t", None),
        (f"https://[::2]/prefix/v1/result?{_TOKEN}=t", None),
        (f"https://[::1]:8443/prefix/v1/result?{_TOKEN}=t", None),
    ],
)
def test_continuation_under_an_ipv6_userinfo_base_url(location: str, path: str | None) -> None:
    assert _continuation("https://u:s3cret@[::1]/prefix", location) == path


# The sync client's transport logs each request on the httpx logger, and an
# httpx error keeps its request. Neither may hold the base URL's userinfo, on
# a request, on its continuation or on a request that fails.
def _texts_of(error: BaseException) -> list[str]:
    texts = traceback.format_exception(type(error), error, error.__traceback__)
    seen: BaseException | None = error
    while seen is not None:
        texts += [str(seen), repr(seen)]
        with contextlib.suppress(RuntimeError, AttributeError):
            texts.append(str(seen.request.url))  # ty: ignore[unresolved-attribute]
        seen = seen.__cause__ or seen.__context__
    return texts


def test_sync_userinfo_reaches_no_log_record_or_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    sent: list[httpx.Request] = []

    def handle(_transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.url.path == "/v1/generate/m":
            return httpx.Response(303, headers={"Location": f"/v1/result?{_TOKEN}=t1"})
        if request.url.path == "/v1/result":
            return httpx.Response(200, json={"model": "m", "text": "ok"})
        raise httpx.ConnectError("connect failed", request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    caplog.set_level(logging.DEBUG)
    with SIEClient("https://u:s3cret@gateway.test") as client:
        assert client.generate("m", "hi", max_new_tokens=4)["text"] == "ok"
        with pytest.raises(SIEError) as raised:
            client.list_models()
    assert [(request.method, request.url.path) for request in sent] == [
        ("POST", "/v1/generate/m"),
        ("GET", "/v1/result"),
        ("GET", "/v1/models"),
    ]
    assert [request.headers.get("Authorization") for request in sent] == [_BASIC_AUTH] * 3
    assert any(record.name == "httpx" for record in caplog.records)
    texts = [record.getMessage() for record in caplog.records]
    texts += [record.exc_text or "" for record in caplog.records]
    texts += [str(request.url) for request in sent]
    texts += _texts_of(raised.value)
    assert [text for text in texts if "s3cret" in text] == []


# The sync client sends the userinfo as Basic auth only to the base URL's
# origin, as httpx did when the userinfo was in each request URL.
def test_sync_userinfo_basic_auth_stays_on_the_base_url_origin() -> None:
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200)

    auth = _OriginBasicAuth("https://gateway.test/prefix", ("u", "s3cret"))
    with httpx.Client(auth=auth, transport=httpx.MockTransport(answer)) as client:
        for url in [
            "https://gateway.test/prefix/v1/models",
            "https://gateway.test/other",
            "https://other.test/prefix/v1/models",
            "http://gateway.test/prefix/v1/models",
            "https://gateway.test:8443/prefix/v1/models",
        ]:
            client.get(url)
    assert [request.headers.get("Authorization") for request in sent] == [_BASIC_AUTH] * 2 + [None] * 3


# The async client keeps the userinfo out of each request URL, so an error
# that quotes the URL, or one it causes, cannot carry it.
@pytest.mark.parametrize(
    ("base", "model"),
    [
        ("https://u:s3cret@a\u200b.test/sie", "m"),
        ("https://u:s3cret@xn--a.xn--b\u200b.test/sie", "m"),
        ("https://u:s3cret@gw.test/sie", "\ud800"),
    ],
)
async def test_async_request_url_errors_hide_base_url_credentials(
    monkeypatch: pytest.MonkeyPatch, base: str, model: str
) -> None:
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    # Each case must fail before a request is sent. A host that the URL parser
    # accepted would reach name resolution, which is refused here and fails
    # the test rather than passing it on a DNS or connection error.
    resolved: list[object] = []

    async def refuse_resolution(*args: object, **_kwargs: object) -> None:
        resolved.append(args[1:])
        raise OSError("name resolution is not allowed in this test")

    monkeypatch.setattr(aiohttp.TCPConnector, "_resolve_host", refuse_resolution)
    async with SIEAsyncClient(base, connect_timeout_s=0.2) as client:
        with pytest.raises(Exception) as error:  # noqa: PT011 - any error, so long as it hides the userinfo
            await client.encode(model, {"text": "hi"}, wait_for_capacity=False, provision_timeout_s=0.5)
    assert resolved == []
    assert "s3cret" not in "".join(traceback.format_exception(error.value))
    cause: BaseException | None = error.value
    while cause is not None:
        assert "s3cret" not in repr(cause)
        cause = cause.__cause__ or cause.__context__


# A job, file or batch id can come from the server, such as a batch's
# output_file_id, and a pool name from the caller. Each is quoted as one path
# segment. One that is empty, made only of dots, or holds a slash, a backslash
# or a ";" is refused before anything is sent: a proxy such as nginx decodes a
# quoted slash and resolves the dots, so it would move the request outside the
# base URL's path. aiohttp sends a quoted ";" decoded.
_ID_CALLS: dict[str, tuple[str, str]] = {
    "jobs.get": ("GET", "/prefix/v1/jobs/{}"),
    "jobs.cancel": ("POST", "/prefix/v1/jobs/{}/cancel"),
    "files.retrieve": ("GET", "/prefix/v1/files/{}"),
    "files.content": ("GET", "/prefix/v1/files/{}/content"),
    "files.delete": ("DELETE", "/prefix/v1/files/{}"),
    "batches.retrieve": ("GET", "/prefix/v1/batches/{}"),
    "batches.cancel": ("POST", "/prefix/v1/batches/{}/cancel"),
    "get_pool": ("GET", "/prefix/v1/pools/{}"),
    "delete_pool": ("DELETE", "/prefix/v1/pools/{}"),
}
# Ids are opaque ASCII tokens. A non-ASCII one could turn into a dot or a
# slash behind a server that normalises Unicode, so it is refused too, and so
# is a control character, which the async client's path check refuses after
# quoting.
_HOSTILE_IDS = [
    "../../../tenant-b/v1/files/f",
    "..",
    ".",
    "...",
    "",
    "a/b",
    "a\\b",
    "..\\..\\x",
    "..;",
    "a;b",
    "\u2025",
    "\uff0e\uff0e",
    "a\uff0fb",
    "caf\u00e9",
    "a\nb",
    "a\x00b",
    "a\x7f",
]
# Sent as they are quoted: one segment that a single decoding cannot split.
_QUOTED_IDS = {"..%2F..%2Ftenant-b": "..%252F..%252Ftenant-b", "f 1?#": "f%201%3F%23"}


def _id_call(client: Any, call: str, value: str) -> Any:
    owner, _, method = call.rpartition(".")
    target = getattr(client, owner) if owner else client
    return getattr(target, method)(value)


@pytest.mark.parametrize("call", list(_ID_CALLS))
@pytest.mark.parametrize("value", _HOSTILE_IDS)
def test_sync_id_that_a_proxy_could_split_is_refused(recorder: _Recorder, call: str, value: str) -> None:
    with SIEClient(f"{recorder.origin}/prefix") as client, pytest.raises(ValueError, match="must not be empty"):
        _id_call(client, call, value)
    assert recorder.requests == []


@pytest.mark.parametrize("call", list(_ID_CALLS))
@pytest.mark.parametrize("value", _HOSTILE_IDS)
async def test_async_id_that_a_proxy_could_split_is_refused(recorder: _Recorder, call: str, value: str) -> None:
    async with SIEAsyncClient(f"{recorder.origin}/prefix") as client:
        with pytest.raises(ValueError, match="must not be empty"):
            await _id_call(client, call, value)
    assert recorder.requests == []


@pytest.mark.parametrize("call", list(_ID_CALLS))
@pytest.mark.parametrize(("value", "quoted"), list(_QUOTED_IDS.items()))
def test_sync_id_is_one_path_segment(recorder: _Recorder, call: str, value: str, quoted: str) -> None:
    recorder.replies = [(200, b"{}", _JSON)]
    with SIEClient(f"{recorder.origin}/prefix") as client, contextlib.suppress(SIEError):
        _id_call(client, call, value)
    method, path = _ID_CALLS[call]
    assert recorder.requests == [(method, path.format(quoted))]


@pytest.mark.parametrize("call", list(_ID_CALLS))
@pytest.mark.parametrize(("value", "quoted"), list(_QUOTED_IDS.items()))
async def test_async_id_is_one_path_segment(recorder: _Recorder, call: str, value: str, quoted: str) -> None:
    recorder.replies = [(200, b"{}", _JSON)]
    async with SIEAsyncClient(f"{recorder.origin}/prefix") as client:
        with contextlib.suppress(SIEError):
            await _id_call(client, call, value)
    method, path = _ID_CALLS[call]
    assert recorder.requests == [(method, path.format(quoted))]


# A pool name that create_pool would accept but its lease renewal would refuse
# is refused at create_pool, before anything is sent.
_HOSTILE_POOL_NAMES = ["a/b", "..", "pool;x", "pool\u2025", "pool\n", "pool\x00"]


@pytest.mark.parametrize("name", _HOSTILE_POOL_NAMES)
def test_sync_create_pool_refuses_a_name_renewal_could_not_send(recorder: _Recorder, name: str) -> None:
    with SIEClient(f"{recorder.origin}/prefix") as client, pytest.raises(ValueError, match="pool name must not"):
        client.create_pool(name, {"l4": 1})
    assert recorder.requests == []


@pytest.mark.parametrize("name", _HOSTILE_POOL_NAMES)
async def test_async_create_pool_refuses_a_name_renewal_could_not_send(recorder: _Recorder, name: str) -> None:
    async with SIEAsyncClient(f"{recorder.origin}/prefix") as client:
        with pytest.raises(ValueError, match="pool name must not"):
            await client.create_pool(name, {"l4": 1})
    assert recorder.requests == []


# The legacy pool= spec is refused at construction, the way create_pool is.
@pytest.mark.parametrize("name", _HOSTILE_POOL_NAMES)
def test_sync_constructor_refuses_a_legacy_pool_name_renewal_could_not_send(recorder: _Recorder, name: str) -> None:
    with pytest.raises(ValueError, match="pool name must not"):
        SIEClient(f"{recorder.origin}/prefix", pool={"name": name, "gpus": {"l4": 1}})
    assert recorder.requests == []


@pytest.mark.parametrize("name", _HOSTILE_POOL_NAMES)
def test_async_constructor_refuses_a_legacy_pool_name_renewal_could_not_send(recorder: _Recorder, name: str) -> None:
    with pytest.raises(ValueError, match="pool name must not"):
        SIEAsyncClient(f"{recorder.origin}/prefix", pool={"name": name, "gpus": {"l4": 1}})
    assert recorder.requests == []


# A legacy pool spec without a name is refused with the same ValueError as
# before the name check.
def test_sync_constructor_refuses_a_legacy_pool_spec_without_a_name() -> None:
    with pytest.raises(ValueError, match="Pool spec must have 'name' key"):
        SIEClient("http://gateway.test", pool={"gpus": {"l4": 1}})


def test_async_constructor_refuses_a_legacy_pool_spec_without_a_name() -> None:
    with pytest.raises(ValueError, match="Pool spec must have 'name' key"):
        SIEAsyncClient("http://gateway.test", pool={"gpus": {"l4": 1}})


# A lease renewal for such a name, as from a legacy pool spec, logs once and
# stops at once, rather than dying without a message on its first renewal.
def _assert_renewal_stopped(caplog: pytest.LogCaptureFixture) -> None:
    assert any(record.levelno == logging.ERROR and "renewal" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("name", ["a/b", "a\nb"])
@pytest.mark.parametrize("legacy", [False, True])
def test_sync_lease_renewal_for_an_unsendable_pool_name_stops_with_a_log(
    recorder: _Recorder, caplog: pytest.LogCaptureFixture, legacy: bool, name: str
) -> None:
    with SIEClient(f"{recorder.origin}/prefix") as client:
        stop = threading.Event()
        if legacy:
            client._pool_spec = {"name": name, "gpus": {"l4": 1}}
            client._lease_renewal_stop = stop
            thread = threading.Thread(target=client._lease_renewal_loop, daemon=True)
        else:
            thread = threading.Thread(target=client._pool_lease_renewal_loop, args=(name, stop), daemon=True)
        started = time.monotonic()
        with caplog.at_level(logging.ERROR):
            thread.start()
            thread.join(timeout=2.0)
        stop.set()
        assert not thread.is_alive()
        assert time.monotonic() - started < 2.0
    _assert_renewal_stopped(caplog)
    assert recorder.requests == []


@pytest.mark.parametrize("name", ["a/b", "a\nb"])
@pytest.mark.parametrize("legacy", [False, True])
async def test_async_lease_renewal_for_an_unsendable_pool_name_stops_with_a_log(
    recorder: _Recorder, caplog: pytest.LogCaptureFixture, legacy: bool, name: str
) -> None:
    async with SIEAsyncClient(f"{recorder.origin}/prefix") as client:
        with caplog.at_level(logging.ERROR):
            if legacy:
                client._pool_spec = {"name": name, "gpus": {"l4": 1}}
                await asyncio.wait_for(client._lease_renewal_loop(), timeout=2.0)
            else:
                await asyncio.wait_for(client._pool_lease_renewal_loop(name), timeout=2.0)
    _assert_renewal_stopped(caplog)
    assert recorder.requests == []


# A model name is a path by design, such as "org/name", so it is not quoted.
# One that a proxy could read as another path is refused before anything is
# sent: an empty or dot-only part, plain, percent-encoded or after an encoded
# slash or backslash, a backslash or a ";", or a "?" or "#", which would start
# a query or end the path.
_HOSTILE_MODELS = [
    "../../tenant-b/m",
    "org/../../m",
    "%2e%2e/%2e%2e/m",
    "..%2F..%2Fm",
    "org/..%2F..%2Fm",
    "..%5c..%5cm",
    "..;/..;/m",
    "org//m",
    "org\\..\\m",
    "org\\m",
    "m/.",
    "m?x=y",
    "m#tail",
]
# generate sends the model with "/" turned into "__", so these hold no "/".
_HOSTILE_GENERATE_MODELS = ["..", "%2e%2e", "..%2F..%2Fm", "..;", "m\\..\\x", "m?x=y", "m#tail"]
# An ASCII control character, raw or percent-encoded, is refused in both lists.
# The URL parser of the async client removes a raw tab, CR or LF, so "\t.."
# would become "..".
_CONTROL_MODELS = [
    "\t..",
    "\n..",
    "..\r",
    "\t.",
    "%09..",
    "%0A..",
    "..%0D",
    "m\x00",
    "m%00",
    "m\x1f",
    "m\x7f",
    "m%7F",
]
# A surrogate cannot be sent: httpx raises UnicodeEncodeError on one, and
# aiohttp's URL parser drops it, which turns "\ud800" into an empty segment.
_SURROGATE_MODELS = ["\ud800", "m\udcff", "\udfff.."]
_HOSTILE_MODELS += ["\t../\t../\t../tenant-b/m", "org/%09../m", "org/\udcff", *_CONTROL_MODELS, *_SURROGATE_MODELS]
_HOSTILE_GENERATE_MODELS += [*_CONTROL_MODELS, *_SURROGATE_MODELS]
_MODEL_CALLS = ["encode", "score", "extract", "get_model"]
_GENERATE_CALLS = ["generate", "stream_generate"]


def _model_call(client: Any, call: str, model: str) -> Any:
    if call == "encode":
        return client.encode(model, {"text": "hi"}, wait_for_capacity=False)
    if call == "score":
        return client.score(model, {"text": "q"}, [{"text": "hi"}], wait_for_capacity=False)
    if call == "extract":
        return client.extract(model, {"text": "hi"}, labels=["person"], wait_for_capacity=False)
    if call == "generate":
        return client.generate(model, "hi", max_new_tokens=4)
    if call == "stream_generate":
        return client.stream_generate(model, "hi", max_new_tokens=4)
    return client.get_model(model)


_MODEL_CASES = [
    *((call, model) for call in _MODEL_CALLS for model in _HOSTILE_MODELS),
    *((call, model) for call in _GENERATE_CALLS for model in _HOSTILE_GENERATE_MODELS),
]


@pytest.mark.parametrize(("call", "model"), _MODEL_CASES)
def test_sync_model_path_a_proxy_could_move_is_refused(recorder: _Recorder, call: str, model: str) -> None:
    with SIEClient(f"{recorder.origin}/prefix") as client, pytest.raises(ValueError, match="segment"):
        result = _model_call(client, call, model)
        if call == "stream_generate":
            list(result)
    assert recorder.requests == []


@pytest.mark.parametrize(("call", "model"), _MODEL_CASES)
async def test_async_model_path_a_proxy_could_move_is_refused(recorder: _Recorder, call: str, model: str) -> None:
    async with SIEAsyncClient(f"{recorder.origin}/prefix") as client:
        with pytest.raises(ValueError, match="segment"):
            result = _model_call(client, call, model)
            if call == "stream_generate":
                [event async for event in result]
            else:
                await result
    assert recorder.requests == []


# A legacy pool is created on first use only after the model is checked, so a
# refused model sends nothing, not even the pool.
_POOL_MODEL_CASES = [(call, "m?x=y") for call in ["encode", "score", "extract", *_GENERATE_CALLS]]
_LEGACY_POOL = {"name": "p", "gpus": {"l4": 1}}


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize(("call", "model"), _POOL_MODEL_CASES)
def test_sync_refused_model_creates_no_legacy_pool(recorder: _Recorder, call: str, model: str) -> None:
    with (
        SIEClient(f"{recorder.origin}/prefix", pool=_LEGACY_POOL) as client,
        pytest.raises(ValueError, match="segment"),
    ):
        result = _model_call(client, call, model)
        if call == "stream_generate":
            list(result)
    assert recorder.requests == []


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize(("call", "model"), _POOL_MODEL_CASES)
async def test_async_refused_model_creates_no_legacy_pool(recorder: _Recorder, call: str, model: str) -> None:
    async with SIEAsyncClient(f"{recorder.origin}/prefix", pool=_LEGACY_POOL) as client:
        with pytest.raises(ValueError, match="segment"):
            result = _model_call(client, call, model)
            if call == "stream_generate":
                [event async for event in result]
            else:
                await result
    assert recorder.requests == []


# Both clients keep their own copy of a legacy pool spec, so a name changed
# in the caller's dict after construction never reaches the server.
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_sync_legacy_pool_spec_is_copied_at_construction(recorder: _Recorder) -> None:
    recorder.replies = [(200, b"{}", _JSON), _encoded()]
    pool: Any = {"name": "eval", "gpus": {"l4": 1}}
    with SIEClient(f"{recorder.origin}/prefix", pool=pool) as client:
        pool["name"] = "a/b"
        pool["gpus"]["l4"] = 9
        client.encode("m", {"text": "hi"}, wait_for_capacity=False)
    assert recorder.requests[:2] == [("POST", "/prefix/v1/pools"), ("POST", "/prefix/v1/encode/m")]
    assert json.loads(recorder.bodies[0]) == {"name": "eval", "gpus": {"l4": 1}}


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
async def test_async_legacy_pool_spec_is_copied_at_construction(recorder: _Recorder) -> None:
    recorder.replies = [(200, b"{}", _JSON), _encoded()]
    pool: Any = {"name": "eval", "gpus": {"l4": 1}}
    async with SIEAsyncClient(f"{recorder.origin}/prefix", pool=pool) as client:
        pool["name"] = "a/b"
        pool["gpus"]["l4"] = 9
        await client.encode("m", {"text": "hi"}, wait_for_capacity=False)
    assert recorder.requests[:2] == [("POST", "/prefix/v1/pools"), ("POST", "/prefix/v1/encode/m")]
    assert json.loads(recorder.bodies[0]) == {"name": "eval", "gpus": {"l4": 1}}


# Every pool reply is read defensively, by both clients and for every pool
# call. An error reply's detail may be a string, as FastAPI sends it, and any
# other error body is shown whole. A success reply that is not a JSON object
# raises PoolError, and one whose status is not an object only lacks a state.
_POOL_VERBS = {"create": "create", "legacy": "create", "get": "get", "delete": "delete"}
_POOL_ERROR_REPLIES = [(403, b'{"detail": "x"}', "x"), (409, b"[]", "[]")]
# JSON nested too deeply to decode raises RecursionError, not ValueError.
_DEEP_JSON = b"[" * 100_000 + b"]" * 100_000
_POOL_REPLIES_NOT_AN_OBJECT = [b"null", b"[]", b"not json", pytest.param(_DEEP_JSON, id="deep")]


def _sync_pool_call(origin: str, operation: str) -> None:
    pool: Any = {"name": "p", "gpus": {"l4": 1}} if operation == "legacy" else None
    with SIEClient(f"{origin}/prefix", pool=pool) as client:
        if operation == "create":
            client.create_pool("p", gpus={"l4": 1})
        elif operation == "get":
            client.get_pool("p")
        elif operation == "delete":
            client.delete_pool("p")
        else:
            client.encode("m", {"text": "hi"}, wait_for_capacity=False)


async def _async_pool_call(origin: str, operation: str) -> None:
    pool: Any = {"name": "p", "gpus": {"l4": 1}} if operation == "legacy" else None
    async with SIEAsyncClient(f"{origin}/prefix", pool=pool) as client:
        if operation == "create":
            await client.create_pool("p", gpus={"l4": 1})
        elif operation == "get":
            await client.get_pool("p")
        elif operation == "delete":
            await client.delete_pool("p")
        else:
            await client.encode("m", {"text": "hi"}, wait_for_capacity=False)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("operation", list(_POOL_VERBS))
@pytest.mark.parametrize(("status", "body", "shown"), _POOL_ERROR_REPLIES)
def test_sync_pool_error_reply_raises_pool_error(
    recorder: _Recorder, operation: str, status: int, body: bytes, shown: str
) -> None:
    recorder.replies = [(status, body, _JSON)]
    with pytest.raises(PoolError) as error:
        _sync_pool_call(recorder.origin, operation)
    assert str(error.value) == f"Failed to {_POOL_VERBS[operation]} pool 'p': {shown}"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("operation", list(_POOL_VERBS))
@pytest.mark.parametrize(("status", "body", "shown"), _POOL_ERROR_REPLIES)
async def test_async_pool_error_reply_raises_pool_error(
    recorder: _Recorder, operation: str, status: int, body: bytes, shown: str
) -> None:
    recorder.replies = [(status, body, _JSON)]
    with pytest.raises(PoolError) as error:
        await asyncio.wait_for(_async_pool_call(recorder.origin, operation), timeout=5)
    assert str(error.value) == f"Failed to {_POOL_VERBS[operation]} pool 'p': {shown}"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("operation", list(_POOL_VERBS))
def test_sync_pool_error_reply_nested_too_deeply_raises_pool_error(recorder: _Recorder, operation: str) -> None:
    recorder.replies = [(400, _DEEP_JSON, _JSON)]
    with pytest.raises(PoolError, match=rf"^Failed to {_POOL_VERBS[operation]} pool 'p': \[\[\["):
        _sync_pool_call(recorder.origin, operation)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("operation", list(_POOL_VERBS))
async def test_async_pool_error_reply_nested_too_deeply_raises_pool_error(recorder: _Recorder, operation: str) -> None:
    recorder.replies = [(400, _DEEP_JSON, _JSON)]
    with pytest.raises(PoolError, match=rf"^Failed to {_POOL_VERBS[operation]} pool 'p': \[\[\["):
        await asyncio.wait_for(_async_pool_call(recorder.origin, operation), timeout=5)


# Server text in a pool error is cleaned and capped like any other.
_POOL_LONG_ERRORS = [
    pytest.param(json.dumps({"detail": "a\r\nb" + "x" * 5000}).encode(), "abxxx", id="detail"),
    pytest.param(_DEEP_JSON, "[[[", id="deep"),
]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("operation", list(_POOL_VERBS))
@pytest.mark.parametrize(("body", "start"), _POOL_LONG_ERRORS)
def test_sync_pool_error_text_is_cleaned_and_capped(
    recorder: _Recorder, operation: str, body: bytes, start: str
) -> None:
    recorder.replies = [(400, body, _JSON)]
    with pytest.raises(PoolError) as error:
        _sync_pool_call(recorder.origin, operation)
    prefix = f"Failed to {_POOL_VERBS[operation]} pool 'p': "
    assert str(error.value).startswith(prefix + start)
    assert "more characters]" in str(error.value)
    assert len(str(error.value)) < len(prefix) + SERVER_TEXT_LIMIT + 40


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("operation", list(_POOL_VERBS))
@pytest.mark.parametrize(("body", "start"), _POOL_LONG_ERRORS)
async def test_async_pool_error_text_is_cleaned_and_capped(
    recorder: _Recorder, operation: str, body: bytes, start: str
) -> None:
    recorder.replies = [(400, body, _JSON)]
    with pytest.raises(PoolError) as error:
        await asyncio.wait_for(_async_pool_call(recorder.origin, operation), timeout=5)
    prefix = f"Failed to {_POOL_VERBS[operation]} pool 'p': "
    assert str(error.value).startswith(prefix + start)
    assert "more characters]" in str(error.value)
    assert len(str(error.value)) < len(prefix) + SERVER_TEXT_LIMIT + 40


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("operation", ["create", "legacy", "get"])
@pytest.mark.parametrize("body", _POOL_REPLIES_NOT_AN_OBJECT)
def test_sync_pool_success_reply_that_is_not_an_object_raises_pool_error(
    recorder: _Recorder, operation: str, body: bytes
) -> None:
    recorder.replies = [(200, body, _JSON)]
    with pytest.raises(PoolError) as error:
        _sync_pool_call(recorder.origin, operation)
    assert str(error.value) == f"Failed to {_POOL_VERBS[operation]} pool 'p': the reply is not a JSON object"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("operation", ["create", "legacy", "get"])
@pytest.mark.parametrize("body", _POOL_REPLIES_NOT_AN_OBJECT)
async def test_async_pool_success_reply_that_is_not_an_object_raises_pool_error(
    recorder: _Recorder, operation: str, body: bytes
) -> None:
    recorder.replies = [(200, body, _JSON)]
    with pytest.raises(PoolError) as error:
        await asyncio.wait_for(_async_pool_call(recorder.origin, operation), timeout=5)
    assert str(error.value) == f"Failed to {_POOL_VERBS[operation]} pool 'p': the reply is not a JSON object"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("operation", ["create", "legacy"])
def test_sync_pool_reply_with_a_status_that_is_not_an_object_is_accepted(recorder: _Recorder, operation: str) -> None:
    recorder.replies = [(200, b'{"status": "active"}', _JSON), _encoded()]
    _sync_pool_call(recorder.origin, operation)
    assert recorder.requests[0] == ("POST", "/prefix/v1/pools")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("operation", ["create", "legacy"])
async def test_async_pool_reply_with_a_status_that_is_not_an_object_is_accepted(
    recorder: _Recorder, operation: str
) -> None:
    recorder.replies = [(200, b'{"status": "active"}', _JSON), _encoded()]
    await asyncio.wait_for(_async_pool_call(recorder.origin, operation), timeout=5)
    assert recorder.requests[0] == ("POST", "/prefix/v1/pools")


# A server reply nested too deeply to decode is treated as one that is not
# JSON wherever the SDK reads a reply: the endpoint probe, a stream chunk and
# a status message.
def test_sync_endpoint_probe_with_a_deeply_nested_reply_is_a_worker(recorder: _Recorder) -> None:
    recorder.replies = [(200, _DEEP_JSON, _JSON)]
    with SIEClient(recorder.origin) as client:
        assert client._detect_endpoint_type() == "worker"


async def test_async_endpoint_probe_with_a_deeply_nested_reply_is_a_worker(recorder: _Recorder) -> None:
    recorder.replies = [(200, _DEEP_JSON, _JSON)]
    async with SIEAsyncClient(recorder.origin) as client:
        assert await client._detect_endpoint_type() == "worker"


_DEEP_SSE = (200, b"data: " + _DEEP_JSON + b"\n\n", {"Content-Type": "text/event-stream"})


def test_sync_stream_chunk_nested_too_deeply_raises_request_error(recorder: _Recorder) -> None:
    recorder.replies = [_DEEP_SSE]
    with (
        SIEClient(recorder.origin) as client,
        pytest.raises(RequestError, match=r"Malformed SSE chunk from server \(RecursionError\)") as raised,
    ):
        list(client.stream_generate("m", "hi", max_new_tokens=4))
    _assert_without_chain(raised)


async def test_async_stream_chunk_nested_too_deeply_raises_request_error(recorder: _Recorder) -> None:
    recorder.replies = [_DEEP_SSE]
    async with SIEAsyncClient(recorder.origin) as client:
        with pytest.raises(RequestError, match=r"Malformed SSE chunk from server \(RecursionError\)") as raised:
            async for _ in client.stream_generate("m", "hi", max_new_tokens=4):
                pass
    _assert_without_chain(raised)


# An error in the first streamed event is raised through the same handling
# as an error reply, which cleans and caps the server's text once. Its
# marker counts the characters the server sent, not those of a text the
# chunk parser had already cut.
_LONG_STREAM_ERROR = "a\r\nforged\x1b[31m" + "x" * 5000
_FIRST_EVENT_ERROR_SSE = (
    200,
    b"data: " + json.dumps({"error": {"code": "INTERNAL", "message": _LONG_STREAM_ERROR}}).encode() + b"\n\n",
    {"Content-Type": "text/event-stream"},
)
_FIRST_EVENT_MARKER = f"... [{len(_LONG_STREAM_ERROR) - 3 - SERVER_TEXT_LIMIT} more characters]"


def _assert_capped_once(message: str) -> None:
    assert message.startswith("aforged[31mxxx")
    assert message.endswith(_FIRST_EVENT_MARKER)
    assert len(message) == SERVER_TEXT_LIMIT + len(_FIRST_EVENT_MARKER)


def test_sync_first_event_error_is_capped_once(recorder: _Recorder) -> None:
    recorder.replies = [_FIRST_EVENT_ERROR_SSE]
    with SIEClient(recorder.origin) as client, pytest.raises(ServerError) as raised:
        list(client.stream_generate("m", "hi", max_new_tokens=4, wait_for_capacity=False))
    _assert_capped_once(str(raised.value))


async def test_async_first_event_error_is_capped_once(recorder: _Recorder) -> None:
    recorder.replies = [_FIRST_EVENT_ERROR_SSE]
    async with SIEAsyncClient(recorder.origin) as client:
        with pytest.raises(ServerError) as raised:
            async for _ in client.stream_generate("m", "hi", max_new_tokens=4, wait_for_capacity=False):
                pass
    _assert_capped_once(str(raised.value))


# The server's text reaches the first-event reply as sent. A lone surrogate
# in it cannot be encoded as UTF-8, so the reply must still be built, and
# the typed error raised without the surrogate.
_SURROGATE_FIRST_EVENT_SSE = (
    200,
    b'data: {"error":{"code":"INTERNAL","message":"a\\ud800b"}}\n\n',
    {"Content-Type": "text/event-stream"},
)


def _assert_surrogate_removed(error: ServerError) -> None:
    assert str(error) == "ab"
    assert "\ud800" not in repr(error)
    assert "\\ud800" not in repr(error)


def test_sync_first_event_error_with_a_lone_surrogate_is_typed(recorder: _Recorder) -> None:
    recorder.replies = [_SURROGATE_FIRST_EVENT_SSE]
    with SIEClient(recorder.origin) as client, pytest.raises(ServerError) as raised:
        list(client.stream_generate("m", "hi", max_new_tokens=4, wait_for_capacity=False))
    _assert_surrogate_removed(raised.value)


async def test_async_first_event_error_with_a_lone_surrogate_is_typed(recorder: _Recorder) -> None:
    recorder.replies = [_SURROGATE_FIRST_EVENT_SSE]
    async with SIEAsyncClient(recorder.origin) as client:
        with pytest.raises(ServerError) as raised:
            async for _ in client.stream_generate("m", "hi", max_new_tokens=4, wait_for_capacity=False):
                pass
    _assert_surrogate_removed(raised.value)


# A chunk that is not JSON raises RequestError too. The decoder's error holds
# the chunk, so it is neither the cause nor the context.
_NOT_JSON_SSE = (200, b"data: {not json, fake-body-marker\n\n", {"Content-Type": "text/event-stream"})


def _assert_without_chain(raised: pytest.ExceptionInfo[Any]) -> None:
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    assert "fake-body-marker" not in "".join(traceback.format_exception(raised.value))


def test_sync_stream_chunk_that_is_not_json_raises_request_error(recorder: _Recorder) -> None:
    recorder.replies = [_NOT_JSON_SSE]
    with (
        SIEClient(recorder.origin) as client,
        pytest.raises(RequestError, match=r"Malformed SSE chunk from server \(JSONDecodeError at char 1\)") as raised,
    ):
        list(client.stream_generate("m", "hi", max_new_tokens=4))
    _assert_without_chain(raised)


async def test_async_stream_chunk_that_is_not_json_raises_request_error(recorder: _Recorder) -> None:
    recorder.replies = [_NOT_JSON_SSE]
    async with SIEAsyncClient(recorder.origin) as client:
        with pytest.raises(
            RequestError, match=r"Malformed SSE chunk from server \(JSONDecodeError at char 1\)"
        ) as raised:
            async for _ in client.stream_generate("m", "hi", max_new_tokens=4):
                pass
    _assert_without_chain(raised)


# A watch() message nested too deeply to decode, not JSON, or not UTF-8
# raises SIEConnectionError. The decoder's error holds the message, so it is
# neither the cause nor the context.
@pytest.mark.parametrize(
    "message",
    [
        _DEEP_JSON.decode(),
        "{not json, fake-body-marker",
        b"fake-body-marker \xff",
    ],
    ids=["nested_too_deeply", "not_json", "not_utf8"],
)
@pytest.mark.parametrize("synchronous", [False, True])
async def test_watch_message_that_cannot_be_decoded_raises_connection_error(
    synchronous: bool, message: str | bytes
) -> None:
    async def handler(connection: Any) -> None:
        await connection.send(message)

    async with serve(handler, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        with pytest.raises(SIEConnectionError, match="WebSocket error") as raised:
            if synchronous:

                def consume() -> list[object]:
                    with SIEClient(url) as client:
                        return list(client.watch(mode="worker"))

                await asyncio.to_thread(consume)
            else:
                async with SIEAsyncClient(url) as client:
                    async for _ in client.watch(mode="worker"):
                        pass
    _assert_without_chain(raised)


# A configured http_client cannot reach a base URL with userinfo: its own
# base URL keeps the userinfo in every request URL, and the client could not
# confine its requests to that origin. The pair is refused at construction,
# without showing the userinfo, and the http_client is left as it was.
@pytest.mark.parametrize("base", ["https://u:s3cret@gateway.test", "https://u:s3cret@gateway.test/prefix"])
def test_sync_http_client_with_a_userinfo_base_url_is_refused(monkeypatch: pytest.MonkeyPatch, base: str) -> None:
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    http = httpx.Client(base_url=base)
    try:
        with pytest.raises(ValueError, match="http_client") as error:
            SIEClient(base, http_client=http)
        assert "s3cret" not in str(error.value)
        assert "s3cret" not in repr(error.value)
        assert error.value.__cause__ is None
        assert http.event_hooks["request"] == []
        assert "Authorization" not in http.headers
    finally:
        http.close()


# The async client checks every relative path it joins. A query is not part
# of the path, and the paths the SDK builds pass.
@pytest.mark.parametrize(
    "path",
    [
        "/v1/files/..%2F..%2Fx",
        "/v1/files/a%5c..%5cb",
        "/v1/x/..;/y",
        "/v1/x/%2e%2e%3b/y",
        "/v1//x",
        "/v1/./x",
        "/v1/x//",
        "/v1/x%2F",
        "/v1/x/./",
        "//",
        "/v1/x/\t../y",
        "/v1/x/%09../y",
        "/v1/x/..%0D/y",
        "/v1/x/%0a",
        "/v1/x\x00",
        "/v1/x%7f",
        "/v1/x\udcff",
        "/v1/\ud800/y",
    ],
)
def test_check_request_path_refuses_a_path_a_proxy_could_move(path: str) -> None:
    with pytest.raises(ValueError, match="segment"):
        check_request_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/v1/models",
        f"/v1/result?{_TOKEN}=a/../b",
        "/v1/files/..%252F..%252Fx",
        "/v1/encode/org/m",
        "/v1/result/",
        f"/v1/result/?{_TOKEN}=t",
    ],
)
def test_check_request_path_keeps_an_sdk_path(path: str) -> None:
    assert check_request_path(path) == path


# An internationalized host reaches the wire in its xn-- form: httpx and
# aiohttp both encode it. The origin checks compare a host as the transports
# send it, so a base URL written in Unicode keeps its credentials, a lookalike
# host gets none, and a host the two transports would not send the same way
# matches nothing.
_IDN_BASE = "https://b\u00fccher.test"
_IDN_WIRE = "https://xn--bcher-kva.test"
_IDN_LOOKALIKES = [
    "https://bucher.test",  # no umlaut
    "https://b\u0430cher.test",  # Cyrillic a
    "https://b\u00fccher.test.evil",
]


@pytest.mark.parametrize(
    ("base", "request_url"), [(_IDN_BASE, _IDN_WIRE), (_IDN_WIRE, _IDN_BASE), (_IDN_BASE, _IDN_BASE)]
)
def test_an_idn_host_matches_its_xn_form(base: str, request_url: str) -> None:
    assert request_matches_base_url_origin(base, f"{request_url}/v1/models")
    assert request_under_base_url(base, f"{request_url}/v1/models")
    assert websocket_matches_base_url_origin(base, request_url.replace("https://", "wss://") + "/ws/cluster-status")


@pytest.mark.parametrize("request_url", _IDN_LOOKALIKES)
def test_an_idn_lookalike_host_does_not_match(request_url: str) -> None:
    for base in (_IDN_BASE, _IDN_WIRE):
        assert not request_matches_base_url_origin(base, f"{request_url}/v1/models")
        assert not websocket_matches_base_url_origin(base, request_url.replace("https://", "wss://") + "/ws")


def test_a_host_the_transports_would_send_differently_matches_nothing() -> None:
    # httpx refuses a fullwidth letter, which aiohttp's encoder maps to ASCII.
    fullwidth = "https://\uff42\u00fccher.test"
    assert not request_matches_base_url_origin(fullwidth, f"{fullwidth}/v1/models")
    assert not request_matches_base_url_origin(_IDN_BASE, f"{fullwidth}/v1/models")


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_base_url_headers_on_a_host_that_cannot_be_compared_say_so(client_class: Any) -> None:
    with pytest.raises(
        ValueError, match=r"^base_url_headers need a base_url host both transports send the same way"
    ) as raised:
        client_class("https://\uff42\u00fccher.test", base_url_headers={"X-Edge": "edge"})
    assert "\uff42" not in str(raised.value)


def test_a_trailing_dot_names_a_different_host() -> None:
    assert _transport_host("b.test.") == "b.test."
    assert not request_matches_base_url_origin("https://b.test", "https://b.test./v1/models")
    assert not request_matches_base_url_origin("https://b.test.", "https://b.test/v1/models")


# _transport_host encodes with yarl.URL.build, and aiohttp sends what
# yarl.URL(str) parses. The two must give the same host.
@pytest.mark.parametrize(
    "host",
    [
        "b\u00fccher.test",
        "B\u00dcCHER.test",
        "xn--bcher-kva.test",
        "b\u0430cher.test",
        "\uff42\u00fccher.test",
        "::1",
        "b.test.",
    ],
)
def test_yarl_builds_and_parses_a_host_alike(host: str) -> None:
    url = f"http://[{host}]/" if ":" in host else f"http://{host}/"
    assert yarl.URL.build(scheme="http", host=host).raw_host == yarl.URL(url).raw_host


def test_the_transports_encode_a_fullwidth_host_differently() -> None:
    # The premise of matching only through a form both would send.
    host = "\uff42\u00fccher.test"
    with pytest.raises(httpx.InvalidURL):
        httpx.URL(scheme="http", host=host)
    assert yarl.URL.build(scheme="http", host=host).raw_host == "xn--bcher-kva.test"
    assert _transport_host(host) is None


def test_sync_idn_base_url_userinfo_is_sent_only_to_its_host() -> None:
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200)

    auth = _OriginBasicAuth(f"{_IDN_BASE}/prefix", ("u", "s3cret"))
    with httpx.Client(auth=auth, transport=httpx.MockTransport(answer)) as client:
        for url in [f"{_IDN_BASE}/prefix/v1/models", f"{_IDN_WIRE}/prefix/v1/models", *_IDN_LOOKALIKES]:
            client.get(url)
    assert [request.headers.get("Authorization") for request in sent] == [_BASIC_AUTH] * 2 + [None] * 3


def test_sync_idn_base_url_with_an_http_client_sends_its_edge_header() -> None:
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        status, body, headers = _encoded()
        return httpx.Response(status, content=body, headers=headers)

    http = httpx.Client(base_url=_IDN_BASE, transport=httpx.MockTransport(answer))
    with SIEClient(_IDN_BASE, api_key="", http_client=http, base_url_headers={"X-Edge": "edge"}) as client:
        client.encode("m", {"text": "hi"}, wait_for_capacity=False)
    assert [(str(request.url), request.headers.get("X-Edge")) for request in sent] == [
        (f"{_IDN_WIRE}/v1/encode/m", "edge")
    ]


@pytest.mark.parametrize("ref_base", [_IDN_WIRE, _IDN_BASE])
async def test_async_idn_base_url_sends_its_edge_header_to_either_form(ref_base: str) -> None:
    async with SIEAsyncClient(_IDN_BASE, api_key="", base_url_headers={"X-Edge": "edge"}) as client:
        assert client._headers_for_request(f"{ref_base}/v1/refs/a", None) == {"X-Edge": "edge"}
        for lookalike in _IDN_LOOKALIKES:
            assert client._headers_for_request(f"{lookalike}/v1/refs/a", None) == {}


def test_the_environment_key_is_scoped_to_an_idn_origin_in_either_form(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_API_KEY", "env-key")
    monkeypatch.setenv("SIE_BASE_URL", _IDN_WIRE)
    assert resolve_api_key(None, _IDN_BASE) == "env-key"
    assert resolve_api_key(None, "https://bucher.test") is None


# The gpu argument, and the pool name it may name, are sent as headers.
# A value that is not ASCII, or holds a control character, made httpx raise
# an encoder error quoting it, or could add a header. Both clients refuse
# it before sending, without repeating it.
_UNSENDABLE_GPUS = [
    "fake-gpu\r\nX-Injected: 1",
    "fake-pool\u00e9/l4",
    "l4-fake\u201c",
    "l4-fake ",
    "l4-fake\t",
    "fake-pool /l4",
    "fake-pool/\tl4",
]


@pytest.mark.parametrize("gpu", _UNSENDABLE_GPUS)
def test_sync_gpu_that_cannot_be_a_header_is_refused(recorder: _Recorder, gpu: str) -> None:
    with SIEClient(recorder.origin, api_key="") as client, pytest.raises(ValueError, match="gpu") as raised:
        client.encode("m", {"text": "hi"}, gpu=gpu, wait_for_capacity=False)
    assert "fake" not in str(raised.value)
    assert recorder.requests == []


@pytest.mark.parametrize("gpu", _UNSENDABLE_GPUS)
async def test_async_gpu_that_cannot_be_a_header_is_refused(recorder: _Recorder, gpu: str) -> None:
    async with SIEAsyncClient(recorder.origin, api_key="") as client:
        with pytest.raises(ValueError, match="gpu") as raised:
            await client.encode("m", {"text": "hi"}, gpu=gpu, wait_for_capacity=False)
    assert "fake" not in str(raised.value)
    assert recorder.requests == []


# h11 refuses a header value that begins or ends with a space or tab, and
# its error quotes the value. aiohttp sends it as it is. Both clients refuse
# such a key, edge header or pool name at construction, without repeating it.
_EDGE_WHITESPACE = ["fake-value ", "fake-value\t"]
_WHITESPACE_MESSAGE = "must not begin or end with a space or tab"


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
@pytest.mark.parametrize("value", _EDGE_WHITESPACE)
def test_api_key_with_edge_whitespace_fails_construction(client_class: Any, value: str) -> None:
    with pytest.raises(ValueError, match=f"api_key {_WHITESPACE_MESSAGE}") as raised:
        client_class("https://gateway.test", api_key=value)
    assert "fake" not in str(raised.value)


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
@pytest.mark.parametrize("value", _EDGE_WHITESPACE)
def test_edge_header_with_edge_whitespace_fails_construction(client_class: Any, value: str) -> None:
    with pytest.raises(ValueError, match=f"'X-Edge' {_WHITESPACE_MESSAGE}") as raised:
        client_class("https://gateway.test", base_url_headers={"X-Edge": value})
    assert "fake" not in str(raised.value)


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
@pytest.mark.parametrize("value", _EDGE_WHITESPACE)
def test_pool_name_with_edge_whitespace_fails_construction(client_class: Any, value: str) -> None:
    # path_segment already refused a tab, as a control character, in its own words.
    with pytest.raises(ValueError, match="pool name") as raised:
        client_class("https://gateway.test", pool={"name": value, "gpus": {"l4": 1}})
    assert "fake" not in str(raised.value)


# A 2xx reply whose body is not JSON, or is nested too deeply to decode,
# raised the decoder's ValueError or RecursionError out of these calls. Each
# now raises RequestError as a malformed reply, and the decoder's error,
# which can hold the body, is neither the cause nor the context.
_UNDECODABLE_BODIES = [b"{not json, fake-body-marker", b'["fake-body-marker", ' + _DEEP_JSON + b"]"]
_ESTIMATE_ARGS = ("/v1/encode/BAAI/bge-m3", {"items": [{"text": "Hello"}]})
_READERS: dict[str, Any] = {
    "list_models": lambda client: client.list_models(),
    "estimate": lambda client: client.estimate(*_ESTIMATE_ARGS),
    "recommend": lambda client: client.recommend("encode"),
    "get_model": lambda client: client.get_model("m"),
    "get_capacity": lambda client: client.get_capacity(),
    "jobs.get": lambda client: client.jobs.get("job-1"),
    "files.retrieve": lambda client: client.files.retrieve("file-1"),
    "batches.retrieve": lambda client: client.batches.retrieve("batch-1"),
    "files.upload": lambda client: client.files.upload(b"{}\n"),
}


def _assert_malformed_reply(raised: pytest.ExceptionInfo[RequestError]) -> None:
    assert "Malformed" in str(raised.value)
    assert raised.value.status_code == 200
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    assert "fake-body-marker" not in "".join(traceback.format_exception(raised.value))


@pytest.mark.parametrize("body", _UNDECODABLE_BODIES, ids=["not_json", "nested_too_deeply"])
@pytest.mark.parametrize("reader", list(_READERS))
def test_sync_reply_that_cannot_be_decoded_raises_request_error(recorder: _Recorder, reader: str, body: bytes) -> None:
    recorder.replies = [(200, body, _JSON)]
    with SIEClient(recorder.origin, api_key="") as client, pytest.raises(RequestError) as raised:
        _READERS[reader](client)
    _assert_malformed_reply(raised)


@pytest.mark.parametrize("body", _UNDECODABLE_BODIES, ids=["not_json", "nested_too_deeply"])
@pytest.mark.parametrize("reader", list(_READERS))
async def test_async_reply_that_cannot_be_decoded_raises_request_error(
    recorder: _Recorder, reader: str, body: bytes
) -> None:
    recorder.replies = [(200, body, _JSON)]
    async with SIEAsyncClient(recorder.origin, api_key="") as client:
        with pytest.raises(RequestError) as raised:
            await _READERS[reader](client)
    _assert_malformed_reply(raised)
