"""A base URL with a path prefix, userinfo, a query or a fragment, in both clients."""

from __future__ import annotations

import base64
import contextlib
import json
import threading
import traceback
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import msgpack
import numpy as np
import pytest
from sie_sdk import SIEAsyncClient, SIEClient
from sie_sdk.client._shared import join_base_url, modal_continuation_path
from sie_sdk.client.errors import SIEError

_MSGPACK = {"Content-Type": "application/msgpack"}
_JSON = {"Content-Type": "application/json"}
_TOKEN = "__modal_attempt_token"  # noqa: S105 - a query parameter name


class _Recorder:
    """HTTP server that answers scripted replies in order and records each request's method, path and auth."""

    def __init__(self, replies: list[tuple[int, bytes, dict[str, str]]]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, str]] = []
        self.authorizations: list[str | None] = []
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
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
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.origin = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def recorder() -> Iterator[_Recorder]:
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
        f"/prefix/v1/result/?{_TOKEN}=t",
        f"/prefix/v1/re%20sult?{_TOKEN}=t",
    ],
)
def test_continuation_outside_the_base_url_is_refused(location: str) -> None:
    assert _continuation("https://gateway.test/prefix", location) is None


def test_continuation_with_an_encoded_dot_segment_is_refused_at_the_root() -> None:
    assert _continuation("https://gateway.test", f"/v1/%2e%2e/admin?{_TOKEN}=t") is None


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
    async with SIEAsyncClient(base, connect_timeout_s=0.2) as client:
        with pytest.raises(Exception) as error:  # noqa: PT011 - any error, so long as it hides the userinfo
            await client.encode(model, {"text": "hi"}, wait_for_capacity=False, provision_timeout_s=0.5)
    assert "s3cret" not in "".join(traceback.format_exception(error.value))
    cause: BaseException | None = error.value
    while cause is not None:
        assert "s3cret" not in repr(cause)
        cause = cause.__cause__ or cause.__context__


# A file or batch id can come from the server, such as a batch's
# output_file_id. Each id is sent as one path segment, so it cannot move a
# request outside the base URL's path.
_HOSTILE_ID = "../../../tenant-b/v1/files/f"
_QUOTED_ID = "..%2F..%2F..%2Ftenant-b%2Fv1%2Ffiles%2Ff"
_ID_CALLS: dict[str, tuple[str, str]] = {
    "files.retrieve": ("GET", f"/prefix/v1/files/{_QUOTED_ID}"),
    "files.content": ("GET", f"/prefix/v1/files/{_QUOTED_ID}/content"),
    "files.delete": ("DELETE", f"/prefix/v1/files/{_QUOTED_ID}"),
    "batches.retrieve": ("GET", f"/prefix/v1/batches/{_QUOTED_ID}"),
    "batches.cancel": ("POST", f"/prefix/v1/batches/{_QUOTED_ID}/cancel"),
    "get_pool": ("GET", f"/prefix/v1/pools/{_QUOTED_ID}"),
    "delete_pool": ("DELETE", f"/prefix/v1/pools/{_QUOTED_ID}"),
}


def _id_call(client: Any, call: str) -> Any:
    owner, _, method = call.rpartition(".")
    target = getattr(client, owner) if owner else client
    return getattr(target, method)(_HOSTILE_ID)


@pytest.mark.parametrize("call", list(_ID_CALLS))
def test_sync_id_is_one_path_segment(recorder: _Recorder, call: str) -> None:
    recorder.replies = [(200, b"{}", _JSON)]
    with SIEClient(f"{recorder.origin}/prefix") as client, contextlib.suppress(SIEError):
        _id_call(client, call)
    assert recorder.requests == [_ID_CALLS[call]]


@pytest.mark.parametrize("call", list(_ID_CALLS))
async def test_async_id_is_one_path_segment(recorder: _Recorder, call: str) -> None:
    recorder.replies = [(200, b"{}", _JSON)]
    async with SIEAsyncClient(f"{recorder.origin}/prefix") as client:
        with contextlib.suppress(SIEError):
            await _id_call(client, call)
    assert recorder.requests == [_ID_CALLS[call]]


# A model name is a path by design, such as "org/name", so it is not quoted.
# One with an empty, "." or ".." segment, plain or percent-encoded, or a
# backslash, is refused before anything is sent.
_HOSTILE_MODELS = ["../../tenant-b/m", "org/../../m", "%2e%2e/%2e%2e/m", "org//m", "org\\..\\m", "m/."]
_MODEL_CALLS = ["encode", "score", "extract", "get_model"]


def _model_call(client: Any, call: str, model: str) -> Any:
    if call == "encode":
        return client.encode(model, {"text": "hi"}, wait_for_capacity=False)
    if call == "score":
        return client.score(model, {"text": "q"}, [{"text": "hi"}], wait_for_capacity=False)
    if call == "extract":
        return client.extract(model, {"text": "hi"}, labels=["person"], wait_for_capacity=False)
    return client.get_model(model)


@pytest.mark.parametrize("call", _MODEL_CALLS)
@pytest.mark.parametrize("model", _HOSTILE_MODELS)
def test_sync_model_path_with_a_dot_segment_is_refused(recorder: _Recorder, call: str, model: str) -> None:
    with SIEClient(f"{recorder.origin}/prefix") as client, pytest.raises(ValueError, match="segment"):
        _model_call(client, call, model)
    assert recorder.requests == []


@pytest.mark.parametrize("call", _MODEL_CALLS)
@pytest.mark.parametrize("model", _HOSTILE_MODELS)
async def test_async_model_path_with_a_dot_segment_is_refused(recorder: _Recorder, call: str, model: str) -> None:
    async with SIEAsyncClient(f"{recorder.origin}/prefix") as client:
        with pytest.raises(ValueError, match="segment"):
            await _model_call(client, call, model)
    assert recorder.requests == []
