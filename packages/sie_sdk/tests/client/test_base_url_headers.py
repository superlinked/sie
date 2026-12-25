"""Origin confinement for optional gateway-edge headers."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from sie_sdk import SIEAsyncClient, SIEClient
from sie_sdk.client._shared import modal_continuation_path, request_under_base_url
from sie_sdk.client.errors import RequestError
from typing_extensions import Self

BASE_URL = "https://gateway.example.test"
EDGE_HEADERS = {"Modal-Key": "wk-test", "Modal-Secret": "ws-test"}


def _json_response(body: Any) -> MagicMock:
    response = MagicMock()
    response.status_code = 200
    response.headers = {"content-type": "application/json"}
    response.content = json.dumps(body).encode()
    response.json.return_value = body
    return response


def test_sync_headers_are_copied_and_attached_only_to_exact_base_origin() -> None:
    supplied = dict(EDGE_HEADERS)
    with patch("sie_sdk.client.sync.httpx.Client") as client_cls:
        client = SIEClient(BASE_URL, base_url_headers=supplied)
        hook = client_cls.call_args.kwargs["event_hooks"]["request"][0]
        assert client_cls.call_args.kwargs["follow_redirects"] is False

        supplied["Modal-Key"] = "wk-mutated"
        same_origin = httpx.Request("GET", f"{BASE_URL}/v1/models", headers={"Modal-Key": "wk-overridden"})
        hook(same_origin)
        assert same_origin.headers["Modal-Key"] == "wk-test"
        assert same_origin.headers["Modal-Secret"] == "ws-test"

        cross_origin = httpx.Request("GET", "https://attacker.example/v1/models")
        hook(cross_origin)
        assert "Modal-Key" not in cross_origin.headers
        assert "Modal-Secret" not in cross_origin.headers
        assert client._websocket_headers("wss://gateway.example.test/ws/status")["Modal-Key"] == "wk-test"
        assert "Modal-Key" not in client._websocket_headers("wss://attacker.example/ws/status")
        client.close()


def test_sync_headers_never_ride_external_payload_refs() -> None:
    response = MagicMock(status_code=200, content=b"payload")
    with (
        patch("sie_sdk.client.sync.httpx.Client"),
        patch("sie_sdk.client.sync.httpx.get", return_value=response) as external_get,
    ):
        client = SIEClient(BASE_URL, base_url_headers=EDGE_HEADERS)
        assert client.jobs._read_ref("https://payload.example/chunk") == b"payload"
        assert external_get.call_args.kwargs["headers"] == {"Accept": "application/octet-stream"}
        assert "Modal-Key" not in external_get.call_args.kwargs["headers"]
        assert "Modal-Secret" not in external_get.call_args.kwargs["headers"]
        assert external_get.call_args.kwargs["follow_redirects"] is False
        client.close()


def test_sync_same_origin_capability_ref_gets_only_edge_headers() -> None:
    response = MagicMock(status_code=200, content=b"payload")
    with (
        patch("sie_sdk.client.sync.httpx.Client"),
        patch("sie_sdk.client.sync.httpx.get", return_value=response) as capability_get,
    ):
        client = SIEClient(BASE_URL, api_key="sie-secret", base_url_headers=EDGE_HEADERS)
        assert client.jobs._read_ref("https://GATEWAY.EXAMPLE.TEST:443/v1/jobs/job/chunk") == b"payload"

        assert capability_get.call_args.kwargs["headers"] == {
            "Accept": "application/octet-stream",
            **EDGE_HEADERS,
        }
        assert "Authorization" not in capability_get.call_args.kwargs["headers"]
        assert capability_get.call_args.kwargs["follow_redirects"] is False
        client.close()


@pytest.mark.parametrize(
    "ref",
    [
        "https://gateway.example.test.attacker.example/chunk",
        "https://gateway.example.test@attacker.example/chunk",
        "https://gateway.example.test:444/chunk",
        "http://gateway.example.test/chunk",
    ],
)
def test_sync_adversarial_ref_origins_stay_bare(ref: str) -> None:
    response = MagicMock(status_code=302, content=b"redirect", headers={"location": "https://attacker.example/chunk"})
    with (
        patch("sie_sdk.client.sync.httpx.Client"),
        patch("sie_sdk.client.sync.httpx.get", return_value=response) as ref_get,
    ):
        client = SIEClient(BASE_URL, api_key="sie-secret", base_url_headers=EDGE_HEADERS)
        with pytest.raises(RequestError):
            client.jobs._read_ref(ref)

        assert ref_get.call_count == 1
        assert ref_get.call_args.kwargs["headers"] == {"Accept": "application/octet-stream"}
        assert ref_get.call_args.kwargs["follow_redirects"] is False
        client.close()


@pytest.mark.parametrize(
    ("headers", "error"),
    [
        ({"Bad\nName": "value"}, ValueError),
        ({"X-Edge": "value\r\ninjected: yes"}, ValueError),
        ({"Authorization": "other"}, ValueError),
        ({"Idempotency-Key": "edge-owned"}, ValueError),
        ({"Keep-Alive": "timeout=5"}, ValueError),
        ({"TE": "trailers"}, ValueError),
        ({"Trailer": "X-Checksum"}, ValueError),
        ({"Upgrade": "websocket"}, ValueError),
        ({"Sec-WebSocket-Protocol": "edge-owned"}, ValueError),
        ({"X-Edge": 3}, TypeError),
    ],
)
def test_sync_rejects_unsafe_base_url_headers(headers: Any, error: type[Exception]) -> None:
    with patch("sie_sdk.client.sync.httpx.Client"), pytest.raises(error):
        SIEClient(BASE_URL, base_url_headers=headers)


# httpx sends header values as ASCII and raised UnicodeEncodeError at each
# request for any other value. Both clients refuse one at construction, and
# the error names the header without repeating its value.
@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
@pytest.mark.parametrize("value", ["s\u00e9cret-fake", "fake-\u4e2d", "fake-\U0001f600"])
def test_non_ascii_base_url_header_value_is_refused(client_class: Any, value: str) -> None:
    with pytest.raises(ValueError, match="X-Edge") as error:
        client_class(BASE_URL, base_url_headers={"X-Edge": value})
    assert "fake" not in str(error.value)


def test_async_rejects_edge_header_for_an_sdk_owned_name() -> None:
    with pytest.raises(ValueError, match="SDK-owned header"):
        SIEAsyncClient(BASE_URL, base_url_headers={"idempotency-key": "edge-owned"})


@pytest.mark.parametrize(
    "base_url",
    [
        "http://gateway.example.test",
        "http://localhost:8080",
        "gateway.example.test",
        "https://user:password@gateway.example.test",
    ],
)
def test_sync_rejects_origin_credentials_without_secure_absolute_origin(base_url: str) -> None:
    # A scheme-less base_url is rejected even earlier by the generic
    # construction-time scheme validation; either ValueError upholds the
    # "no edge headers without a secure absolute origin" property.
    with (
        patch("sie_sdk.client.sync.httpx.Client"),
        pytest.raises(ValueError, match=r"absolute https|http:// or https://"),
    ):
        SIEClient(base_url, api_key="", base_url_headers=EDGE_HEADERS)


class _AsyncRaw:
    def __init__(
        self,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
        body: bytes = b"{}",
    ) -> None:
        self.status = status
        self.headers = headers or {}
        self.body = body

    async def read(self) -> bytes:
        return self.body


class _AsyncContext:
    def __init__(self, raw: _AsyncRaw | None = None) -> None:
        self.raw = raw or _AsyncRaw()

    async def __aenter__(self) -> _AsyncRaw:
        return self.raw

    async def __aexit__(self, *_args: object) -> None:
        return None


class _FakeAsyncSession:
    def __init__(self) -> None:
        self.get_calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kwargs: Any) -> _AsyncContext:
        self.get_calls.append((url, kwargs))
        return _AsyncContext()

    async def close(self) -> None:
        return None


class _ExternalRefSession:
    def __init__(self, *, raw: _AsyncRaw | None = None, **_kwargs: Any) -> None:
        self.get_calls: list[tuple[str, dict[str, Any]]] = []
        self.raw = raw or _AsyncRaw()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    def get(self, url: str, **kwargs: Any) -> _AsyncContext:
        self.get_calls.append((url, kwargs))
        return _AsyncContext(self.raw)


@pytest.mark.asyncio
async def test_async_headers_are_exact_origin_and_redirects_are_disabled() -> None:
    supplied = dict(EDGE_HEADERS)
    client = SIEAsyncClient(BASE_URL, base_url_headers=supplied)
    session = _FakeAsyncSession()

    supplied["Modal-Key"] = "wk-mutated"
    with patch.object(client, "_ensure_session", return_value=session):
        await client._get("/v1/models")
        # A URL on another origin is refused before anything is sent, so it
        # cannot carry the edge headers or any other credential.
        with pytest.raises(ValueError, match="origin"):
            await client._get("https://attacker.example/v1/models")

    same_kwargs = session.get_calls[0][1]
    assert same_kwargs["headers"]["Modal-Key"] == "wk-test"
    assert same_kwargs["headers"]["Modal-Secret"] == "ws-test"
    assert same_kwargs["allow_redirects"] is False
    assert len(session.get_calls) == 1
    cross_headers = client._headers_for_request("https://attacker.example/v1/models", None)
    assert "Modal-Key" not in cross_headers
    assert "Modal-Secret" not in cross_headers
    assert client._headers_for_request("/v1/score", {"Modal-Key": "wk-overridden"})["Modal-Key"] == "wk-test"
    assert client._websocket_headers("wss://gateway.example.test/ws/status")["Modal-Secret"] == "ws-test"
    assert "Modal-Secret" not in client._websocket_headers("wss://attacker.example/ws/status")
    await client.close()


@pytest.mark.asyncio
async def test_async_headers_never_ride_external_payload_refs() -> None:
    session = _ExternalRefSession()
    with patch("sie_sdk.client.async_.aiohttp.ClientSession", return_value=session):
        client = SIEAsyncClient(BASE_URL, api_key="sie-secret", base_url_headers=EDGE_HEADERS)
        assert await client.jobs._read_ref("https://payload.example/chunk") == b"{}"
        assert session.get_calls == [
            (
                "https://payload.example/chunk",
                {"headers": {"Accept": "application/octet-stream"}, "allow_redirects": False},
            )
        ]
        await client.close()


@pytest.mark.asyncio
async def test_async_same_origin_capability_ref_gets_only_edge_headers_without_redirects() -> None:
    session = _ExternalRefSession()
    with patch("sie_sdk.client.async_.aiohttp.ClientSession", return_value=session) as session_cls:
        client = SIEAsyncClient(BASE_URL, api_key="sie-secret", base_url_headers=EDGE_HEADERS)
        assert await client.jobs._read_ref("https://GATEWAY.EXAMPLE.TEST:443/v1/jobs/job/chunk") == b"{}"

        assert session.get_calls == [
            (
                "https://GATEWAY.EXAMPLE.TEST:443/v1/jobs/job/chunk",
                {
                    "headers": {"Accept": "application/octet-stream", **EDGE_HEADERS},
                    "allow_redirects": False,
                },
            )
        ]
        assert "Authorization" not in session.get_calls[0][1]["headers"]
        assert "headers" not in session_cls.call_args.kwargs
        await client.close()


@pytest.mark.asyncio
async def test_async_adversarial_redirect_ref_is_not_followed_or_credentialed() -> None:
    session = _ExternalRefSession(
        raw=_AsyncRaw(
            status=302,
            headers={"location": "https://attacker.example/chunk"},
            body=b"redirect",
        )
    )
    with patch("sie_sdk.client.async_.aiohttp.ClientSession", return_value=session):
        client = SIEAsyncClient(BASE_URL, api_key="sie-secret", base_url_headers=EDGE_HEADERS)
        with pytest.raises(RequestError):
            await client.jobs._read_ref("https://gateway.example.test.attacker.example/chunk")

        assert session.get_calls == [
            (
                "https://gateway.example.test.attacker.example/chunk",
                {"headers": {"Accept": "application/octet-stream"}, "allow_redirects": False},
            )
        ]
        await client.close()


@pytest.mark.parametrize(
    "base_url",
    [
        "http://gateway.example.test",
        "http://localhost:8080",
        "gateway.example.test",
        "https://user:password@gateway.example.test",
    ],
)
def test_async_rejects_origin_credentials_without_secure_absolute_origin(base_url: str) -> None:
    # A scheme-less base_url is rejected even earlier by the generic
    # construction-time scheme validation; either ValueError upholds the
    # "no edge headers without a secure absolute origin" property.
    with pytest.raises(ValueError, match=r"absolute https|http:// or https://"):
        SIEAsyncClient(base_url, api_key="", base_url_headers=EDGE_HEADERS)


@pytest.mark.parametrize(
    "location",
    [
        "https://attacker.example/result?__modal_attempt_token=opaque",
        "https://gateway.example.test.attacker.example/result?__modal_attempt_token=opaque",
        "http://gateway.example.test/result?__modal_attempt_token=opaque",
        "https://user@gateway.example.test/result?__modal_attempt_token=opaque",
        "/result",
        "/result?__modal_attempt_token=",
        "/result?__modal_attempt_token=one&__modal_attempt_token=two",
        "/result?__modal_attempt_token=opaque#fragment",
        "/result?__modal_attempt_token=opaque\r\nX-Evil:true",
    ],
)
def test_modal_continuation_rejects_adversarial_locations(location: str) -> None:
    response = MagicMock(status_code=303, headers={"Location": location}, content=b"")

    assert modal_continuation_path("https://gateway.example.test", response) is None


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        (
            "/v1/generate/m?existing=1&__modal_attempt_token=opaque",
            "/v1/generate/m?existing=1&__modal_attempt_token=opaque",
        ),
        (
            "https://gateway.example.test/v1/generate/m?__modal_attempt_token=opaque",
            "/v1/generate/m?__modal_attempt_token=opaque",
        ),
    ],
)
def test_modal_continuation_accepts_only_exact_origin_attempt_urls(location: str, expected: str) -> None:
    response = MagicMock(status_code=303, headers={"location": location}, content=b"")

    assert modal_continuation_path("https://gateway.example.test", response) == expected


# Under a base URL with a path, a payload-store ref on the same origin gets the
# edge headers only when it is under that path, by the rules a continuation
# must meet. Any other ref is still fetched, without them.
PREFIXED_BASE_URL = f"{BASE_URL}/sie"
_REF_UNDER_PREFIX = f"{BASE_URL}/sie/v1/jobs/job/chunk?sig=a/../b"
_REFS_OFF_PREFIX = [
    f"{BASE_URL}/v1/jobs/job/chunk",
    f"{BASE_URL}/sieve/v1/jobs/job/chunk",
    f"{BASE_URL}/sie/../other/chunk",
    f"{BASE_URL}/sie/%2e%2e/other/chunk",
    f"{BASE_URL}/sie/v1/..%2Fother/chunk",
    f"{BASE_URL}/sie/v1//chunk",
    f"{BASE_URL}/sie/v1/%09../chunk",
    f"{BASE_URL}/sie/v1/..%0D/chunk",
    f"{BASE_URL}/sie/v1/c%00hunk",
    f"{BASE_URL}/sie/v1/c%7Fhunk",
]


def _sync_ref_headers(ref: str) -> dict[str, str]:
    response = MagicMock(status_code=200, content=b"payload")
    with (
        patch("sie_sdk.client.sync.httpx.Client"),
        patch("sie_sdk.client.sync.httpx.get", return_value=response) as ref_get,
    ):
        client = SIEClient(PREFIXED_BASE_URL, base_url_headers=EDGE_HEADERS)
        assert client.jobs._read_ref(ref) == b"payload"
        client.close()
    assert ref_get.call_args.args == (ref,)
    return ref_get.call_args.kwargs["headers"]


async def _async_ref_headers(ref: str) -> dict[str, str]:
    session = _ExternalRefSession()
    with patch("sie_sdk.client.async_.aiohttp.ClientSession", return_value=session):
        client = SIEAsyncClient(PREFIXED_BASE_URL, base_url_headers=EDGE_HEADERS)
        assert await client.jobs._read_ref(ref) == b"{}"
        await client.close()
    assert [url for url, _ in session.get_calls] == [ref]
    return session.get_calls[0][1]["headers"]


def test_sync_ref_under_the_base_url_path_gets_edge_headers() -> None:
    assert _sync_ref_headers(_REF_UNDER_PREFIX) == {"Accept": "application/octet-stream", **EDGE_HEADERS}


@pytest.mark.parametrize("ref", _REFS_OFF_PREFIX)
def test_sync_ref_off_the_base_url_path_is_fetched_without_edge_headers(ref: str) -> None:
    assert _sync_ref_headers(ref) == {"Accept": "application/octet-stream"}


@pytest.mark.asyncio
async def test_async_ref_under_the_base_url_path_gets_edge_headers() -> None:
    assert await _async_ref_headers(_REF_UNDER_PREFIX) == {"Accept": "application/octet-stream", **EDGE_HEADERS}


@pytest.mark.asyncio
@pytest.mark.parametrize("ref", _REFS_OFF_PREFIX)
async def test_async_ref_off_the_base_url_path_is_fetched_without_edge_headers(ref: str) -> None:
    assert await _async_ref_headers(ref) == {"Accept": "application/octet-stream"}


# A base URL path with a non-ASCII character may be written literally or
# percent-encoded, and so may a Location or a ref. Both are the same path, so
# each form matches the other. A different prefix still never matches.
# Percent escapes match in either case.
_CAFE_BASES = ["https://gateway.test/caf\u00e9", "https://gateway.test/caf%C3%A9", "https://gateway.test/caf%c3%a9"]
_CAFE_PREFIXES = ["/caf\u00e9", "/caf%C3%A9", "/caf%c3%a9"]
_OTHER_CAFE_PREFIXES = ["/cafe", "/caf%C3%A8", "/caf\u00e9s", "/caf%25C3%25A9", "/caf%C3"]


@pytest.mark.parametrize("base", _CAFE_BASES)
@pytest.mark.parametrize("prefix", _CAFE_PREFIXES)
def test_continuation_under_a_non_ascii_base_path_matches_either_form(base: str, prefix: str) -> None:
    response = MagicMock(
        status_code=303, headers={"location": f"{prefix}/v1/result?__modal_attempt_token=t"}, content=b""
    )

    assert modal_continuation_path(base, response) == "/v1/result?__modal_attempt_token=t"


@pytest.mark.parametrize("base", _CAFE_BASES)
@pytest.mark.parametrize("prefix", _CAFE_PREFIXES)
def test_ref_under_a_non_ascii_base_path_matches_either_form(base: str, prefix: str) -> None:
    assert request_under_base_url(base, f"https://gateway.test{prefix}/v1/jobs/job/chunk")


@pytest.mark.parametrize("base", _CAFE_BASES)
@pytest.mark.parametrize("prefix", _OTHER_CAFE_PREFIXES)
def test_a_different_non_ascii_prefix_never_matches(base: str, prefix: str) -> None:
    response = MagicMock(
        status_code=303, headers={"location": f"{prefix}/v1/result?__modal_attempt_token=t"}, content=b""
    )

    assert modal_continuation_path(base, response) is None
    assert not request_under_base_url(base, f"https://gateway.test{prefix}/v1/jobs/job/chunk")
