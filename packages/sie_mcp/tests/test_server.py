import base64
import json
from typing import Any
from urllib.parse import urlparse

import aiohttp
import httpx
import pytest

# sie_mcp.server pulls in FastMCP (`mcp`), which is intentionally outside the public
# dependency closure — skip these in environments (integration/docker) without it.
pytest.importorskip("mcp")

from sie_mcp import server as server_module
from sie_mcp.app import build_app
from sie_mcp.config import (
    DEFAULT_MAX_DOCUMENT_BYTES,
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_VLOCR_MODEL,
    MCPConfig,
)
from sie_mcp.server import _client_headers, _lifespan, _page_spans, _resolve_text_input, _transport_security
from sie_sdk import SIEAsyncClient
from starlette.testclient import TestClient


def _cfg(**overrides: object) -> MCPConfig:
    base: dict[str, object] = {
        "sie_base_url": "http://localhost:8080",
        "sie_api_key": None,
        "connector_secrets": {},
        "allow_anonymous": False,
        "allowed_hosts": [],
        "max_document_bytes": DEFAULT_MAX_DOCUMENT_BYTES,
        "max_image_bytes": DEFAULT_MAX_IMAGE_BYTES,
        "docling_model": "docling",
        "generate_model": "Qwen/Qwen3.5-4B",
        "extract_model": "urchade/gliner_multi-v2.1",
        "pii_model": "urchade/gliner_multi_pii-v1",
        "max_output_tokens": 4096,
        "vlocr_model": DEFAULT_VLOCR_MODEL,
        "encode_model": "BAAI/bge-m3",
        "rerank_model": "BAAI/bge-reranker-v2-m3",
        "caption_model": "microsoft/Florence-2-base-ft",
        "embed_model": "openai/clip-vit-base-patch32",
        "image_labels": [],
        "image_top_k": 5,
        "gpu": None,
        "docs_gpu": None,
        "extract_gpu": None,
        "generate_gpu": None,
        "image_gpu": None,
        "qa_gpu": None,
        "timeout_s": 300.0,
        "qa_top_k": 5,
        "qa_rerank_candidates": 20,
        "qa_chunk_chars": 1200,
        "qa_chunk_overlap_chars": 200,
        "qa_max_tokens": 512,
        "qa_max_document_chars": 2_000_000,
        "qa_max_questions": 50,
        "qa_max_chunks": 2000,
        "oauth_enabled": True,
        "public_base_url": None,
        "oauth_redirect_uris": ("https://claude.ai/api/mcp/auth_callback",),
    }
    base.update(overrides)
    return MCPConfig(**base)  # type: ignore[arg-type]


def test_transport_security_disabled_without_allowed_hosts() -> None:
    # No allow-list: FastMCP's localhost-only default would 421 the remote /mcp endpoint,
    # so Host validation is off (the connector-secret auth is the access control).
    settings = _transport_security(_cfg(allowed_hosts=[]))
    assert settings.enable_dns_rebinding_protection is False


def test_transport_security_scopes_to_allowed_hosts() -> None:
    settings = _transport_security(_cfg(allowed_hosts=["mcp.example.com"]))
    assert settings.enable_dns_rebinding_protection is True
    assert settings.allowed_hosts == ["mcp.example.com"]
    # Compare parsed (scheme, host) pairs rather than substring-matching the origin
    # strings, so the assertion is exact (and not flagged as URL substring checks).
    parsed_origins = {
        (parsed.scheme, parsed.hostname) for parsed in (urlparse(origin) for origin in settings.allowed_origins)
    }
    assert ("https", "mcp.example.com") in parsed_origins
    assert ("http", "mcp.example.com") in parsed_origins


async def test_resolve_text_input_rejects_plain_content_over_payload_cap() -> None:
    with pytest.raises(ValueError, match="content exceeds 4 bytes"):
        await _resolve_text_input(
            object(),
            _cfg(max_document_bytes=4),
            content="abcde",
            content_base64=None,
            document_base64=None,
            filename=None,
            engine="auto",
        )


async def test_resolve_text_input_counts_plain_content_as_utf8_bytes() -> None:
    text, metadata = await _resolve_text_input(
        object(),
        _cfg(max_document_bytes=4),
        content="éé",
        content_base64=None,
        document_base64=None,
        filename=None,
        engine="auto",
    )

    assert text == "éé"
    assert metadata == {"input_type": "content"}


def test_page_spans_come_from_the_converted_document() -> None:
    spans = [{"page": 1, "start": 0, "end": 10}]
    metadata = {"input_type": "document_base64", "document_metadata": {"page_spans": spans}}

    assert _page_spans(metadata) == spans
    assert _page_spans({"input_type": "document_base64", "document_metadata": {}}) is None
    assert _page_spans({"input_type": "content"}) is None


class _RecordingClient:
    def __init__(self, base_url: str, **kwargs: object) -> None:
        self.base_url = base_url
        self.kwargs = kwargs

    async def close(self) -> None:
        pass


async def test_sie_calls_name_the_client_in_the_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_BASE_URL", "https://api.example.com")
    monkeypatch.setattr(server_module, "SIEAsyncClient", _RecordingClient)

    async with _lifespan(MCPConfig.from_env(), object()) as state:  # type: ignore[arg-type]
        client = state["client"]

    user_agent = client.kwargs["base_url_headers"]["User-Agent"]
    assert user_agent.split("/")[0] == "sie-mcp"


@pytest.mark.parametrize("base_url", ["http://localhost:8080", "https://user:secret@gateway.example.com"])
def test_no_user_agent_header_where_the_sdk_refuses_origin_headers(base_url: str) -> None:
    assert _client_headers(base_url) is None


@pytest.mark.parametrize(
    "base_url",
    ["https://api.example.com", "HTTPS://api.example.com:8443", "http://localhost:8080", "https://u:p@example.com"],
)
async def test_client_headers_are_accepted_by_the_sdk(base_url: str) -> None:
    client = SIEAsyncClient(base_url, api_key="", base_url_headers=_client_headers(base_url))
    await client.close()


_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}},
}


def _anonymous_edge_status(
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
    allowed_hosts: str = "",
    client: tuple[str, int] = ("127.0.0.1", 50000),
) -> int:
    for name in ("SIE_MCP_CONNECTOR_SECRETS", "SIE_MCP_PUBLIC_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SIE_API_KEY", "placeholder")
    monkeypatch.setenv("SIE_BASE_URL", "https://sie.example.invalid")
    monkeypatch.setenv("SIE_MCP_ALLOW_ANONYMOUS", "true")
    monkeypatch.setenv("SIE_MCP_ALLOWED_HOSTS", allowed_hosts)
    # The test client reports this origin as the bound address and the Host.
    with TestClient(build_app(), base_url="http://127.0.0.1:8088", client=client) as test_client:
        response = test_client.post(
            "/mcp",
            json=_INITIALIZE,
            headers={"Accept": "application/json, text/event-stream", **headers},
        )
    return response.status_code


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 200),
        ({"Origin": "http://localhost:8088"}, 200),
        ({"Host": "evil.example"}, 421),
        ({"Host": "evil.example:8088"}, 421),
        ({"Origin": "https://evil.example"}, 403),
    ],
)
def test_anonymous_edge_without_allowed_hosts_serves_loopback_only(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str], status: int
) -> None:
    assert _anonymous_edge_status(monkeypatch, headers) == status


def test_anonymous_edge_without_allowed_hosts_refuses_a_lan_client(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _anonymous_edge_status(monkeypatch, {"Host": "localhost:8088"}, client=("192.168.1.20", 50000)) == 403


def test_anonymous_edge_with_allowed_hosts_uses_that_list(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _anonymous_edge_status(monkeypatch, {"Host": "mcp.example.com"}, "mcp.example.com") == 200
    assert _anonymous_edge_status(monkeypatch, {}, "mcp.example.com") == 421


class _FakeSIE:
    """Reports the size of a document or image, and finds no entities in a text."""

    def __init__(self, base_url: str, **kwargs: object) -> None:
        pass

    async def extract(self, model: str, items: Any, **kwargs: object) -> Any:
        if isinstance(items, list):
            return [{"entities": []} for _ in items]
        if "images" in items:
            return {"entities": [{"text": f"{len(items['images'][0])} bytes"}]}
        return {"data": {"markdown": f"{len(items['document']['data'])} bytes"}}

    async def close(self) -> None:
        pass


def _post_tool_call(monkeypatch: pytest.MonkeyPatch, tool: str, arguments: dict[str, Any]) -> httpx.Response:
    monkeypatch.setattr(server_module, "SIEAsyncClient", _FakeSIE)
    monkeypatch.delenv("SIE_MCP_PUBLIC_URL", raising=False)
    monkeypatch.setenv("SIE_MCP_CONNECTOR_SECRETS", "placeholder")
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
    headers = {"Accept": "application/json, text/event-stream", "Authorization": "Bearer placeholder"}
    with TestClient(build_app()) as client:
        return client.post("/mcp", json=call, headers=headers)


def _tool_result(response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == 200
    data = next(line for line in response.text.splitlines() if line.startswith("data: "))
    return json.loads(data.removeprefix("data: "))["result"]


@pytest.mark.parametrize(
    ("large", "small", "tool", "argument", "key"),
    [
        ("SIE_MCP_MAX_DOCUMENT_BYTES", "SIE_MCP_MAX_IMAGE_BYTES", "docs_to_markdown", "document_base64", "markdown"),
        ("SIE_MCP_MAX_IMAGE_BYTES", "SIE_MCP_MAX_DOCUMENT_BYTES", "describe_image", "image_base64", "caption"),
    ],
)
def test_the_request_limit_fits_a_file_of_the_configured_size(
    monkeypatch: pytest.MonkeyPatch, large: str, small: str, tool: str, argument: str, key: str
) -> None:
    size = 6 * 1024 * 1024
    monkeypatch.setenv(large, str(size))
    monkeypatch.setenv(small, "1024")
    monkeypatch.setenv("SIE_MCP_IMAGE_TOP_K", "0")

    for encoded in (base64.b64encode(b"x" * size), base64.encodebytes(b"x" * size)):
        result = _tool_result(_post_tool_call(monkeypatch, tool, {argument: encoded.decode()}))
        assert result["structuredContent"][key] == f"{size} bytes"

    assert _post_tool_call(monkeypatch, tool, {argument: "A" * size * 2}).status_code == 413


def test_line_breaks_in_content_base64_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    text = "zoe@example.com pays 5 EUR. " * 5
    encoded = base64.encodebytes(text.encode()).decode()

    result = _tool_result(_post_tool_call(monkeypatch, "redact_pii", {"content_base64": encoded}))

    assert result["structuredContent"]["redacted_text"] == text


def test_a_small_document_limit_does_not_lower_the_request_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_MCP_MAX_DOCUMENT_BYTES", "1024")
    monkeypatch.setenv("SIE_MCP_MAX_IMAGE_BYTES", "1024")

    response = _post_tool_call(monkeypatch, "answer_questions", {"documents": ["word " * 700_000], "questions": []})

    assert _tool_result(response)["isError"] is True


@pytest.mark.parametrize(
    ("api_key", "base_url", "expected"),
    [
        ("placeholder", None, "https://api.superlinked.com"),
        (None, None, "http://localhost:8080"),
        ("placeholder", "https://gateway.example.com", "https://gateway.example.com"),
    ],
)
async def test_lifespan_client_targets(
    monkeypatch: pytest.MonkeyPatch, api_key: str | None, base_url: str | None, expected: str
) -> None:
    for name, value in (("SIE_API_KEY", api_key), ("SIE_BASE_URL", base_url)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    async with _lifespan(MCPConfig.from_env(), object()) as state:  # type: ignore[arg-type]
        assert state["client"].base_url == expected


class _RequestRecordedError(Exception):
    pass


async def test_api_key_goes_only_to_sie_serverless(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, str | None]] = []

    async def _record(_connector: object, request: aiohttp.ClientRequest, *_args: object, **_kwargs: object) -> None:
        sent.append((str(request.url.origin()), request.headers.get("Authorization")))
        raise _RequestRecordedError

    monkeypatch.setenv("SIE_API_KEY", "placeholder")
    monkeypatch.delenv("SIE_BASE_URL", raising=False)
    monkeypatch.setattr(aiohttp.TCPConnector, "connect", _record)

    async with _lifespan(MCPConfig.from_env(), object()) as state:  # type: ignore[arg-type]
        with pytest.raises(_RequestRecordedError):
            await state["client"].encode("BAAI/bge-m3", {"text": "x"})

    assert sent
    assert set(sent) == {("https://api.superlinked.com", "Bearer placeholder")}
