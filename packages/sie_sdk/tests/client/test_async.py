import asyncio
import contextlib
import json
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import msgpack
import numpy as np
import pytest
from sie_sdk import RequestError, ServerError, SIEAsyncClient, SIEConnectionError
from sie_sdk.client.async_ import _AioResponse, _PoolCreationInFlight
from sie_sdk.client.errors import PoolError
from typing_extensions import Self

# A body usage block that malformed-extract errors must not read: like other
# malformed terminal bodies, they carry header metadata only.
_BODY_USAGE = {"credits_charged": 9, "rate_book_version": "book-from-body", "pages": 4}


def _make_response(status_code: int = 200, content: bytes = b"", headers: dict | None = None) -> _AioResponse:
    return _AioResponse(status_code, content, headers or {})


def _make_msgpack_response(data: dict, status_code: int = 200, headers: dict[str, str] | None = None) -> _AioResponse:
    return _AioResponse(status_code, msgpack.packb(data, use_bin_type=True), headers or {})


def _make_json_response(data: dict, status_code: int = 200) -> _AioResponse:
    return _AioResponse(status_code, json.dumps(data).encode(), {"content-type": "application/json"})


class TestSIEAsyncClientInit:
    """Tests for SIEAsyncClient initialization."""

    @pytest.mark.asyncio
    async def test_default_initialization(self) -> None:
        with (
            patch("sie_sdk.client.async_.aiohttp.ClientSession") as mock_session,
            patch("sie_sdk.client.async_.aiohttp.TCPConnector"),
        ):
            mock_session.return_value.close = AsyncMock()
            client = SIEAsyncClient("http://localhost:8080")
            client._ensure_session()
            mock_session.assert_called_once()
            call_kwargs = mock_session.call_args.kwargs
            assert "base_url" not in call_kwargs
            assert client._url("/v1/models") == "http://localhost:8080/v1/models"
            assert call_kwargs["headers"]["Content-Type"] == "application/msgpack"
            await client.close()

    @pytest.mark.asyncio
    async def test_custom_timeout(self) -> None:
        with (
            patch("sie_sdk.client.async_.aiohttp.ClientSession") as mock_session,
            patch("sie_sdk.client.async_.aiohttp.TCPConnector"),
        ):
            mock_session.return_value.close = AsyncMock()
            client = SIEAsyncClient("http://localhost:8080", timeout_s=60.0)
            client._ensure_session()
            call_kwargs = mock_session.call_args.kwargs
            assert call_kwargs["timeout"].total == 60.0
            await client.close()

    @pytest.mark.asyncio
    async def test_api_key_sets_auth_header(self) -> None:
        with (
            patch("sie_sdk.client.async_.aiohttp.ClientSession") as mock_session,
            patch("sie_sdk.client.async_.aiohttp.TCPConnector"),
        ):
            mock_session.return_value.close = AsyncMock()
            client = SIEAsyncClient("http://localhost:8080", api_key="secret")
            client._ensure_session()
            call_kwargs = mock_session.call_args.kwargs
            assert call_kwargs["headers"]["Authorization"] == "Bearer secret"
            await client.close()

    @pytest.mark.asyncio
    async def test_base_url_property(self) -> None:
        with (
            patch("sie_sdk.client.async_.aiohttp.ClientSession") as mock_session,
            patch("sie_sdk.client.async_.aiohttp.TCPConnector"),
        ):
            mock_session.return_value.close = AsyncMock()
            client = SIEAsyncClient("http://localhost:8080")
            assert client.base_url == "http://localhost:8080"
            await client.close()

    @pytest.mark.asyncio
    async def test_max_connections(self) -> None:
        with (
            patch("sie_sdk.client.async_.aiohttp.ClientSession") as mock_session,
            patch("sie_sdk.client.async_.aiohttp.TCPConnector") as mock_connector,
        ):
            mock_session.return_value.close = AsyncMock()
            client = SIEAsyncClient("http://localhost:8080", max_connections=512)
            client._ensure_session()
            call_kwargs = mock_connector.call_args.kwargs
            assert call_kwargs["limit"] == 512
            assert call_kwargs["limit_per_host"] == 512
            await client.close()

    @pytest.mark.asyncio
    async def test_idle_connection_is_given_up_before_uvicorn_closes_it(self) -> None:
        """A request that is sent while uvicorn closes the connection, after 5 s, is lost."""
        with patch("sie_sdk.client.async_.aiohttp.TCPConnector", wraps=aiohttp.TCPConnector) as connector:
            async with SIEAsyncClient("http://localhost:8080") as client:
                client._ensure_session()
        assert connector.call_args.kwargs["keepalive_timeout"] < 5

    @pytest.mark.asyncio
    async def test_max_concurrency_creates_semaphore(self) -> None:
        client = SIEAsyncClient("http://localhost:8080", max_concurrency=10)
        assert client._semaphore is not None
        # asyncio.Semaphore internal value check
        assert client._semaphore._value == 10  # type: ignore
        await client.close()

    @pytest.mark.asyncio
    async def test_max_concurrency_none_no_semaphore(self) -> None:
        client = SIEAsyncClient("http://localhost:8080")
        assert client._semaphore is None
        await client.close()


class TestAsyncCapacity:
    """Tests for async gateway capacity parsing."""

    @pytest.mark.asyncio
    async def test_get_capacity_preserves_worker_pressure_fields(self) -> None:
        payload = {
            "type": "gateway",
            "status": "healthy",
            "cluster": {"worker_count": 1, "gpu_count": 4, "models_loaded": 1},
            "workers": [
                {
                    "name": "worker-l4-0",
                    "url": "http://worker-l4-0:8080",
                    "gpu": "l4",
                    "gpu_count": 4,
                    "ready_gpu_slots": 3,
                    "healthy": True,
                    "queue_depth": 7,
                    "pending_cost": 128,
                    "inflight_batches": 2,
                    "loaded_models": ["BAAI/bge-m3"],
                    "memory_used_bytes": 1024,
                    "memory_total_bytes": 4096,
                    "bundle": "default",
                    "bundle_config_hash": "hash-1",
                }
            ],
        }
        client = SIEAsyncClient("http://localhost:8080")
        client._get = AsyncMock(return_value=_make_json_response(payload))  # type: ignore

        capacity = await client.get_capacity()
        await client.close()

        worker = capacity["workers"][0]
        assert worker["gpu_count"] == 4
        assert worker["ready_gpu_slots"] == 3
        assert worker["queue_depth"] == 7
        assert worker["pending_cost"] == 128
        assert worker["inflight_batches"] == 2

    @pytest.mark.asyncio
    async def test_get_capacity_defaults_baseline_worker_to_one_ready_slot(self) -> None:
        payload = {
            "type": "gateway",
            "status": "healthy",
            "cluster": {"worker_count": 1, "gpu_count": 1, "models_loaded": 0},
            "workers": [
                {
                    "url": "http://worker-l4-0:8080",
                    "gpu": "l4",
                    "healthy": True,
                    "queue_depth": 0,
                    "loaded_models": [],
                }
            ],
        }
        client = SIEAsyncClient("http://localhost:8080")
        client._get = AsyncMock(return_value=_make_json_response(payload))  # type: ignore

        capacity = await client.get_capacity()
        await client.close()

        worker = capacity["workers"][0]
        assert worker["ready_gpu_slots"] == 1
        assert worker["pending_cost"] == 0
        assert worker["inflight_batches"] == 0


class TestMaxConcurrency:
    """Tests for max_concurrency semaphore throttling."""

    @pytest.mark.asyncio
    async def test_max_concurrency_limits_inflight(self) -> None:
        """Verify that with max_concurrency=2, only 2 requests are in-flight simultaneously."""
        peak_concurrency = 0
        current_concurrency = 0
        lock = asyncio.Lock()

        resp_body = msgpack.packb(
            {"model": "m", "items": [{"dense": {"dims": 2, "dtype": "float32", "values": np.array([1.0, 2.0])}}]},
            use_bin_type=True,
        )

        class _FakeResp:
            """Fake aiohttp response context manager with a delay to measure concurrency."""

            def __init__(self) -> None:
                self.status = 200
                self.headers: dict[str, str] = {}

            async def read(self) -> bytes:
                return resp_body

            async def __aenter__(self) -> Self:
                nonlocal peak_concurrency, current_concurrency
                async with lock:
                    current_concurrency += 1
                    peak_concurrency = max(peak_concurrency, current_concurrency)
                await asyncio.sleep(0.05)
                return self

            async def __aexit__(self, *args: object) -> None:
                nonlocal current_concurrency
                async with lock:
                    current_concurrency -= 1

        mock_session = MagicMock()
        mock_session.post = MagicMock(side_effect=lambda *a, **kw: _FakeResp())
        mock_session.close = AsyncMock()

        client = SIEAsyncClient("http://localhost:8080", max_concurrency=2)
        client._session = mock_session

        tasks = [client.encode("m", {"text": f"item-{i}"}) for i in range(10)]
        await asyncio.gather(*tasks)

        assert peak_concurrency <= 2
        assert mock_session.post.call_count == 10
        await client.close()

    @pytest.mark.asyncio
    async def test_max_concurrency_none_no_limit(self) -> None:
        """Verify that when max_concurrency is not set, all requests run concurrently."""
        peak_concurrency = 0
        current_concurrency = 0
        lock = asyncio.Lock()

        resp_body = msgpack.packb(
            {"model": "m", "items": [{"dense": {"dims": 2, "dtype": "float32", "values": np.array([1.0, 2.0])}}]},
            use_bin_type=True,
        )

        class _FakeResp:
            def __init__(self) -> None:
                self.status = 200
                self.headers: dict[str, str] = {}

            async def read(self) -> bytes:
                return resp_body

            async def __aenter__(self) -> Self:
                nonlocal peak_concurrency, current_concurrency
                async with lock:
                    current_concurrency += 1
                    peak_concurrency = max(peak_concurrency, current_concurrency)
                await asyncio.sleep(0.05)
                return self

            async def __aexit__(self, *args: object) -> None:
                nonlocal current_concurrency
                async with lock:
                    current_concurrency -= 1

        mock_session = MagicMock()
        mock_session.post = MagicMock(side_effect=lambda *a, **kw: _FakeResp())
        mock_session.close = AsyncMock()

        client = SIEAsyncClient("http://localhost:8080")
        client._session = mock_session

        tasks = [client.encode("m", {"text": f"item-{i}"}) for i in range(10)]
        await asyncio.gather(*tasks)

        # Without concurrency limit, all 10 should run concurrently
        assert peak_concurrency == 10
        await client.close()


class TestAsyncEncode:
    """Tests for async encode() method."""

    @pytest.mark.asyncio
    async def test_encode_single_item_returns_single_result(self) -> None:
        resp = _make_msgpack_response(
            {
                "model": "bge-m3",
                "items": [
                    {
                        "id": "doc-1",
                        "dense": {
                            "dims": 4,
                            "dtype": "float32",
                            "values": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                        },
                    }
                ],
            },
            headers={
                "X-SIE-Request-ID": "req-async-encode",
                "X-SIE-Units-Input-Tokens": "2",
                "X-SIE-Credits-Debited": "5",
                "X-SIE-Execution-Identity-SHA256": "b" * 64,
                "X-SIE-Execution-Binding-SHA256": "c" * 64,
            },
        )

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore
        result = await client.encode("bge-m3", {"id": "doc-1", "text": "hello"})

        assert isinstance(result, dict)
        assert result["id"] == "doc-1"
        assert isinstance(result["dense"], np.ndarray)
        assert result["dense"].shape == (4,)
        assert result["request"] == {
            "id": "req-async-encode",
            "usage": {"input_tokens": 2},
            "credits_debited": 5,
            "execution_identity_sha256": "b" * 64,
            "execution_binding_sha256": "c" * 64,
        }
        await client.close()

    @pytest.mark.asyncio
    async def test_encode_list_returns_list(self) -> None:
        resp = _make_msgpack_response(
            {
                "model": "bge-m3",
                "items": [
                    {"dense": {"dims": 4, "dtype": "float32", "values": np.array([1.0, 2.0, 3.0, 4.0])}},
                    {"dense": {"dims": 4, "dtype": "float32", "values": np.array([5.0, 6.0, 7.0, 8.0])}},
                ],
            },
            headers={
                "X-SIE-Request-ID": " bad ",
                "X-SIE-Units-Input-Tokens": "-1",
                "X-SIE-Credits-Debited": "1.5",
            },
        )

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore
        results = await client.encode("bge-m3", [{"text": "hello"}, {"text": "world"}])

        assert isinstance(results, list)
        assert len(results) == 2
        assert all("request" not in result for result in results)
        await client.close()

    @pytest.mark.asyncio
    async def test_encode_single_item_empty_items_raises_server_error(self) -> None:
        """Empty ``items`` for a single input raises ``ServerError`` not ``IndexError`` (#1526)."""
        resp = _make_msgpack_response(
            {"model": "e5-mistral", "items": []},
            headers={
                "X-SIE-Request-ID": "req-async-encode-desync",
                "X-SIE-Units-Input-Tokens": "13",
                "X-SIE-Credits-Debited": "5",
            },
        )

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore
        with pytest.raises(ServerError) as excinfo:
            await client.encode("e5-mistral", {"text": "a very long document"})
        assert "e5-mistral" in str(excinfo.value)
        assert "0 embedding(s) for 1 input item(s)" in str(excinfo.value)
        assert excinfo.value.code == "ENCODE_RESULT_COUNT_MISMATCH"
        assert excinfo.value.request == {
            "id": "req-async-encode-desync",
            "usage": {"input_tokens": 13},
            "credits_debited": 5,
        }
        await client.close()

    @pytest.mark.asyncio
    async def test_encode_batch_short_items_raises_server_error(self) -> None:
        """A batch response that drops an item raises ``ServerError`` with counts (#1526)."""
        resp = _make_msgpack_response(
            {
                "model": "e5-mistral",
                "items": [{"dense": {"dims": 4, "dtype": "float32", "values": np.array([1.0, 2.0, 3.0, 4.0])}}],
            }
        )

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore
        with pytest.raises(ServerError) as excinfo:
            await client.encode("e5-mistral", [{"text": "short"}, {"text": "over-length doc"}])
        assert "1 embedding(s) for 2 input item(s)" in str(excinfo.value)
        await client.close()

    @pytest.mark.asyncio
    async def test_encode_keeps_response_model(self) -> None:
        """Every result carries the model identity returned by the server."""
        mock_response = _make_msgpack_response({"model": "resolved-model", "items": [{"id": "one"}, {"id": "one"}]})

        with (
            patch("sie_sdk.client.async_.aiohttp.ClientSession"),
            patch("sie_sdk.client.async_.aiohttp.TCPConnector"),
        ):
            client = SIEAsyncClient("http://localhost:8080")
            with patch.object(client, "_post", AsyncMock(return_value=mock_response)):
                results = await client.encode("requested-model", [{"text": "a"}, {"text": "b"}])

        assert [result["model"] for result in results] == ["resolved-model", "resolved-model"]
        await client.close()


class TestAsyncListModels:
    """Tests for async list_models() method."""

    @pytest.mark.asyncio
    async def test_list_models_returns_list(self) -> None:
        resp = _make_json_response(
            {
                "models": [
                    {
                        "name": "bge-m3",
                        "loaded": True,
                        "capabilities": {
                            "inputs": ["text"],
                            "outputs": ["dense", "sparse", "multivector"],
                        },
                        "dims": {"dense": 1024, "sparse": 250002, "multivector": 1024},
                    }
                ]
            }
        )

        client = SIEAsyncClient("http://localhost:8080")
        client._get = AsyncMock(return_value=resp)  # type: ignore
        models = await client.list_models()

        assert len(models) == 1
        assert models[0]["name"] == "bge-m3"
        assert models[0]["loaded"] is True
        await client.close()

    @pytest.mark.asyncio
    async def test_list_models_timeout_raises_connection_error(self) -> None:
        # aiohttp signals a total timeout with `asyncio.TimeoutError`, a class of
        # its own on Python 3.10.
        client = SIEAsyncClient("http://localhost:8080")
        client._get = AsyncMock(side_effect=asyncio.TimeoutError())  # type: ignore
        with pytest.raises(SIEConnectionError, match="timed out"):
            await client.list_models()
        await client.close()

    @pytest.mark.asyncio
    async def test_encode_timeout_after_send_raises_connection_error(self) -> None:
        client = SIEAsyncClient("http://localhost:8080")
        post = AsyncMock(side_effect=asyncio.TimeoutError())
        with patch.object(client, "_post", post), pytest.raises(SIEConnectionError):
            await client.encode("bge-m3", {"text": "hello"})
        assert post.await_count == 1
        await client.close()


class TestAsyncScore:
    """Tests for async score() method."""

    @pytest.mark.asyncio
    async def test_score_returns_score_result(self) -> None:
        resp = _make_msgpack_response(
            {
                "model": "bge-reranker-v2",
                "scores": [
                    {"item_id": "doc-1", "score": 0.95, "rank": 0},
                    {"item_id": "doc-2", "score": 0.72, "rank": 1},
                ],
            },
            headers={
                "X-SIE-Request-ID": "req-async-score",
                "X-SIE-Units-Pairs": "2",
                "X-SIE-Credits-Debited": "7",
            },
        )

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore
        result = await client.score(
            "bge-reranker-v2",
            query={"text": "What is ML?"},
            items=[{"id": "doc-1", "text": "ML info"}, {"id": "doc-2", "text": "Other"}],
        )

        assert result["model"] == "bge-reranker-v2"
        assert len(result["scores"]) == 2
        assert result["scores"][0]["item_id"] == "doc-1"
        assert result["request"] == {
            "id": "req-async-score",
            "usage": {"pairs": 2},
            "credits_debited": 7,
        }
        await client.close()

    @pytest.mark.asyncio
    async def test_score_converts_image_query_and_items_to_wire_format(self) -> None:
        """Async score converts image query/items before msgpack serialization."""
        resp = _make_msgpack_response(
            {
                "model": "qwen3-vl-reranker",
                "scores": [{"item_id": "page-1", "score": 0.8, "rank": 0}],
            }
        )

        query_image = b"\xff\xd8\xff\xe0query"
        item_image = b"\xff\xd8\xff\xe0item"
        query = {"text": "rocket nozzle", "images": [query_image]}
        item = {"id": "page-1", "images": [item_image]}

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore
        await client.score("qwen3-vl-reranker", query=query, items=[item])

        body = client._post.call_args.kwargs["data"]
        request_body = msgpack.unpackb(body, raw=False)
        query_wire = request_body["query"]["images"][0]
        item_wire = request_body["items"][0]["images"][0]
        assert query_wire == {"data": query_image, "format": "jpeg"}
        assert item_wire == {"data": item_image, "format": "jpeg"}
        assert query["images"][0] == query_image
        assert item["images"][0] == item_image
        await client.close()


class TestAsyncExtract:
    """Tests for async extract() method."""

    @pytest.mark.asyncio
    async def test_extract_single_item_returns_single_result(self) -> None:
        resp = _make_msgpack_response(
            {
                "model": "gliner",
                "items": [
                    {
                        "entities": [
                            {"text": "Apple", "label": "org", "score": 0.98, "start": 0, "end": 5},
                        ]
                    }
                ],
            },
            headers={
                "X-SIE-Request-ID": "req-async-extract",
                "X-SIE-Units-Pages": "1",
                "X-SIE-Units-Audio-Ms": "250",
                "X-SIE-Credits-Debited": "11",
            },
        )

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore
        result = await client.extract(
            "gliner",
            {"text": "Apple founded by Steve Jobs."},
            labels=["org", "person"],
        )

        assert isinstance(result, dict)
        assert "entities" in result
        assert len(result["entities"]) == 1
        assert result["entities"][0]["text"] == "Apple"
        assert result["request"] == {
            "id": "req-async-extract",
            "usage": {"pages": 1, "audio_ms": 250},
            "credits_debited": 11,
        }
        await client.close()

    @pytest.mark.asyncio
    async def test_extract_list_returns_list(self) -> None:
        resp = _make_msgpack_response(
            {
                "model": "gliner",
                "items": [
                    {"entities": [{"text": "Apple", "label": "org", "score": 0.9, "start": 0, "end": 5}]},
                    {"entities": [{"text": "Tesla", "label": "org", "score": 0.95, "start": 0, "end": 5}]},
                ],
            }
        )

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore
        results = await client.extract(
            "gliner",
            [{"text": "Apple info"}, {"text": "Tesla info"}],
            labels=["org"],
        )

        assert isinstance(results, list)
        assert len(results) == 2
        assert all("request" not in result for result in results)
        await client.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("body", "message"),
        [
            ({"model": "gliner"}, "items is not a list of objects"),
            (
                {"model": "gliner", "items": [{"entities": [{"text": "Apple", "label": "org"}]}]},
                "entity score is missing",
            ),
        ],
    )
    async def test_extract_rejects_malformed_response(self, body: dict, message: str) -> None:
        client = SIEAsyncClient("http://localhost:8080")
        headers = {"X-SIE-Request-ID": "req-bad-extract", "X-SIE-Credits-Debited": "3"}
        client._post = AsyncMock(return_value=_make_msgpack_response({**body, "usage": _BODY_USAGE}, headers=headers))  # type: ignore
        with pytest.raises(RequestError) as caught:
            await client.extract("gliner", {"text": "Apple info"}, labels=["org"])
        assert str(caught.value) == f"Malformed extract response: {message}"
        assert caught.value.request == {"id": "req-bad-extract", "credits_debited": 3}
        assert caught.value.status_code == 200
        assert caught.value.__cause__ is None
        assert caught.value.__context__ is None
        await client.close()

    @pytest.mark.asyncio
    async def test_extract_converts_document_to_wire_format(self) -> None:
        """Async extract converts document inputs and returns parsed `data`."""
        resp = _make_msgpack_response(
            {
                "model": "docling",
                "items": [{"entities": [], "data": {"document": {"pages": []}}}],
            }
        )

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore
        result = await client.extract(
            "docling",
            {"document": b"%PDF-1.4 fake content"},
        )

        body = client._post.call_args.kwargs["data"]
        request_body = msgpack.unpackb(body, raw=False)
        wire_doc = request_body["items"][0]["document"]
        assert wire_doc["data"] == b"%PDF-1.4 fake content"
        assert wire_doc["format"] is None
        assert result["data"] == {"document": {"pages": []}}
        await client.close()

    @pytest.mark.asyncio
    async def test_extract_keeps_response_model(self) -> None:
        """Every result carries the model identity returned by the server."""
        mock_response = _make_msgpack_response(
            {"model": "resolved-model", "items": [{"id": "one", "entities": []}, {"id": "one", "entities": []}]}
        )

        with (
            patch("sie_sdk.client.async_.aiohttp.ClientSession"),
            patch("sie_sdk.client.async_.aiohttp.TCPConnector"),
        ):
            client = SIEAsyncClient("http://localhost:8080")
            with patch.object(client, "_post", AsyncMock(return_value=mock_response)):
                results = await client.extract("requested-model", [{"text": "a"}, {"text": "b"}], labels=["person"])

        assert [result["model"] for result in results] == ["resolved-model", "resolved-model"]
        await client.close()


class TestAsyncContextManager:
    """Tests for async context manager protocol."""

    @pytest.mark.asyncio
    async def test_async_context_manager_closes_client(self) -> None:
        with (
            patch("sie_sdk.client.async_.aiohttp.ClientSession") as mock_session,
            patch("sie_sdk.client.async_.aiohttp.TCPConnector"),
        ):
            mock_session.return_value.close = AsyncMock()
            async with SIEAsyncClient("http://localhost:8080") as client:
                assert client is not None
                client._ensure_session()
            mock_session.return_value.close.assert_called_once()


class _OwnClient(SIEAsyncClient):
    """The warning names the class, so it cannot be mistaken for one about a client of another test."""


class TestAsyncResourceCleanup:
    """Tests for async client resource cleanup warnings."""

    def test_unclosed_async_client_warns(self) -> None:
        import gc
        import warnings

        client = _OwnClient("http://localhost:8080")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            del client
            gc.collect()

        own_warnings = [x for x in w if "Unclosed _OwnClient" in str(x.message)]
        assert [x.category for x in own_warnings] == [ResourceWarning]

    @pytest.mark.asyncio
    async def test_closed_async_client_no_warning(self) -> None:
        import gc
        import warnings

        client = _OwnClient("http://localhost:8080")
        await client.close()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            del client
            gc.collect()

        assert not [x for x in w if "Unclosed _OwnClient" in str(x.message)]


class TestAsyncErrorHandling:
    """Tests for async error handling."""

    @pytest.mark.asyncio
    async def test_connection_error(self) -> None:
        # `wait_for_capacity=False` opts out of the issue-#95 retry path;
        # see test_transport_error_retry.py for retry coverage.
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(  # type: ignore
            side_effect=aiohttp.ClientConnectorError(
                connection_key=MagicMock(),
                os_error=OSError("Connection refused"),
            ),
        )

        with pytest.raises(SIEConnectionError, match="Failed to connect"):
            await client.encode("bge-m3", {"text": "hello"}, wait_for_capacity=False)
        await client.close()

    @pytest.mark.asyncio
    async def test_timeout_error(self) -> None:
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(side_effect=TimeoutError("Timeout"))  # type: ignore

        with pytest.raises(SIEConnectionError, match="timed out"):
            await client.encode("bge-m3", {"text": "hello"}, wait_for_capacity=False)
        await client.close()

    @pytest.mark.asyncio
    async def test_broad_client_error(self) -> None:
        """Mid-flight `aiohttp.ServerDisconnectedError` is now in the retryable
        transport-error set (see `_RETRYABLE_TRANSPORT_ERRORS` in `async_.py`).
        With `wait_for_capacity=False` it surfaces immediately as
        `SIEConnectionError` with the new "Connection lost mid-request"
        message; with the default `wait_for_capacity=True` it would retry
        until the provision timeout, which is covered by
        `test_transport_error_retry.py`.
        """
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(  # type: ignore
            side_effect=aiohttp.ServerDisconnectedError(),
        )

        with pytest.raises(SIEConnectionError, match="Connection lost mid-request"):
            await client.encode("bge-m3", {"text": "hello"}, wait_for_capacity=False)
        await client.close()

    @pytest.mark.asyncio
    async def test_connection_error_on_create_pool(self) -> None:
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(  # type: ignore
            side_effect=aiohttp.ClientConnectorError(
                connection_key=MagicMock(),
                os_error=OSError("Connection refused"),
            ),
        )

        with pytest.raises(SIEConnectionError, match="connection error"):
            await client.create_pool("my-pool", gpus={"l4": 1})

        assert "my-pool" not in client._pools
        await client.close()

    @pytest.mark.asyncio
    async def test_request_error_400(self) -> None:
        resp = _make_json_response(
            {"detail": {"code": "INVALID_INPUT", "message": "Invalid text"}},
            status_code=400,
        )

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore

        with pytest.raises(RequestError) as exc_info:
            await client.encode("bge-m3", {"text": "hello"})

        assert exc_info.value.status_code == 400
        assert exc_info.value.code == "INVALID_INPUT"
        await client.close()

    @pytest.mark.asyncio
    async def test_server_error_500(self) -> None:
        resp = _make_json_response(
            {"error": {"code": "INFERENCE_ERROR", "message": "Model failed"}},
            status_code=500,
        )

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore

        with pytest.raises(ServerError) as exc_info:
            await client.encode("bge-m3", {"text": "hello"})

        assert exc_info.value.status_code == 500
        assert exc_info.value.code == "INFERENCE_ERROR"
        await client.close()


class TestAsyncPoolOperations:
    """Tests for async pool create/get/delete."""

    @pytest.mark.asyncio
    async def test_create_pool_success(self) -> None:
        resp = _make_json_response(
            {"name": "my-pool", "status": {"state": "active"}},
            status_code=200,
        )
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore

        await client.create_pool("my-pool", gpus={"l4": 1}, gpu_caps={"l4": 4})

        client._post.assert_called_once()
        call_kwargs = client._post.call_args.kwargs
        assert call_kwargs["json_data"]["name"] == "my-pool"
        assert call_kwargs["json_data"]["gpus"] == {"l4": 1}
        assert call_kwargs["json_data"]["gpu_caps"] == {"l4": 4}
        await client.close()

    @pytest.mark.asyncio
    async def test_create_pool_gpu_caps_only_success(self) -> None:
        resp = _make_json_response(
            {"name": "my-pool", "status": {"state": "active"}},
            status_code=200,
        )
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore

        await client.create_pool("my-pool", gpu_caps={"l4": 4})

        client._post.assert_called_once()
        call_kwargs = client._post.call_args.kwargs
        assert call_kwargs["json_data"]["name"] == "my-pool"
        assert "gpus" not in call_kwargs["json_data"]
        assert call_kwargs["json_data"]["gpu_caps"] == {"l4": 4}
        await client.close()

    @pytest.mark.asyncio
    async def test_create_pool_duplicate_posts_update_without_duplicate_renewal(self) -> None:
        resp = _make_json_response(
            {"name": "my-pool", "status": {"state": "active"}},
            status_code=200,
        )
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore

        await client.create_pool("my-pool", gpus={"l4": 1})
        await client.create_pool("my-pool", gpus={"l4": 1})

        assert client._post.call_count == 2
        assert len(client._pools) == 1
        await client.close()

    @pytest.mark.asyncio
    async def test_create_pool_connection_error_cleans_inflight_entry(self) -> None:
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(  # type: ignore
            side_effect=aiohttp.ClientConnectorError(
                connection_key=MagicMock(),
                os_error=OSError("Connection refused"),
            ),
        )

        with pytest.raises(SIEConnectionError, match="connection error"):
            await client.create_pool("my-pool", gpus={"l4": 1})

        assert "my-pool" not in client._pools
        await client.close()

    @pytest.mark.asyncio
    async def test_concurrent_create_pool_waits_for_inflight_creation(self) -> None:
        release = asyncio.Event()
        post_calls = 0

        async def gated_post(*_args: object, **_kwargs: object) -> _AioResponse:
            nonlocal post_calls
            post_calls += 1
            await release.wait()
            return _make_json_response({"name": "my-pool", "status": {"state": "active"}})

        client = SIEAsyncClient("http://localhost:8080")
        client._post = gated_post  # type: ignore

        first = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        second = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)

        assert post_calls == 1
        assert not second.done()

        release.set()
        await asyncio.gather(first, second)

        assert post_calls == 1
        assert len(client._pools) == 1
        await client.close()

    @pytest.mark.asyncio
    async def test_concurrent_create_pool_propagates_inflight_failure(self) -> None:
        release = asyncio.Event()
        post_calls = 0

        async def failing_post(*_args: object, **_kwargs: object) -> _AioResponse:
            nonlocal post_calls
            post_calls += 1
            await release.wait()
            raise aiohttp.ServerDisconnectedError

        client = SIEAsyncClient("http://localhost:8080")
        client._post = failing_post  # type: ignore

        first = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        second = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)

        assert post_calls == 1
        assert not second.done()

        release.set()
        results = await asyncio.gather(first, second, return_exceptions=True)

        assert post_calls == 1
        assert all(isinstance(result, SIEConnectionError) for result in results)
        assert "my-pool" not in client._pools
        await client.close()

    # Any other error in the creating call, such as one from session setup, a
    # success reply that is not JSON, or one that starts the lease renewal,
    # still fails the waiting caller and clears the in-flight entry, so a
    # later call is not left waiting.
    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["raise", "not_json", "lease_start"])
    async def test_concurrent_create_pool_propagates_any_inflight_failure(self, failure: str) -> None:
        release = asyncio.Event()

        async def failing_post(*_args: object, **_kwargs: object) -> _AioResponse:
            await release.wait()
            if failure == "raise":
                raise ValueError("session setup failed")
            if failure == "lease_start":
                return _make_json_response({"name": "my-pool", "status": {"state": "active"}})
            return _AioResponse(200, b"not json", {"content-type": "application/json"})

        async def failing_lease_start(*_args: object) -> None:
            raise ValueError("lease start failed")

        client = SIEAsyncClient("http://localhost:8080")
        client._post = failing_post  # type: ignore
        if failure == "lease_start":
            client._start_pool_lease_renewal = failing_lease_start  # type: ignore

        first = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        second = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        assert not second.done()

        release.set()
        results = await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), timeout=5)

        # A success reply that is not JSON is the SDK's PoolError.
        expected = PoolError if failure == "not_json" else ValueError
        assert all(isinstance(result, expected) for result in results)
        assert "my-pool" not in client._pools
        third = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        with pytest.raises(expected, match=r"session setup failed|not a JSON object|lease start failed"):
            await asyncio.wait_for(third, timeout=5)
        await client.close()

    # An error reply whose detail is a string, as FastAPI sends it, and a
    # success reply that is not an object each fail both callers with the
    # SDK's PoolError and clear the entry, so a later create_pool and
    # delete_pool for the same name complete rather than wait forever.
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("status_code", "body"), [(403, b'{"detail": "x"}'), (200, b"null"), (200, b"[]")])
    async def test_concurrent_create_pool_settles_on_an_unexpected_reply(self, status_code: int, body: bytes) -> None:
        release = asyncio.Event()
        replies = [
            _AioResponse(status_code, body, {"content-type": "application/json"}),
            _make_json_response({"name": "my-pool", "status": {"state": "active"}}),
        ]

        async def post(*_args: object, **_kwargs: object) -> _AioResponse:
            await release.wait()
            return replies.pop(0)

        client = SIEAsyncClient("http://localhost:8080")
        client._post = post  # type: ignore
        client._delete = AsyncMock(return_value=_make_json_response({}))  # type: ignore

        first = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        second = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        assert not second.done()

        release.set()
        results = await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), timeout=5)

        assert all(isinstance(result, PoolError) for result in results)
        assert "my-pool" not in client._pools
        await asyncio.wait_for(client.create_pool("my-pool", gpus={"l4": 1}), timeout=5)
        assert await asyncio.wait_for(client.delete_pool("my-pool"), timeout=5) is True
        assert "my-pool" not in client._pools
        await client.close()

    # A success reply whose status is not an object only lacks a state to log.
    @pytest.mark.asyncio
    async def test_create_pool_with_a_status_that_is_not_an_object_completes(self) -> None:
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=_make_json_response({"status": "active"}))  # type: ignore
        client._delete = AsyncMock(return_value=_make_json_response({}))  # type: ignore

        await asyncio.wait_for(client.create_pool("my-pool", gpus={"l4": 1}), timeout=5)
        assert not isinstance(client._pools["my-pool"], _PoolCreationInFlight)
        assert await asyncio.wait_for(client.delete_pool("my-pool"), timeout=5) is True
        await client.close()

    # An error while the request is built, here from formatting the GPU spec
    # for the log, is settled like any other once the slot is reserved.
    @pytest.mark.asyncio
    async def test_create_pool_settles_an_error_while_building_the_request(self) -> None:
        class Unprintable(int):
            def __repr__(self) -> str:
                raise ValueError("cannot print")

        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=_make_json_response({"status": {"state": "active"}}))  # type: ignore
        gpus = {"l4": Unprintable(1)}

        first = asyncio.create_task(client.create_pool("my-pool", gpus=gpus))
        second = asyncio.create_task(client.create_pool("my-pool", gpus=gpus))
        results = await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), timeout=5)

        assert all(isinstance(result, ValueError) for result in results)
        assert "my-pool" not in client._pools
        client._post.assert_not_awaited()
        await client.close()

    # The failed creation is settled without waiting for the pool lock, so a
    # creating caller cancelled while another task holds that lock cannot
    # leave the callers waiting on it.
    @pytest.mark.asyncio
    async def test_create_pool_settles_without_waiting_for_the_pool_lock(self) -> None:
        release = asyncio.Event()

        async def failing_post(*_args: object, **_kwargs: object) -> _AioResponse:
            await release.wait()
            raise ValueError("session setup failed")

        client = SIEAsyncClient("http://localhost:8080")
        client._post = failing_post  # type: ignore

        first = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        second = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        await client._pools_lock.acquire()
        release.set()
        for _ in range(5):
            await asyncio.sleep(0)
        first.cancel()
        with contextlib.suppress(asyncio.CancelledError, ValueError):
            await first
        client._pools_lock.release()

        with pytest.raises(ValueError, match="session setup failed"):
            await asyncio.wait_for(second, timeout=5)
        assert "my-pool" not in client._pools
        await client.close()

    # A delete_pool caller that is cancelled while a creation is in flight
    # sends no DELETE, and a creation that fails in any way does not stop
    # the delete.
    @pytest.mark.asyncio
    async def test_cancelled_delete_pool_during_creation_sends_no_delete(self) -> None:
        release = asyncio.Event()

        async def slow_post(*_args: object, **_kwargs: object) -> _AioResponse:
            await release.wait()
            return _make_json_response({"status": {"state": "active"}})

        client = SIEAsyncClient("http://localhost:8080")
        client._post = slow_post  # type: ignore
        client._delete = AsyncMock(return_value=_make_json_response({}))  # type: ignore

        creating = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        deleting = asyncio.create_task(client.delete_pool("my-pool"))
        await asyncio.sleep(0)
        deleting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(deleting, timeout=5)

        release.set()
        await asyncio.wait_for(creating, timeout=5)
        client._delete.assert_not_awaited()
        assert not isinstance(client._pools["my-pool"], _PoolCreationInFlight)
        await client.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", [ValueError("bad spec"), RecursionError("deep")])
    async def test_delete_pool_proceeds_after_any_creation_failure(self, failure: Exception) -> None:
        release = asyncio.Event()

        async def failing_post(*_args: object, **_kwargs: object) -> _AioResponse:
            await release.wait()
            raise failure

        client = SIEAsyncClient("http://localhost:8080")
        client._post = failing_post  # type: ignore
        client._delete = AsyncMock(return_value=_make_json_response({}))  # type: ignore

        creating = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        deleting = asyncio.create_task(client.delete_pool("my-pool"))
        await asyncio.sleep(0)
        release.set()

        assert await asyncio.wait_for(deleting, timeout=5) is True
        with pytest.raises(type(failure)):
            await asyncio.wait_for(creating, timeout=5)
        client._delete.assert_awaited_once()
        assert "my-pool" not in client._pools
        await client.close()

    # A delete_pool that waited on a creation removes only that creation's
    # entry. A creation that begins as the first one fails keeps its own,
    # and starts its lease renewal once its request succeeds.
    @pytest.mark.asyncio
    async def test_delete_pool_leaves_a_creation_begun_after_its_wait(self) -> None:
        first_release = asyncio.Event()
        second_release = asyncio.Event()
        later: list[asyncio.Task[None]] = []

        async def post(*_args: object, **_kwargs: object) -> _AioResponse:
            if not later:
                await first_release.wait()
                later.append(asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1})))
                raise ValueError("bad spec")
            await second_release.wait()
            return _make_json_response({"status": {"state": "active"}})

        client = SIEAsyncClient("http://localhost:8080")
        client._post = post  # type: ignore
        client._delete = AsyncMock(return_value=_make_json_response({}))  # type: ignore

        creating = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        deleting = asyncio.create_task(client.delete_pool("my-pool"))
        await asyncio.sleep(0)
        first_release.set()

        assert await asyncio.wait_for(deleting, timeout=5) is True
        with pytest.raises(ValueError, match="bad spec"):
            await asyncio.wait_for(creating, timeout=5)
        client._delete.assert_awaited_once()
        assert isinstance(client._pools.get("my-pool"), _PoolCreationInFlight)

        second_release.set()
        await asyncio.wait_for(later[0], timeout=5)
        assert isinstance(client._pools["my-pool"], asyncio.Task)
        await client.close()

    # On Python 3.11 and later, a delete_pool caller cancelled in the same
    # step as the creation it waits on still sends no DELETE. Python 3.10
    # cannot tell the two cancellations apart then.
    @pytest.mark.asyncio
    @pytest.mark.skipif(sys.version_info < (3, 11), reason="Task.cancelling() is new in Python 3.11")
    async def test_delete_pool_cancelled_with_its_creation_sends_no_delete(self) -> None:
        async def slow_post(*_args: object, **_kwargs: object) -> _AioResponse:
            await asyncio.Event().wait()
            return _make_json_response({"status": {"state": "active"}})

        client = SIEAsyncClient("http://localhost:8080")
        client._post = slow_post  # type: ignore
        client._delete = AsyncMock(return_value=_make_json_response({}))  # type: ignore

        creating = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        deleting = asyncio.create_task(client.delete_pool("my-pool"))
        await asyncio.sleep(0)
        creating.cancel()
        deleting.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(deleting, timeout=5)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(creating, timeout=5)
        client._delete.assert_not_awaited()
        assert "my-pool" not in client._pools
        await client.close()

    # The lease renewal task returns when cancelled, so a cancellation of the
    # delete_pool caller that arrives while it waits for that task can come
    # back as a normal return. On Python 3.11 and later the caller still
    # stops there, and sends no DELETE.
    @pytest.mark.asyncio
    @pytest.mark.skipif(sys.version_info < (3, 11), reason="Task.cancelling() is new in Python 3.11")
    async def test_delete_pool_cancelled_while_stopping_renewal_sends_no_delete(self) -> None:
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=_make_json_response({"status": {"state": "active"}}))  # type: ignore
        client._delete = AsyncMock(return_value=_make_json_response({}))  # type: ignore
        await client.create_pool("my-pool", gpus={"l4": 1})
        renewal = client._pools["my-pool"]
        assert isinstance(renewal, asyncio.Task)

        deleting = asyncio.create_task(client.delete_pool("my-pool"))
        await asyncio.sleep(0)
        deleting.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(deleting, timeout=5)
        assert renewal.done()
        client._delete.assert_not_awaited()
        await client.close()

    # The same holds for the constructor's legacy pool, whose lease renewal
    # task delete_pool also stops and waits for.
    @pytest.mark.asyncio
    @pytest.mark.skipif(sys.version_info < (3, 11), reason="Task.cancelling() is new in Python 3.11")
    async def test_delete_legacy_pool_cancelled_while_stopping_renewal_sends_no_delete(self) -> None:
        client = SIEAsyncClient("http://localhost:8080", pool={"name": "p", "gpus": {"l4": 1}})
        client._post = AsyncMock(return_value=_make_json_response({"status": {"state": "active"}}))  # type: ignore
        client._delete = AsyncMock(return_value=_make_json_response({}))  # type: ignore
        await client._ensure_pool_created()
        renewal = client._lease_renewal_task
        assert isinstance(renewal, asyncio.Task)

        deleting = asyncio.create_task(client.delete_pool())
        await asyncio.sleep(0)
        deleting.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(deleting, timeout=5)
        assert renewal.done()
        client._delete.assert_not_awaited()
        await client.close()

    @pytest.mark.asyncio
    async def test_create_pool_cancel_cleans_inflight_entry(self) -> None:
        async def slow_post(*_args: object, **_kwargs: object) -> _AioResponse:
            await asyncio.sleep(60)
            return _make_json_response({"name": "my-pool", "status": {"state": "active"}})

        client = SIEAsyncClient("http://localhost:8080")
        client._post = slow_post  # type: ignore

        task = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert "my-pool" not in client._pools
        await client.close()

    @pytest.mark.asyncio
    async def test_close_during_create_pool_does_not_start_renewal(self) -> None:
        release = asyncio.Event()

        async def gated_post(*_args: object, **_kwargs: object) -> _AioResponse:
            await release.wait()
            return _make_json_response({"name": "my-pool", "status": {"state": "active"}})

        client = SIEAsyncClient("http://localhost:8080")
        client._post = gated_post  # type: ignore

        task = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        await client.close()
        release.set()
        await task

        assert "my-pool" not in client._pools

    @pytest.mark.asyncio
    async def test_create_pool_cancel_during_lease_start_cleans_inflight_entry(self) -> None:
        resp = _make_json_response({"name": "my-pool", "status": {"state": "active"}})
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore

        async def cancelled_start(*_args: object, **_kwargs: object) -> None:
            raise asyncio.CancelledError

        client._start_pool_lease_renewal = cancelled_start  # type: ignore

        with pytest.raises(asyncio.CancelledError):
            await client.create_pool("my-pool", gpus={"l4": 1})

        assert "my-pool" not in client._pools
        await client.close()

    @pytest.mark.asyncio
    async def test_delete_pool_waits_for_inflight_create_before_delete(self) -> None:
        release = asyncio.Event()
        events: list[str] = []

        async def gated_post(*_args: object, **_kwargs: object) -> _AioResponse:
            events.append("post-start")
            await release.wait()
            events.append("post-end")
            return _make_json_response({"name": "my-pool", "status": {"state": "active"}})

        async def tracked_delete(*_args: object, **_kwargs: object) -> _AioResponse:
            events.append("delete")
            return _make_json_response({}, status_code=200)

        client = SIEAsyncClient("http://localhost:8080")
        client._post = gated_post  # type: ignore
        client._delete = tracked_delete  # type: ignore

        create_task = asyncio.create_task(client.create_pool("my-pool", gpus={"l4": 1}))
        await asyncio.sleep(0)
        delete_task = asyncio.create_task(client.delete_pool("my-pool"))
        await asyncio.sleep(0)

        assert events == ["post-start"]
        assert not delete_task.done()

        release.set()
        assert await delete_task is True
        await create_task

        assert events == ["post-start", "post-end", "delete"]
        assert "my-pool" not in client._pools
        await client.close()

    @pytest.mark.asyncio
    async def test_create_pool_http_error_raises_pool_error(self) -> None:
        resp = _make_json_response(
            {"detail": {"message": "Invalid machine profile"}},
            status_code=400,
        )
        client = SIEAsyncClient("http://localhost:8080")
        client._post = AsyncMock(return_value=resp)  # type: ignore

        with pytest.raises(PoolError, match="Invalid machine profile"):
            await client.create_pool("my-pool", gpus={"l4": 1})

        assert "my-pool" not in client._pools
        await client.close()

    @pytest.mark.asyncio
    async def test_create_pool_negative_worker_count_raises(self) -> None:
        client = SIEAsyncClient("http://localhost:8080")

        with pytest.raises(ValueError, match="minimum_worker_count must be >= 0"):
            await client.create_pool("my-pool", gpus={"l4": 1}, minimum_worker_count=-1)

        assert "my-pool" not in client._pools
        await client.close()

    @pytest.mark.asyncio
    async def test_get_pool_success(self) -> None:
        resp = _make_json_response(
            {"name": "my-pool", "spec": {"gpus": {"l4": 1}}, "status": {"state": "active"}},
            status_code=200,
        )
        client = SIEAsyncClient("http://localhost:8080")
        client._get = AsyncMock(return_value=resp)  # type: ignore

        result = await client.get_pool("my-pool")

        assert result is not None
        assert result["name"] == "my-pool"
        await client.close()

    @pytest.mark.asyncio
    async def test_get_pool_not_found_returns_none(self) -> None:
        resp = _make_json_response({}, status_code=404)
        client = SIEAsyncClient("http://localhost:8080")
        client._get = AsyncMock(return_value=resp)  # type: ignore

        result = await client.get_pool("missing-pool")

        assert result is None
        await client.close()

    @pytest.mark.asyncio
    async def test_get_pool_connection_error(self) -> None:
        client = SIEAsyncClient("http://localhost:8080")
        client._get = AsyncMock(  # type: ignore
            side_effect=aiohttp.ClientConnectorError(
                connection_key=MagicMock(),
                os_error=OSError("Connection refused"),
            ),
        )

        with pytest.raises(SIEConnectionError, match="connection error"):
            await client.get_pool("my-pool")
        await client.close()

    @pytest.mark.asyncio
    async def test_delete_pool_success(self) -> None:
        resp = _make_json_response({}, status_code=200)
        client = SIEAsyncClient("http://localhost:8080")
        client._delete = AsyncMock(return_value=resp)  # type: ignore

        result = await client.delete_pool("my-pool")

        assert result is True
        await client.close()

    @pytest.mark.asyncio
    async def test_delete_pool_not_found(self) -> None:
        resp = _make_json_response({}, status_code=404)
        client = SIEAsyncClient("http://localhost:8080")
        client._delete = AsyncMock(return_value=resp)  # type: ignore

        result = await client.delete_pool("missing-pool")

        assert result is False
        await client.close()

    @pytest.mark.asyncio
    async def test_delete_pool_connection_error(self) -> None:
        client = SIEAsyncClient("http://localhost:8080")
        client._delete = AsyncMock(  # type: ignore
            side_effect=aiohttp.ClientConnectorError(
                connection_key=MagicMock(),
                os_error=OSError("Connection refused"),
            ),
        )

        with pytest.raises(SIEConnectionError, match="connection error"):
            await client.delete_pool("my-pool")
        await client.close()
