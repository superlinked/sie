"""SGLangEmbeddingAdapter logs shard token lengths and the engine's /v1/loads when an embedding POST times out."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest
import requests
from sie_server.adapters.sglang import embedding as sglang_embedding
from sie_server.adapters.sglang.embedding import SGLangEmbeddingAdapter

PRIVATE_TEXT = "private words"


def _tokenizer(texts: list[str], **_: Any) -> dict[str, list[list[int]]]:
    return {"input_ids": [[0] * len(text.split()) for text in texts]}


class _Loads:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float) -> requests.Response:
        self.urls.append(url)
        if self.error is not None:
            raise self.error
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"loads":[{"num_running_reqs":3,"num_waiting_reqs":40}]}'
        return response


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> Iterator[SGLangEmbeddingAdapter]:
    adapter = SGLangEmbeddingAdapter("test-model", embed_concurrency=2)
    adapter._server_url = "http://engine.invalid"
    adapter._metering_tokenizer_loaded = True
    adapter._metering_tokenizer_obj = _tokenizer
    adapter._session = requests.Session()
    adapter._post_executor = ThreadPoolExecutor(max_workers=2)

    def post(texts: list[str], model_name: str, session: requests.Session | None, **_: Any) -> Any:
        if PRIVATE_TEXT in texts[0]:
            raise requests.ReadTimeout("read timed out")
        return np.zeros((len(texts), 4), dtype=np.float32)

    monkeypatch.setattr(adapter, "_post_embedding_batch", post)
    yield adapter
    adapter._post_executor.shutdown(wait=True)
    adapter._session.close()


def test_a_read_timeout_logs_shard_token_lengths_and_one_loads_snapshot(
    adapter: SGLangEmbeddingAdapter, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    loads = _Loads()
    monkeypatch.setattr(sglang_embedding.requests, "get", loads)
    texts = ["one two", "three", PRIVATE_TEXT, PRIVATE_TEXT + " and more"]

    with caplog.at_level(logging.WARNING, logger=sglang_embedding.__name__), pytest.raises(requests.ReadTimeout):
        adapter._embed_texts(texts, "default")

    assert loads.urls == ["http://engine.invalid/v1/loads"]
    [record] = [record for record in caplog.records if "read timed out" in record.getMessage()]
    message = record.getMessage()
    assert "2 shards: [2 texts, 3 tokens, longest 2; 2 texts, 6 tokens, longest 4]" in message
    assert '"num_waiting_reqs":40' in message
    assert PRIVATE_TEXT not in message


def test_the_timeout_is_raised_when_the_engine_does_not_answer_loads(
    adapter: SGLangEmbeddingAdapter, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(sglang_embedding.requests, "get", _Loads(error=requests.ReadTimeout("loads timed out")))
    adapter._metering_tokenizer_obj = None

    with caplog.at_level(logging.WARNING, logger=sglang_embedding.__name__), pytest.raises(requests.ReadTimeout):
        adapter._embed_texts([PRIVATE_TEXT], "default")

    [record] = [record for record in caplog.records if "read timed out" in record.getMessage()]
    assert "1 shards: [1 texts, tokens unknown]; engine /v1/loads: unavailable (ReadTimeout)" in record.getMessage()


def test_a_batch_that_answers_logs_nothing(
    adapter: SGLangEmbeddingAdapter, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    loads = _Loads()
    monkeypatch.setattr(sglang_embedding.requests, "get", loads)

    with caplog.at_level(logging.WARNING, logger=sglang_embedding.__name__):
        embeddings = adapter._embed_texts(["one", "two", "three"], "default")

    assert embeddings.shape == (3, 4)
    assert loads.urls == []
    assert not [record for record in caplog.records if "read timed out" in record.getMessage()]
